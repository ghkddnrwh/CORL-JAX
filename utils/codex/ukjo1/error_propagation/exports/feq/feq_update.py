"""Current FEQ update and Lean policy, extracted from feq_coupled_samples_core_v4.py."""

# The original helper imports are retained so the update can be used in this repository.
from utils.codex.ukjo1.error_propagation.flow_iql_research import sample_budget_core_v1 as reference
from utils.codex.ukjo1.error_propagation.flow_iql_research import mixture_onestep_deploy_core_v1 as actor_core
from utils.codex.ukjo1.error_propagation.flow_iql_research import selection_v2
import jax
import jax.numpy as jnp

ENVIRONMENTS = reference.ENVIRONMENTS
SETTINGS = {f'g{tag}_n{n}': (gamma, n)
            for tag, gamma in (('995', .995), ('999', .999)) for n in (1, 3, 6, 9, 12)}
RECIPES = tuple(SETTINGS)  # N1/3 are new jobs; N6/9/12 are compatibility controls.
create = reference.create
make_scan = reference.make_scan
make_actor_policy = reference.make_actor_policy
return_bounds = reference.return_bounds
lean = reference.lean


def config_for(environment, recipe, width=512):
    gamma, n = SETTINGS[recipe]
    cfg = reference.config_for(environment, 'n9', width=width)
    cfg.update(discount=gamma, backup_samples=n, num_samples=n)
    cfg['onestep_specification'].update(name=recipe, discount=gamma, target=f'best{n}',
        backup_samples=n, actor_label_samples=n, deployment_flow_samples=n,
        mixture_components=n, candidate_count_rule='bootstrap=MDN_label=Lean_deployment=MDN_components=N')
    return cfg


def aggregate(heads, cfg):
    return reference.aggregate(heads, cfg)


def teacher_batch(state, batch, rng, spec):
    agent = state.base.agent
    observations = batch[spec['teacher_states']]
    tag = 61723 if spec['teacher_states'] == 'next_observations' else 99217
    n = spec['actor_label_samples']
    obs, noise = lean.bank(agent, observations, jax.random.fold_in(rng, tag), n)
    actions = lean.flow(agent, obs, noise, 10)
    heads = agent.network.select('critic')(obs, actions=actions)
    index = heads.min(0).argmax(0)
    target = actor_core.base.gather(actions, index)
    # These draws belong to the unchanged MDN loss/diagnostics, not Flow candidates.
    noises = jax.random.normal(jax.random.fold_in(rng, 74324),
        (10, *observations.shape[:-1], target.shape[-1] + 1))
    return observations, noises, jax.lax.stop_gradient(target), heads, actions, index


def base_update(recipe, bounds):
    _, n = SETTINGS[recipe]

    def update(state, batch):
        agent, net, cfg = state.agent, state.agent.network, state.agent.config
        assert cfg['backup_samples'] == cfg['num_samples'] == n
        new_rng, rng = jax.random.split(agent.rng)
        obs, noise = lean.bank(agent, batch['next_observations'], jax.random.fold_in(rng, 61723), n)
        actions = lean.flow(agent, obs, noise, 10)
        heads = net.select('target_critic')(obs, actions=actions)
        q = aggregate(heads, cfg)
        root = selection_v2.empirical_expectile(q, cfg['expectile'])
        raw = batch['rewards'] + cfg['discount'] * batch['masks'] * root
        y = jax.lax.stop_gradient(jnp.clip(raw, *bounds))
        _, actor_key = jax.random.split(rng)

        def loss(params):
            estimates = net.select('critic')(batch['observations'], actions=batch['actions'], params=params)
            q_loss = jnp.mean(jnp.sum((estimates - y) ** 2, axis=0))
            flow_loss, info = agent.actor_loss(batch, params, actor_key)
            return q_loss + flow_loss, dict(critic_loss=q_loss, BC_loss=flow_loss,
                **{'actor/' + k: v for k, v in info.items()})

        new_net, logs = net.apply_loss_fn(loss)
        agent.target_update(new_net, 'critic')
        score = jnp.mean(jnp.where(q - root >= 0, cfg['expectile'], 1 - cfg['expectile']) * (q - root), 0)
        logs.update({'backup/clip_fraction': jnp.mean(raw != y),
            'backup/proposal_count': jnp.asarray(n, jnp.float32),
            'backup/finite_proposal_score_abs_mean': jnp.abs(score).mean(),
            'backup/mean_minus_min_head_value': jnp.mean(heads.mean(0) - heads.min(0)),
            'value/steps': jnp.asarray(0., jnp.float32)})
        return state.replace(agent=agent.replace(network=new_net, rng=new_rng), q_updates=state.q_updates + 1), logs
    return update


def build_update(recipe, bounds):
    update_base = base_update(recipe, bounds)

    def update(state, batch):
        learner, logs = update_base(state.base, batch)
        _, rng = jax.random.split(state.base.agent.rng)
        spec = state.base.agent.config['onestep_specification']
        obs, noise, target, heads, actions, _ = teacher_batch(state, batch, rng, spec)
        actor, info = state.actor.apply_loss_fn(
            lambda p: actor_core.actor_loss(state, obs, noise, target, heads, spec, p))
        logs.update({'deployment/' + k: v for k, v in info.items()})
        logs['deployment/teacher_proposal_count'] = jnp.asarray(actions.shape[0], jnp.float32)
        return state.replace(base=learner, actor=actor, actor_updates=state.actor_updates + 1), logs
    return update


def actor_metadata(cfg, observation_dim, action_dim):
    result = reference.actor_metadata(cfg, observation_dim, action_dim)
    result.update(training_teacher_candidates=cfg['onestep_specification']['actor_label_samples'],
                  matched_lean_candidates=cfg['num_samples'])
    return result


export_actor = reference.export_actor


def deployment_bank(state, observations, key, parameters):
    agent = state.base.agent.replace(network=state.base.agent.network.replace(params=parameters['base']))
    n = agent.config['num_samples']
    obs, noise = lean.bank(agent, observations, key, n)
    actions = lean.flow(agent, obs, noise, 10)
    heads = agent.network.select('critic')(obs, actions=actions)
    return actions, heads.min(0)


def make_teacher_policy(state, backend='cpu'):
    def policy(parameters, observations, key):
        actions, scores = deployment_bank(state, observations, key, parameters)
        return actor_core.base.gather(actions, scores.argmax(0))
    return jax.jit(policy, backend=backend)
