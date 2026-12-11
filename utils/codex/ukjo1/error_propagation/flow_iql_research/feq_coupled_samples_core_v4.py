"""FEQ with N bootstrap actions, N MDN-label actions and N Lean actions.

The MDN mixture count K equals N, in addition to the three candidate counts.
 Q/Flow, optimizers, min/mean head rules and clipping are inherited.
"""
from pathlib import Path
from utils.codex.ukjo1.error_propagation.flow_iql_research import sample_budget_core_v1 as reference
from utils.codex.ukjo1.error_propagation.flow_iql_research import mixture_onestep_deploy_core_v1 as actor_core
from utils.codex.ukjo1.error_propagation.flow_iql_research import selection_v2
import jax
import jax.numpy as jnp
import numpy as np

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


def make_probe(recipe, bounds):
    _, n = SETTINGS[recipe]

    @jax.jit
    def probe(state, batch):
        agent, cfg = state.base.agent, state.base.agent.config
        obs, noise = lean.bank(agent, batch['next_observations'], jax.random.PRNGKey(41019), n)
        actions = lean.flow(agent, obs, noise, 10)
        heads = agent.network.select('target_critic')(obs, actions=actions)
        qbank = aggregate(heads, cfg)
        root = selection_v2.empirical_expectile(qbank, cfg['expectile'])
        raw_y = batch['rewards'] + cfg['discount'] * batch['masks'] * root
        y = jnp.clip(raw_y, *bounds)
        q = agent.network.select('critic')(batch['observations'], actions=batch['actions'])
        target_q = agent.network.select('target_critic')(batch['observations'], actions=batch['actions'])
        observations = batch['observations']
        broadcast, noise = lean.bank(agent, observations, jax.random.PRNGKey(74191), n)
        bank = lean.flow(agent, broadcast, noise, 10)
        teacher_heads = agent.network.select('critic')(broadcast, actions=bank)
        scores = teacher_heads.min(0)
        index = scores.argmax(0)
        best = actor_core.base.gather(bank, index)
        latent = jax.random.normal(jax.random.PRNGKey(74193),
            (*observations.shape[:-1], cfg['action_dim'] + 1))
        p = state.actor(observations, latent, return_parameters=True)
        raw_actor = actor_core.portable.raw_action(p, latent)
        action = jnp.clip(raw_actor, -1, 1)
        actor_heads = agent.network.select('critic')(observations, actions=action)
        actor_q, best_q = actor_heads.min(0), scores.max(0)
        nearest = jnp.mean((bank - action[None]) ** 2, -1).argmin(0)
        small = observations[:16]
        repeated = jnp.broadcast_to(small, (8, *small.shape))
        diverse = actor_core.diagnostic_actor_actions(state, repeated, jax.random.PRNGKey(74192))
        weights = jax.nn.softmax(p['logits'], -1)
        entropy = -jnp.sum(weights * jax.nn.log_softmax(p['logits'], -1), -1)
        nll = -actor_core.mixture.log_probability(p, best).mean() / action.shape[-1]
        finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x))
            for x in [*jax.tree_util.tree_leaves(state), raw_actor, y, nll]]))
        w = jnp.where(qbank - root >= 0, cfg['expectile'], 1 - cfg['expectile'])
        return dict(base=dict(q=q, target_q=target_q, y=y, finite=finite),
            actor=action, raw=raw_actor, best=best, flow1=bank[0], actor_q=actor_q, best_q=best_q,
            q_disagreement=jnp.abs(actor_heads[0] - actor_heads[1]), regret=best_q - actor_q,
            closest_candidate_is_best=(nearest == index).astype(jnp.float32),
            same_state_action_variance=jnp.var(diverse, 0).mean(), finite=finite,
            mixture_NLL_per_dimension=nll, mixture_effective_components=jnp.exp(entropy).mean(),
            mixture_weighted_mean_scale=jnp.mean(jnp.sum(weights[..., None] * p['scales'], 1)),
            diagnostic_raw_target=raw_y, diagnostic_final_target=y,
            diagnostic_mean_minus_min_root=selection_v2.empirical_expectile(heads.mean(0), cfg['expectile'])
                - selection_v2.empirical_expectile(heads.min(0), cfg['expectile']),
            diagnostic_outside=(raw_y != y).astype(jnp.float32),
            sampling_root=root, sampling_root_gap_to_max=qbank.max(0) - root,
            sampling_within_state_Q_std=qbank.std(0),
            sampling_expectile_ESS=w.sum(0) ** 2 / (w ** 2).sum(0),
            sampling_absolute_score=jnp.abs(jnp.mean(w * (qbank - root), 0)),
            diagnostic_proposal_shape=jnp.asarray(qbank.shape), diagnostic_proposal_q=qbank,
            candidate_counts=jnp.asarray([n, bank.shape[0], cfg['num_samples']]),
            diagnostic_mixture_components=jnp.asarray(p['logits'].shape[-1]))
    return probe


def probe_summary(values, bounds):
    result = actor_core.probe_summary(values, bounds)
    # The shared legacy reducer hardcodes K=9; report the actual model instead.
    result['mixture_components'] = int(np.asarray(values['diagnostic_mixture_components']))
    result['actor_to_bestN_MSE'] = result.pop('actor_to_best9_MSE')
    result['teacher_bestN_Q_min_mean'] = result.pop('teacher_best9_Q_min_mean')
    for key in ('diagnostic_mean_minus_min_root', 'diagnostic_outside', 'sampling_root',
                'sampling_root_gap_to_max', 'sampling_within_state_Q_std',
                'sampling_expectile_ESS', 'sampling_absolute_score'):
        result[key + '_mean'] = float(np.asarray(values[key], np.float64).mean())
    for i, key in enumerate(('bootstrap_candidates', 'actor_label_candidates', 'lean_candidates')):
        result[key] = int(np.asarray(values['candidate_counts'])[i])
    raw, final = (np.asarray(values[k]) for k in ('diagnostic_raw_target', 'diagnostic_final_target'))
    result.update(raw_target_min=float(raw.min()), raw_target_max=float(raw.max()),
                  final_target_min=float(final.min()), final_target_max=float(final.max()))
    return result


def source_paths():
    folder = Path(__file__).resolve().parent
    own = [folder / name for name in ('feq_coupled_samples_core_v4.py',
        'train_feq_coupled_samples_v4.py', 'evaluate_feq_coupled_samples_v4.py',
        'train_discount_0995_n9_v1.py')]
    return list(dict.fromkeys(own + reference.source_paths()))
