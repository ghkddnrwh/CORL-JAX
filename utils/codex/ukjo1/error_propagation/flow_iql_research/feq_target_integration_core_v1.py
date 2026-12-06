"""Equal-query controls separating finite-expectile bias from sampling variance."""
from pathlib import Path
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_width512_core_v1 as reference
from utils.codex.ukjo1.error_propagation.flow_iql_research import sample_budget_core_v1 as feq
from utils.codex.ukjo1.error_propagation.flow_iql_research import mixture_onestep_deploy_core_v1 as actor_core
from utils.codex.ukjo1.error_propagation.flow_iql_research import selection_v2
import jax
import jax.numpy as jnp
import numpy as np

ENVIRONMENTS = reference.ENVIRONMENTS
RECIPES = ('g999_w512_pooled36', 'g999_w512_avg4x9')
create = reference.create
make_scan = reference.make_scan
actor_metadata = reference.actor_metadata
export_actor = reference.export_actor
make_actor_policy = reference.make_actor_policy
make_teacher_policy = reference.make_teacher_policy
return_bounds = reference.return_bounds
lean = reference.lean


def config_for(environment, recipe):
    assert recipe in RECIPES
    cfg = reference.config_for(environment, 'g999_w512_n9')
    reducer = 'pooled36' if recipe.endswith('pooled36') else 'avg4x9'
    cfg.update(backup_samples=36, target_reduction=reducer,
               backup_kind='direct_finite_flow_expectile_integration')
    cfg['onestep_specification'].update(name=recipe, backup_samples=36,
        target_reduction=reducer, actor_label_samples=9, deployment_flow_samples=9)
    return cfg


def roots(values, expectile):
    assert values.shape[0] == 36
    pooled = selection_v2.empirical_expectile(values, expectile)
    groups = values.reshape((4, 9, *values.shape[1:]))
    per_group = selection_v2.empirical_expectile(jnp.swapaxes(groups, 0, 1), expectile)
    return pooled, per_group.mean(0), per_group


def target_values(agent, observations, key):
    obs, noise = lean.bank(agent, observations, key, 36)
    actions = lean.flow(agent, obs, noise, 10)
    heads = agent.network.select('target_critic')(obs, actions=actions)
    values = feq.aggregate(heads, agent.config)
    pooled, averaged, groups = roots(values, agent.config['expectile'])
    root = pooled if agent.config['target_reduction'] == 'pooled36' else averaged
    return values, root, pooled, averaged, groups


def build_update(recipe, bounds):
    assert recipe in RECIPES
    def update(state, batch):
        base = state.base
        agent, net, cfg = base.agent, base.agent.network, base.agent.config
        new_rng, rng = jax.random.split(agent.rng)
        _, root, pooled, averaged, groups = target_values(agent, batch['next_observations'],
                                                        jax.random.fold_in(rng, 61723))
        raw_y = batch['rewards'] + cfg['discount'] * batch['masks'] * root
        y = jnp.clip(raw_y, *bounds)
        _, actor_key = jax.random.split(rng)
        def loss(params):
            qs = net.select('critic')(batch['observations'], actions=batch['actions'], params=params)
            q_loss = jnp.mean(jnp.sum((qs - y)**2, axis=0))
            flow_loss, info = agent.actor_loss(batch, params, actor_key)
            return q_loss + flow_loss, dict(critic_loss=q_loss, BC_loss=flow_loss,
                                            **{'actor/' + k: v for k, v in info.items()})
        new_net, logs = net.apply_loss_fn(loss)
        agent.target_update(new_net, 'critic')
        learner = base.replace(agent=agent.replace(network=new_net, rng=new_rng), q_updates=base.q_updates + 1)
        # Actor labels and deployment still use exactly nine old-state actions.
        _, key = jax.random.split(base.agent.rng)
        spec = cfg['onestep_specification']
        obs, noise, target, heads, _, _ = actor_core.teacher_batch(state, batch, key, spec)
        actor, info = state.actor.apply_loss_fn(
            lambda p: actor_core.actor_loss(state, obs, noise, target, heads, spec, p))
        logs.update({'deployment/' + k: v for k, v in info.items()})
        logs.update({'backup/clip_fraction': jnp.mean(raw_y != y),
            'backup/proposal_count': jnp.asarray(36.),
            'backup/pooled_minus_average_root_mean': (pooled - averaged).mean(),
            'backup/group_root_std_mean': groups.std(0).mean(), 'value/steps': jnp.asarray(0.)})
        return state.replace(base=learner, actor=actor, actor_updates=state.actor_updates + 1), logs
    return update


def make_probe(recipe, bounds):
    previous = reference.make_probe('g999_w512_n9', bounds)
    @jax.jit
    def probe(state, batch):
        result = previous(state, batch)
        agent = state.base.agent
        values, root, pooled, averaged, groups = target_values(agent, batch['next_observations'],
                                                             jax.random.PRNGKey(41019))
        if agent.config['target_reduction'] == 'pooled36':
            difference = values - root
            weight = jnp.where(difference >= 0, agent.config['expectile'], 1 - agent.config['expectile'])
            score = jnp.abs(jnp.mean(weight * difference, axis=0))
            ess = weight.sum(0)**2 / (weight**2).sum(0)
        else:
            grouped = values.reshape((4, 9, *values.shape[1:]))
            difference = grouped - groups[:, None]
            weight = jnp.where(difference >= 0, agent.config['expectile'], 1 - agent.config['expectile'])
            score = jnp.abs(jnp.mean(weight * difference, axis=1)).mean(0)
            ess = (weight.sum(1)**2 / (weight**2).sum(1)).mean(0)
        raw_y = batch['rewards'] + agent.config['discount'] * batch['masks'] * root
        y = jnp.clip(raw_y, *bounds)
        result['base'].update(y=y)
        result.update(diagnostic_raw_target=raw_y, diagnostic_final_target=y,
            diagnostic_outside=(raw_y != y).astype(jnp.float32),
            diagnostic_proposal_shape=jnp.asarray(values.shape), sampling_root=root,
            sampling_root_gap_to_max=values.max(0) - root,
            sampling_within_state_Q_std=values.std(0),
            sampling_absolute_score=score, sampling_expectile_ESS=ess,
            integration_pooled_minus_average=pooled - averaged,
            integration_group_root_std=groups.std(0))
        result['finite'] = result['finite'] & jnp.all(jnp.isfinite(y))
        return result
    return probe


def probe_summary(values, bounds):
    result = reference.probe_summary(values, bounds)
    for name in ('integration_pooled_minus_average', 'integration_group_root_std'):
        result[name + '_mean'] = float(np.asarray(values[name], np.float64).mean())
    return result


def source_paths():
    folder = Path(__file__).resolve().parent
    return list(dict.fromkeys([folder / n for n in ('feq_target_integration_core_v1.py',
        'train_feq_target_integration_v1.py', 'evaluate_feq_target_integration_v1.py',
        'manage_feq_target_integration_v1.py')] + reference.source_paths()))
