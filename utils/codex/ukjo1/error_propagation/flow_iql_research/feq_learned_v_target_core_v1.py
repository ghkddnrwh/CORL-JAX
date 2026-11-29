"""Width-512 FEQ target ablation: fit V on replay or nine flow actions.

The actor, flow, Q optimizer, target-Q EMA, replay, and deployment are the
existing FEQ implementation. Only the bootstrap target and one separate V
Adam update differ. Both Q and V targets use the pre-update network.
"""
from pathlib import Path

# The vendored JAX stack expects scipy.linalg.tril/triu; core applies the
# same compatibility shim used by every existing FEQ training run.
from utils.codex.ukjo1.error_propagation.flow_iql_research import core as _compatibility

import jax
import jax.numpy as jnp
import numpy as np
import optax

from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_width512_core_v1 as reference
from utils.codex.ukjo1.error_propagation.flow_iql_research import mixture_onestep_deploy_core_v1 as actor_core
from utils.codex.ukjo1.error_propagation.flow_iql_research import sample_budget_core_v1 as feq
from utils.codex.ukjo1.error_propagation.flow_iql_research import selection_v2


ENVIRONMENTS = reference.ENVIRONMENTS
RECIPES = ('g999_w512_v_data', 'g999_w512_v_flow9')
create = reference.create
make_scan = reference.make_scan
actor_metadata = reference.actor_metadata
export_actor = reference.export_actor
make_actor_policy = reference.make_actor_policy
make_teacher_policy = reference.make_teacher_policy
return_bounds = reference.return_bounds
lean = reference.lean


def config_for(environment, recipe):
    if recipe not in RECIPES:
        raise ValueError(recipe)
    cfg = reference.config_for(environment, 'g999_w512_n9')
    cfg['onestep_specification'].update(
        name=recipe,
        backup_kind='learned_v_from_data' if recipe.endswith('data') else 'learned_v_from_flow9',
        value_teacher_actions=1 if recipe.endswith('data') else 9,
    )
    cfg['backup_kind'] = cfg['onestep_specification']['backup_kind']
    return cfg


def teacher_values(agent, observations, actions, key, mode):
    """Old target-Q values; shape [B] for data, [9,B] for flow."""
    if mode == 'data':
        heads = agent.network.select('target_critic')(observations, actions=actions)
    else:
        obs, noise = lean.bank(agent, observations, key, 9)
        generated = lean.flow(agent, obs, noise, 10)
        heads = agent.network.select('target_critic')(obs, actions=generated)
    return jax.lax.stop_gradient(feq.aggregate(heads, agent.config))


def build_update(recipe, bounds):
    if recipe not in RECIPES:
        raise ValueError(recipe)
    mode = 'data' if recipe.endswith('data') else 'flow9'

    def update(state, batch):
        base = state.base
        agent, net, cfg = base.agent, base.agent.network, base.agent.config
        new_rng, rng = jax.random.split(agent.rng)
        values = teacher_values(agent, batch['observations'], batch['actions'],
                                jax.random.fold_in(rng, 61723), mode)
        old_v = net.select('value')(batch['next_observations'])
        raw_y = batch['rewards'] + cfg['discount'] * batch['masks'] * old_v
        y = jnp.clip(raw_y, *bounds)

        def v_loss(params):
            v = net.select('value')(
                batch['observations'],
                params={**net.params, 'modules_value': params},
            )
            diff = values - v if mode == 'data' else values - v[None, :]
            weight = jnp.where(diff >= 0, cfg['expectile'], 1 - cfg['expectile'])
            return jnp.mean(weight * diff**2)

        v_old = net.params['modules_value']
        v_before = v_loss(v_old)
        v_grad = jax.grad(v_loss)(v_old)
        v_step, v_opt = optax.adam(cfg['lr']).update(v_grad, base.v_opt, v_old)
        v_new = optax.apply_updates(v_old, v_step)

        _, actor_key = jax.random.split(rng)
        def q_flow_loss(params):
            q = net.select('critic')(batch['observations'], actions=batch['actions'], params=params)
            q_loss = jnp.mean(jnp.sum((q - y) ** 2, axis=0))
            flow_loss, flow_info = agent.actor_loss(batch, params, actor_key)
            return q_loss + flow_loss, dict(
                critic_loss=q_loss, BC_loss=flow_loss,
                **{'actor/' + k: v for k, v in flow_info.items()},
            )

        new_net, logs = net.apply_loss_fn(q_flow_loss)
        # Q/Flow use their original joint Adam. V has its own Adam clock.
        new_net.params['modules_value'] = v_new
        agent.target_update(new_net, 'critic')
        updated_agent = agent.replace(network=new_net, rng=new_rng)
        logs.update({
            'value/loss_before': v_before,
            'value/loss_after': v_loss(v_new),
            'value/steps': jnp.asarray(1., jnp.float32),
            'value/teacher_count': jnp.asarray(1 if mode == 'data' else 9, jnp.float32),
            'backup/clip_fraction': jnp.mean((raw_y != y).astype(jnp.float32)),
            'backup/lower_out_of_bounds_fraction': jnp.mean((raw_y < bounds[0]).astype(jnp.float32)),
            'backup/upper_out_of_bounds_fraction': jnp.mean((raw_y > bounds[1]).astype(jnp.float32)),
            'backup/would_clip_abs_mean': jnp.mean(jnp.abs(raw_y - y)),
        })
        new_base = base.replace(agent=updated_agent, v_opt=v_opt,
                                v_updates=base.v_updates + 1, q_updates=base.q_updates + 1)

        # Preserve the old-state MDN teacher, random stream and optimizer.
        _, teacher_rng = jax.random.split(base.agent.rng)
        spec = base.agent.config['onestep_specification']
        obs, noise, target, heads, _, _ = actor_core.teacher_batch(state, batch, teacher_rng, spec)
        actor, info = state.actor.apply_loss_fn(
            lambda p: actor_core.actor_loss(state, obs, noise, target, heads, spec, p))
        logs.update({'deployment/' + k: v for k, v in info.items()})
        return state.replace(base=new_base, actor=actor,
                             actor_updates=state.actor_updates + 1), logs

    return update


def make_probe(recipe, bounds):
    mode = 'data' if recipe.endswith('data') else 'flow9'
    previous = reference.make_probe('g999_w512_n9', bounds)

    @jax.jit
    def probe(state, batch):
        result = previous(state, batch)
        base = state.base
        agent, net, cfg = base.agent, base.agent.network, base.agent.config
        current = batch['observations'][:256]
        actions = batch['actions'][:256]
        values = teacher_values(agent, current, actions, jax.random.PRNGKey(41019), mode)
        v = net.select('value')(current)
        if mode == 'flow9':
            flow_values = values
        else:
            flow_values = teacher_values(agent, current, actions, jax.random.PRNGKey(41019), 'flow9')
        diff = flow_values - v[None, :]
        score = jnp.mean(jnp.where(diff >= 0, cfg['expectile'], 1-cfg['expectile']) * diff, axis=0)
        current_root = selection_v2.empirical_expectile(flow_values, cfg['expectile'])
        next_v = net.select('value')(batch['next_observations'])
        raw_y = batch['rewards'] + cfg['discount'] * batch['masks'] * next_v
        y = jnp.clip(raw_y, *bounds)
        finite = result['finite'] & jnp.all(jnp.isfinite(v)) & jnp.all(jnp.isfinite(y))
        result['base'].update(y=y, finite=finite)
        result.update(finite=finite, diagnostic_raw_target=raw_y,
                      diagnostic_final_target=y,
                      diagnostic_outside=(raw_y != y).astype(jnp.float32),
                      value_probe=v,
                      value_teacher_expectile=current_root,
                      value_score=score)
        return result

    return probe


def probe_summary(values, bounds):
    result = reference.probe_summary(values, bounds)
    v = np.asarray(values['value_probe'], np.float64)
    root = np.asarray(values['value_teacher_expectile'], np.float64)
    score = np.asarray(values['value_score'], np.float64)
    result.update(value_fit_rms=float(np.sqrt(np.mean((v-root)**2))),
                  value_score_rms=float(np.sqrt(np.mean(score**2))),
                  value_score_mean=float(np.mean(score)))
    return result


def source_paths():
    folder = Path(__file__).resolve().parent
    return [folder / name for name in (
        'feq_learned_v_target_core_v1.py',
        'train_feq_learned_v_target_v1.py',
        'evaluate_feq_learned_v_target_v1.py',
        'manage_feq_learned_v_target_v1.py',
    )] + reference.source_paths()
