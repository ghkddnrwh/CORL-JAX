"""Direct expectile TD regression with matched FEQ and learned-V controls.

score9 minimizes 2 E_k[w_tau(z_k-Q) (z_k-Q)^2], with stopped, bounded
z_k = r + gamma*m*Q_target(s', Flow(s', noise_k)). No V is learned.
feq_clip9 regresses to the sample expectile of the SAME bounded z bank;
it isolates the score-versus-root distinction from the order of clipping.
feq9 and B preserve the previous algorithms. All rules share one trace.

Population equivalence to the action-expectile Bellman operator requires
deterministic rewards/transitions, inactive clipping and exact regression.
Under stochastic transitions this also applies an expectile across transition
outcomes, and with shared features it changes the regression projection.
"""
from pathlib import Path
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_width512_core_v1 as reference
from utils.codex.ukjo1.error_propagation.flow_iql_research import sample_budget_core_v1 as feq
from utils.codex.ukjo1.error_propagation.flow_iql_research import mixture_onestep_deploy_core_v1 as actor_core
from utils.codex.ukjo1.error_propagation.flow_iql_research import selection_v2
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import optax

ENVIRONMENTS = reference.ENVIRONMENTS
RECIPES = ('feq9', 'B', 'score9', 'feq_clip9')
COMMON_NAME = 'g999_w512_common_direct_score'
make_scan = reference.make_scan
actor_metadata = reference.actor_metadata
export_actor = reference.export_actor
make_actor_policy = reference.make_actor_policy
make_teacher_policy = reference.make_teacher_policy
return_bounds = reference.return_bounds
lean = reference.lean


@struct.dataclass
class State:
    base: object
    actor: object
    actor_updates: object
    rule: object


def config_for(environment, recipe):
    if recipe not in RECIPES:
        raise ValueError(recipe)
    cfg = reference.config_for(environment, 'g999_w512_n9')
    cfg['onestep_specification']['name'] = COMMON_NAME
    cfg['experiment_rules'] = RECIPES
    return cfg


def create(seed, observations, actions, cfg, recipe):
    old = reference.create(seed, observations, actions, cfg, COMMON_NAME)
    return State(old.base, old.actor, old.actor_updates,
                 jnp.asarray(RECIPES.index(recipe), jnp.int32))


def learned_value(recipe):
    return recipe == 'B'


def proposals(agent, observations, key):
    obs, noise = lean.bank(agent, observations, key, 9)
    return obs, lean.flow(agent, obs, noise, 10)


def score_loss(q, target_bank, tau):
    """q [heads,batch], target_bank [candidates,batch]; mean candidates/batch.

    Factor 2 matches ordinary squared-error regression at tau=0.5.
    Both target values and the piecewise-constant weights have no gradient.
    """
    residual = jax.lax.stop_gradient(target_bank)[:, None, :] - q[None, :, :]
    weights = jax.lax.stop_gradient(jnp.where(residual >= 0, tau, 1 - tau))
    return jnp.mean(jnp.sum(2 * weights * residual**2, axis=1))


def targets(state, batch, key, bounds):
    agent = state.base.agent
    net, cfg = agent.network, agent.config
    obs, actions = proposals(agent, batch['next_observations'], key)
    current = feq.aggregate(net.select('target_critic')(obs, actions=actions), cfg)
    root9 = selection_v2.empirical_expectile(current, cfg['expectile'])
    r, scale = batch['rewards'], cfg['discount'] * batch['masks']
    raw_bank = r[None, :] + scale[None, :] * current
    bank = jnp.clip(raw_bank, *bounds)
    raw_y = r + scale * root9
    raw_y = jnp.where(state.rule == 1,
        r + scale * net.select('value')(batch['next_observations']), raw_y)
    ordinary_y = jnp.clip(raw_y, *bounds)
    bank_root = selection_v2.empirical_expectile(bank, cfg['expectile'])
    y = jnp.where((state.rule == 2) | (state.rule == 3), bank_root, ordinary_y)
    # For score9, y is the minimizer of this one batch's scalar loss, NOT a
    # scalar training target. The update below uses the full bank directly.
    return jax.lax.stop_gradient(y), jax.lax.stop_gradient(bank), raw_y, raw_bank, root9


def build_update(recipe, bounds):
    if recipe not in RECIPES:
        raise ValueError(recipe)

    def update(state, batch):
        base = state.base
        agent, net, cfg = base.agent, base.agent.network, base.agent.config
        new_rng, rng = jax.random.split(agent.rng)
        key = jax.random.fold_in(rng, 61723)
        y, bank, raw_y, raw_bank, root9 = targets(state, batch, key, bounds)
        use_v = state.rule == 1

        def fit_v(_):
            obs, actions = proposals(agent, batch['observations'], key)
            teacher = jax.lax.stop_gradient(feq.aggregate(
                net.select('target_critic')(obs, actions=actions), cfg))
            def objective(params):
                v = net.select('value')(batch['observations'],
                    params={**net.params, 'modules_value': params})
                diff = teacher - v
                weight = jnp.where(diff >= 0, cfg['expectile'], 1-cfg['expectile'])
                return jnp.mean(weight * diff**2)
            loss, grad = jax.value_and_grad(objective)(net.params['modules_value'])
            delta, opt = optax.adam(cfg['lr']).update(grad, base.v_opt, net.params['modules_value'])
            return optax.apply_updates(net.params['modules_value'], delta), opt, loss
        v_new, v_opt, v_loss = jax.lax.cond(use_v, fit_v,
            lambda _: (net.params['modules_value'], base.v_opt, jnp.asarray(0.)), None)

        _, actor_key = jax.random.split(rng)
        def loss(params):
            q = net.select('critic')(batch['observations'], actions=batch['actions'], params=params)
            td = q - y
            ordinary = jnp.mean(jnp.sum(td**2, axis=0))
            direct = score_loss(q, bank, cfg['expectile'])
            q_loss = jnp.where(state.rule == 2, direct, ordinary)
            residual = bank[:, None, :] - q[None, :, :]
            weights = jnp.where(residual >= 0, cfg['expectile'], 1-cfg['expectile'])
            score = jnp.mean(weights * residual, axis=0)
            flow_loss, info = agent.actor_loss(batch, params, actor_key)
            return q_loss + flow_loss, dict(critic_loss=q_loss, BC_loss=flow_loss,
                td_abs_mean=jnp.abs(td).mean(), td_fourth_moment=(td**4).mean(),
                score_rms=jnp.sqrt(jnp.mean(score**2)), score_mean=score.mean(),
                score_weight_mean=weights.mean(), score_loss_diagnostic=direct,
                root_mse_diagnostic=ordinary,
                **{'actor/' + k: v for k, v in info.items()})
        gradients, logs = jax.grad(loss, has_aux=True)(net.params)
        delta, opt_state = net.tx.update(gradients, net.opt_state, net.params)
        new_net = net.replace(step=net.step + 1, opt_state=opt_state,
                              params=optax.apply_updates(net.params, delta))
        new_net.params['modules_value'] = v_new
        # Preserve inherited target timing: EMA uses the pre-update online Q.
        agent.target_update(new_net, 'critic')
        learner = base.replace(agent=agent.replace(network=new_net, rng=new_rng),
            q_updates=base.q_updates + 1, v_updates=base.v_updates + use_v.astype(jnp.int32), v_opt=v_opt)
        _, teacher_rng = jax.random.split(base.agent.rng)
        spec = cfg['onestep_specification']
        obs, noise, target, heads, _, _ = actor_core.teacher_batch(state, batch, teacher_rng, spec)
        actor, info = state.actor.apply_loss_fn(
            lambda p: actor_core.actor_loss(state, obs, noise, target, heads, spec, p))
        logs.update({'deployment/' + k: v for k, v in info.items()})
        original_y = jnp.clip(batch['rewards'] + cfg['discount'] * batch['masks'] * root9, *bounds)
        bank_root = selection_v2.empirical_expectile(bank, cfg['expectile'])
        logs.update({'value/loss_before': v_loss, 'value/steps': use_v.astype(jnp.float32),
            'backup/clip_fraction': jnp.mean(raw_y != jnp.clip(raw_y, *bounds)),
            'backup/candidate_clip_fraction': jnp.mean(raw_bank != bank),
            'backup/clipping_order_gap_rms': jnp.sqrt(jnp.mean((original_y-bank_root)**2)),
            'backup/proposal_count': jnp.asarray(9.), 'critic/effective_lr': jnp.asarray(cfg['lr'])})
        return state.replace(base=learner, actor=actor, actor_updates=state.actor_updates+1), logs
    return update


def make_probe(recipe, bounds):
    previous = reference.make_probe('g999_w512_n9', bounds)
    @jax.jit
    def probe(state, batch):
        result = previous(state, batch)
        agent, cfg = state.base.agent, state.base.agent.config
        y, bank, raw_y, raw_bank, root9 = targets(state, batch, jax.random.PRNGKey(41019), bounds)
        scale = cfg['discount'] * batch['masks']
        root = jnp.where(scale > 0, (y-batch['rewards'])/jnp.maximum(scale, 1e-8), 0.)
        obs, actions = proposals(agent, batch['observations'], jax.random.PRNGKey(74191))
        ranking_q = agent.network.select('critic')(obs, actions=actions).min(0)
        teacher = feq.aggregate(agent.network.select('target_critic')(obs, actions=actions), cfg)
        v = agent.network.select('value')(batch['observations'])
        diff = teacher-v
        v_score = jnp.mean(jnp.where(diff >= 0, cfg['expectile'], 1-cfg['expectile']) * diff, axis=0)
        q = agent.network.select('critic')(batch['observations'], actions=batch['actions'])
        residual = bank[:, None, :] - q[None, :, :]
        score = jnp.mean(jnp.where(residual >= 0, cfg['expectile'], 1-cfg['expectile'])*residual, axis=0)
        result['base'].update(y=y)
        result.update(diagnostic_raw_target=raw_y, diagnostic_final_target=y,
            diagnostic_outside=(raw_y != jnp.clip(raw_y, *bounds)).astype(jnp.float32),
            stability_candidate_q=ranking_q, stability_root=root, stability_direct_root=root9,
            stability_v_score=v_score, stability_v_fit_error=v-selection_v2.empirical_expectile(teacher, cfg['expectile']),
            score_critic=score, score_target_bank_std=bank.std(0),
            score_candidate_clipped=(raw_bank != bank).astype(jnp.float32))
        return result
    return probe


def probe_summary(values, bounds):
    result = reference.probe_summary(values, bounds)
    for key in ('stability_v_score', 'stability_v_fit_error', 'score_critic',
                'score_target_bank_std', 'score_candidate_clipped'):
        x = np.asarray(values[key], np.float64)
        result[key+'_mean'] = float(x.mean())
        result[key+'_rms'] = float(np.sqrt((x*x).mean()))
    ordered = np.sort(np.asarray(values['stability_candidate_q']), axis=0)
    result['ranking_top2_margin_median'] = float(np.median(ordered[-1]-ordered[-2]))
    return result


def source_paths():
    folder = Path(__file__).resolve().parent
    return list(dict.fromkeys([folder/n for n in (
        'feq_direct_score_core_v1.py', 'train_feq_direct_score_v1.py',
        'evaluate_feq_direct_score_v1.py', 'manage_feq_direct_score_v1.py')]
        + reference.source_paths()))
