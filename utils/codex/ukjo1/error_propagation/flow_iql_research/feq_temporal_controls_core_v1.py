"""FEQ/B controls with a shared dynamic training graph and fixed random streams.

Rules: FEQ9, learned-V B, sample-root-regression V, temporal target-Q average,
and critic-only cosine decay. The last two rules do not learn a V function.
History is a rolling, uniformly sampled set; performance never selects it.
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
RECIPES = ('feq9', 'B', 'V_root9', 'temporal4', 'q_cosine')
COMMON_NAME = 'g999_w512_common_temporal_controls'
HISTORY_SIZE = 4
HISTORY_PERIOD = 1000
DECAY_START = 500000
DECAY_END = 1000000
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
    history: object
    history_steps: object


def config_for(environment, recipe):
    if recipe not in RECIPES:
        raise ValueError(recipe)
    cfg = reference.config_for(environment, 'g999_w512_n9')
    # The dynamic rule lives in State and the run identity, not static agent
    # config. All methods thus use the same traced update for a given shape.
    cfg['onestep_specification']['name'] = COMMON_NAME
    cfg['experiment_rules'] = RECIPES
    return cfg


def create(seed, observations, actions, cfg, recipe):
    old = reference.create(seed, observations, actions, cfg, COMMON_NAME)
    history = jax.tree_util.tree_map(
        lambda x: jnp.repeat(x[None], HISTORY_SIZE, axis=0),
        old.base.agent.network.params['modules_target_critic'])
    return State(old.base, old.actor, old.actor_updates,
                 jnp.asarray(RECIPES.index(recipe), jnp.int32), history,
                 jnp.zeros(HISTORY_SIZE, jnp.int32))


def learned_value(recipe):
    return recipe in ('B', 'V_root9')


def critic_scale(step):
    phase = jnp.clip((step - DECAY_START) / (DECAY_END - DECAY_START), 0., 1.)
    return .1 + .9 * .5 * (1 + jnp.cos(jnp.pi * phase))


def proposals(agent, observations, key):
    obs, noise = lean.bank(agent, observations, key, 9)
    return obs, lean.flow(agent, obs, noise, 10)


def bootstrap(state, observations, key):
    agent = state.base.agent
    net, cfg = agent.network, agent.config
    obs, actions = proposals(agent, observations, key)
    heads = net.select('target_critic')(obs, actions=actions)
    current = feq.aggregate(heads, cfg)
    root9 = selection_v2.empirical_expectile(current, cfg['expectile'])

    def temporal(_):
        def one(params):
            values = net.select('target_critic')(
                obs, actions=actions, params={**net.params, 'modules_target_critic': params})
            return feq.aggregate(values, cfg)
        # lax.map keeps four forward activations from being resident at once.
        estimates = jax.lax.map(one, state.history)
        average = estimates.mean(0)
        return selection_v2.empirical_expectile(average, cfg['expectile'])

    direct = jax.lax.cond(state.rule == 3, temporal, lambda _: root9, None)
    v = net.select('value')(observations)
    root = jnp.where((state.rule == 1) | (state.rule == 2), v, direct)
    return root, root9, current


def build_update(recipe, bounds):
    if recipe not in RECIPES:
        raise ValueError(recipe)

    def update(state, batch):
        base = state.base
        agent, net, cfg = base.agent, base.agent.network, base.agent.config
        new_rng, rng = jax.random.split(agent.rng)
        key = jax.random.fold_in(rng, 61723)
        root, root9, _ = bootstrap(state, batch['next_observations'], key)
        raw_y = batch['rewards'] + cfg['discount'] * batch['masks'] * root
        y = jax.lax.stop_gradient(jnp.clip(raw_y, *bounds))
        use_v = (state.rule == 1) | (state.rule == 2)

        def fit_v(_):
            obs, actions = proposals(agent, batch['observations'], key)
            teachers = jax.lax.stop_gradient(feq.aggregate(
                net.select('target_critic')(obs, actions=actions), cfg))
            sample_root = selection_v2.empirical_expectile(teachers, cfg['expectile'])
            def objective(params):
                v = net.select('value')(batch['observations'],
                    params={**net.params, 'modules_value': params})
                diff = teachers - v
                weights = jnp.where(diff >= 0, cfg['expectile'], 1 - cfg['expectile'])
                b_loss = jnp.mean(weights * diff**2)
                root_loss = jnp.mean((sample_root - v)**2)
                return jnp.where(state.rule == 1, b_loss, root_loss)
            loss, grad = jax.value_and_grad(objective)(net.params['modules_value'])
            delta, opt = optax.adam(cfg['lr']).update(grad, base.v_opt, net.params['modules_value'])
            params = optax.apply_updates(net.params['modules_value'], delta)
            return params, opt, loss
        v_new, v_opt, v_loss = jax.lax.cond(use_v, fit_v,
            lambda _: (net.params['modules_value'], base.v_opt, jnp.asarray(0.)), None)

        _, actor_key = jax.random.split(rng)
        def loss(params):
            q = net.select('critic')(batch['observations'], actions=batch['actions'], params=params)
            td = q - y
            q_loss = jnp.mean(jnp.sum(td**2, axis=0))
            flow_loss, info = agent.actor_loss(batch, params, actor_key)
            return q_loss + flow_loss, dict(critic_loss=q_loss, BC_loss=flow_loss,
                td_abs_mean=jnp.abs(td).mean(), td_fourth_moment=(td**4).mean(),
                **{'actor/' + k: v for k, v in info.items()})
        gradients, logs = jax.grad(loss, has_aux=True)(net.params)
        updates, opt_state = net.tx.update(gradients, net.opt_state, net.params)
        scale = jnp.where(state.rule == 4, critic_scale(base.q_updates + 1), 1.)
        # Scale Adam's actual update, retaining its moments/clock. Only Q is
        # annealed; Flow, V, MDN and target EMA keep their original settings.
        updates['modules_critic'] = jax.tree_util.tree_map(
            lambda delta: scale * delta, updates['modules_critic'])
        new_net = net.replace(step=net.step + 1, opt_state=opt_state,
                              params=optax.apply_updates(net.params, updates))
        new_net.params['modules_value'] = v_new
        # Preserve the inherited one-step timing (EMA uses pre-update online Q).
        agent.target_update(new_net, 'critic')
        step = base.q_updates + 1
        def refresh(history):
            index = (step // HISTORY_PERIOD - 1) % HISTORY_SIZE
            return jax.tree_util.tree_map(lambda ring, p: ring.at[index].set(p),
                history, new_net.params['modules_target_critic'])
        history = jax.lax.cond(step % HISTORY_PERIOD == 0, refresh, lambda x: x, state.history)
        history_steps = jax.lax.cond(step % HISTORY_PERIOD == 0,
            lambda x: x.at[(step // HISTORY_PERIOD - 1) % HISTORY_SIZE].set(step),
            lambda x: x, state.history_steps)
        learner = base.replace(agent=agent.replace(network=new_net, rng=new_rng),
            q_updates=step, v_updates=base.v_updates + use_v.astype(jnp.int32), v_opt=v_opt)

        _, teacher_rng = jax.random.split(base.agent.rng)
        spec = cfg['onestep_specification']
        obs, noise, target, heads, _, _ = actor_core.teacher_batch(state, batch, teacher_rng, spec)
        actor, info = state.actor.apply_loss_fn(
            lambda p: actor_core.actor_loss(state, obs, noise, target, heads, spec, p))
        logs.update({'deployment/' + k: v for k, v in info.items()})
        logs.update({'value/loss_before': v_loss, 'value/steps': use_v.astype(jnp.float32),
            'backup/clip_fraction': jnp.mean(raw_y != y), 'backup/proposal_count': jnp.asarray(9.),
            'backup/root_minus_direct9_mean': (root - root9).mean(),
            'backup/root_minus_direct9_rms': jnp.sqrt(jnp.mean((root - root9)**2)),
            'critic/effective_lr': cfg['lr'] * scale})
        return state.replace(base=learner, actor=actor, actor_updates=state.actor_updates + 1,
                             history=history, history_steps=history_steps), logs
    return update


def make_probe(recipe, bounds):
    previous = reference.make_probe('g999_w512_n9', bounds)
    @jax.jit
    def probe(state, batch):
        result = previous(state, batch)
        agent = state.base.agent
        root, direct, _ = bootstrap(state, batch['next_observations'], jax.random.PRNGKey(41019))
        raw_y = batch['rewards'] + agent.config['discount'] * batch['masks'] * root
        y = jnp.clip(raw_y, *bounds)
        obs, actions = proposals(agent, batch['observations'], jax.random.PRNGKey(74191))
        ranking_q = agent.network.select('critic')(obs, actions=actions).min(0)
        teacher = feq.aggregate(agent.network.select('target_critic')(obs, actions=actions), agent.config)
        v = agent.network.select('value')(batch['observations'])
        diff = teacher - v
        score = jnp.mean(jnp.where(diff >= 0, agent.config['expectile'], 1-agent.config['expectile']) * diff, axis=0)
        result['base'].update(y=y)
        result.update(diagnostic_raw_target=raw_y, diagnostic_final_target=y,
            diagnostic_outside=(raw_y != y).astype(jnp.float32), stability_candidate_q=ranking_q,
            stability_root=root, stability_direct_root=direct, stability_v_score=score,
            stability_v_fit_error=v-selection_v2.empirical_expectile(teacher, agent.config['expectile']))
        return result
    return probe


def probe_summary(values, bounds):
    result = reference.probe_summary(values, bounds)
    for key in ('stability_v_score', 'stability_v_fit_error'):
        x = np.asarray(values[key], np.float64)
        result[key + '_mean'] = float(x.mean())
        result[key + '_rms'] = float(np.sqrt((x*x).mean()))
    q = np.asarray(values['stability_candidate_q'])
    ordered = np.sort(q, axis=0)
    result['ranking_top2_margin_median'] = float(np.median(ordered[-1] - ordered[-2]))
    return result


def source_paths():
    folder = Path(__file__).resolve().parent
    return list(dict.fromkeys([folder / n for n in (
        'feq_temporal_controls_core_v1.py', 'train_feq_temporal_controls_v1.py',
        'evaluate_feq_temporal_controls_v1.py', 'manage_feq_temporal_controls_v1.py')]
        + reference.source_paths()))
