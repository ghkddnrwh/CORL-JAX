"""FEQ control: fit BC Flow first, then freeze it throughout Q/MDN training."""
from pathlib import Path

from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_width512_core_v1 as reference
from utils.codex.ukjo1.error_propagation.flow_iql_research import mixture_onestep_deploy_core_v1 as actor_core
from utils.codex.ukjo1.error_propagation.flow_iql_research import sample_budget_core_v1 as feq
from utils.codex.ukjo1.error_propagation.flow_iql_research import selection_v2
import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax


ENVIRONMENTS = reference.ENVIRONMENTS
RECIPES = ('g995_w512_pretrained_flow_n9',)
PRETRAIN_STEPS = 1000000
make_scan = reference.make_scan
actor_metadata = reference.actor_metadata
export_actor = reference.export_actor
make_actor_policy = reference.make_actor_policy
make_teacher_policy = reference.make_teacher_policy
return_bounds = reference.return_bounds
lean = reference.lean


def config_for(environment, recipe):
    assert recipe in RECIPES
    cfg = reference.config_for(environment, 'g995_w512_n9')
    cfg['flow_pretrain_steps'] = PRETRAIN_STEPS
    cfg['flow_frozen_during_Q_training'] = True
    cfg['onestep_specification'].update(name=recipe,
        flow_training_schedule='pretrain_then_freeze', flow_pretrain_steps=PRETRAIN_STEPS)
    return cfg


def create(seed, observations, actions, cfg, recipe):
    assert recipe in RECIPES
    return reference.create(seed, observations, actions, cfg, recipe)


@flax.struct.dataclass
class PretrainState:
    params: object
    opt_state: object
    rng: object
    updates: object


def create_pretrain_state(template):
    params = template.base.agent.network.params['modules_actor_flow']
    return PretrainState(params, optax.adam(template.base.agent.config['lr']).init(params),
                         template.base.agent.rng, jnp.asarray(0, jnp.int32))


def build_pretrain_update(template):
    agent = template.base.agent
    optimizer = optax.adam(agent.config['lr'])

    def update(state, batch):
        rng, key = jax.random.split(state.rng)
        _, actor_key = jax.random.split(key)

        def loss(params):
            all_params = {**agent.network.params, 'modules_actor_flow': params}
            return agent.actor_loss(batch, all_params, actor_key)[0]

        value, gradient = jax.value_and_grad(loss)(state.params)
        increments, opt_state = optimizer.update(gradient, state.opt_state, state.params)
        params = optax.apply_updates(state.params, increments)
        return state.replace(params=params, opt_state=opt_state, rng=rng,
                             updates=state.updates + 1), {'flow_matching_loss': value}
    return update


def install_pretrained_flow(fresh_state, flow_params):
    """Keep initial Q, target Q, V, MDN, RNGs and optimizer clocks intact."""
    base = fresh_state.base
    net = base.agent.network
    params = dict(net.params)
    params['modules_actor_flow'] = flow_params
    net = net.replace(params=params)
    return fresh_state.replace(base=base.replace(agent=base.agent.replace(network=net)))


def build_update(recipe, bounds):
    assert recipe in RECIPES

    def update(state, batch):
        base = state.base
        agent, net, cfg = base.agent, base.agent.network, base.agent.config
        new_rng, rng = jax.random.split(agent.rng)
        obs, noise = lean.bank(agent, batch['next_observations'],
                               jax.random.fold_in(rng, 61723), 9)
        actions = lean.flow(agent, obs, noise, 10)
        heads = net.select('target_critic')(obs, actions=actions)
        values = feq.aggregate(heads, cfg)
        root = selection_v2.empirical_expectile(values, cfg['expectile'])
        raw_y = batch['rewards'] + cfg['discount'] * batch['masks'] * root
        y = jnp.clip(raw_y, *bounds)

        def loss(params):
            # All bootstrap computations above use stored parameters. There is
            # no Flow loss and no gradient from the Q target into BC Flow.
            qs = net.select('critic')(batch['observations'], actions=batch['actions'], params=params)
            value = jnp.mean(jnp.sum((qs - y)**2, axis=0))
            return value, {'critic_loss': value}

        new_net, logs = net.apply_loss_fn(loss)
        agent.target_update(new_net, 'critic')
        agent = agent.replace(network=new_net, rng=new_rng)
        learner = base.replace(agent=agent, q_updates=base.q_updates + 1)
        _, teacher_rng = jax.random.split(base.agent.rng)
        spec = cfg['onestep_specification']
        ob, noises, target, teacher_heads, _, _ = actor_core.teacher_batch(state, batch, teacher_rng, spec)
        actor, actor_logs = state.actor.apply_loss_fn(
            lambda p: actor_core.actor_loss(state, ob, noises, target, teacher_heads, spec, p))
        logs.update({'deployment/' + k: v for k, v in actor_logs.items()})
        logs.update({'backup/clip_fraction': jnp.mean(raw_y != y),
                     'value/steps': jnp.asarray(0.), 'flow/updates_during_Q_phase': jnp.asarray(0.)})
        return state.replace(base=learner, actor=actor, actor_updates=state.actor_updates + 1), logs
    return update


def make_probe(recipe, bounds, expected_flow=None):
    assert recipe in RECIPES
    previous = reference.make_probe('g995_w512_n9', bounds)

    @jax.jit
    def probe(state, batch):
        result = previous(state, batch)
        if expected_flow is not None:
            differences = jax.tree_util.tree_map(lambda x, y: jnp.max(jnp.abs(x - y)),
                state.base.agent.network.params['modules_actor_flow'], expected_flow)
            drift = jnp.max(jnp.stack(jax.tree_util.tree_leaves(differences)))
            result['frozen_flow_max_abs_change'] = drift
            result['finite'] = result['finite'] & (drift == 0)
        return result
    return probe


def probe_summary(values, bounds):
    result = reference.probe_summary(values, bounds)
    if 'frozen_flow_max_abs_change' in values:
        result['frozen_flow_max_abs_change'] = float(np.asarray(values['frozen_flow_max_abs_change']))
    return result


def source_paths():
    folder = Path(__file__).resolve().parent
    return list(dict.fromkeys([folder / name for name in (
        'feq_flow_pretrain_core_v1.py', 'train_feq_flow_pretrain_v1.py',
        'evaluate_feq_flow_pretrain_v1.py', 'manage_feq_flow_pretrain_v1.py',
        'train_discount_0995_n9_v1.py',
    )] + reference.source_paths()))
