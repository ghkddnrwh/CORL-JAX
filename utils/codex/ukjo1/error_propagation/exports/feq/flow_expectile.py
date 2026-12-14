"""Behavioral Flow, target EMA, sample expectile, and the OGBench bounds."""

import jax
import jax.numpy as jnp


# Source: flow_iql_research/efficient_mean_core_v1.py:82
def bank(agent,observations,key,n=9):
    action_key,_=jax.random.split(key)
    shape=(n,*observations.shape[:-1],agent.config['action_dim'])
    noises=jax.random.normal(action_key,shape)
    obs=jnp.broadcast_to(observations,(n,*observations.shape))
    return obs,noises


# Source: flow_iql_research/efficient_mean_core_v1.py:73
def flow(agent,observations,noises,steps=10):
    name='actor_flow' if 'modules_actor_flow' in agent.network.params else 'actor_bc_flow'
    actions=noises
    for index in range(steps):
        times=jnp.full((*actions.shape[:-1],1),index/steps)
        actions=actions+agent.network.select(name)(observations,actions,times,is_encoded=True)/steps
    return jnp.clip(actions,-1,1)


# Methods from the vendored IFQL agent, shown here with their original self argument.
# Source: flow_iql_research/vendor/ifql.py:60
def actor_loss(self, batch, grad_params, rng=None):
    """Compute the behavioral flow-matching actor loss."""
    batch_size, action_dim = batch['actions'].shape
    rng, x_rng, t_rng = jax.random.split(rng, 3)

    x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
    x_1 = batch['actions']
    t = jax.random.uniform(t_rng, (batch_size, 1))
    x_t = (1 - t) * x_0 + t * x_1
    vel = x_1 - x_0

    pred = self.network.select('actor_flow')(batch['observations'], x_t, t, params=grad_params)
    actor_loss = jnp.mean((pred - vel) ** 2)

    return actor_loss, {
        'actor_loss': actor_loss,
    }


# Source: flow_iql_research/vendor/ifql.py:100
def target_update(self, network, module_name):
    """Update the target network."""
    new_target_params = jax.tree_util.tree_map(
        lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
        self.network.params[f'modules_{module_name}'],
        self.network.params[f'modules_target_{module_name}'],
    )
    network.params[f'modules_target_{module_name}'] = new_target_params


# Source: flow_iql_research/sample_budget_core_v1.py:46
def aggregate(heads, cfg):
    assert cfg['backup_Q_aggregation'] in ('mean', 'min')
    return heads.min(0) if cfg['backup_Q_aggregation'] == 'min' else heads.mean(0)


# Source: flow_iql_research/selection_v2.py:15
def empirical_expectile(q,expectile):
    """Exact piecewise-linear root, centered for numerical conditioning; axis0."""
    n=q.shape[0]
    center=q.mean(axis=0)
    ordered=jnp.sort(q-center,axis=0)
    prefix=jnp.concatenate([jnp.zeros_like(ordered[:1]),jnp.cumsum(ordered,axis=0)],axis=0)
    count=jnp.arange(n+1,dtype=q.dtype).reshape((n+1,)+(1,)*(q.ndim-1))
    denominator=(1-expectile)*count+expectile*(n-count)
    roots=((1-expectile)*prefix+expectile*(prefix[-1]-prefix))/denominator
    lower=jnp.concatenate([jnp.full_like(ordered[:1],-jnp.inf),ordered],axis=0)
    upper=jnp.concatenate([ordered,jnp.full_like(ordered[:1],jnp.inf)],axis=0)
    violation=jnp.maximum(lower-roots,0)+jnp.maximum(roots-upper,0)
    index=jnp.argmin(violation,axis=0)
    return jnp.take_along_axis(roots,index[None,...],axis=0)[0]+center


# Source: propagation_research/reward_bounds.py:9
REWARD_COMPONENTS = {
    "antmaze-large-navigate-singletask-v0": 1,
    "humanoidmaze-medium-navigate-singletask-v0": 1,
    "humanoidmaze-large-navigate-singletask-v0": 1,
    "antsoccer-arena-navigate-singletask-v0": 1,
    "cube-single-play-singletask-v0": 1,
    "cube-double-play-singletask-v0": 2,
    "puzzle-3x3-play-singletask-v0": 9,
    "puzzle-4x4-play-singletask-v0": 16,
    "scene-play-singletask-v0": 5,
}


# Source: propagation_research/reward_bounds.py:22
def return_bounds(environment, discount, reward_min, reward_max, source="empirical"):
    if source == "ogbench":
        lower, upper = -REWARD_COMPONENTS[environment], 0.
        if not lower <= reward_min <= reward_max <= upper:
            raise ValueError("Observed rewards contradict the declared OGBench reward bounds")
    elif source == "empirical":
        lower, upper = reward_min, reward_max
    else:
        raise ValueError(f"Unknown reward bound source: {source}")
    return min(lower, 0.)/(1-discount), max(upper, 0.)/(1-discount)

# The experiment wrapper adds AntMaze Giant with one reward component.
