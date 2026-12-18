from pathlib import Path
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_temporal_controls_core_v1 as c
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_learned_v_target_core_v1 as b
import jax, jax.numpy as jnp, numpy as np, flax.serialization as serial
import json, hashlib

from utils.codex.ukjo1.error_propagation.flow_iql_research.log_paths import DIAGNOSIS_ROOT
cfg=c.config_for('cube-double-play-singletask-v0','feq9')
cfg.update(actor_hidden_dims=(32,)*4,value_hidden_dims=(32,)*4,batch_size=8)
rng=np.random.RandomState(12)
batches={k:jnp.asarray(v) for k,v in dict(observations=rng.randn(100,8,5).astype('float32'),actions=np.tanh(rng.randn(100,8,2)).astype('float32'),next_observations=rng.randn(100,8,5).astype('float32'),rewards=-rng.rand(100,8).astype('float32'),masks=np.ones((100,8),np.float32)).items()}
scan=c.make_scan(c.build_update('feq9',(-1000.,0.)))
def init(recipe):return c.create(0,jnp.zeros((1,5)),jnp.zeros((1,2)),dict(cfg),recipe)
def same(a,b):
 for x,y in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)):np.testing.assert_array_equal(x,y)
def maxdiff(a,b):return max(float(np.max(np.abs(np.asarray(x)-np.asarray(y)))) for x,y in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)))
states={}
for recipe in c.RECIPES:
 s,logs=scan(init(recipe),batches);jax.block_until_ready(s.base.q_updates)
 assert int(s.base.q_updates)==100 and int(s.base.v_updates)==(100 if c.learned_value(recipe) else 0)
 assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(s))
 states[recipe]=s
 print('trained',recipe,flush=True)
for recipe,s in states.items():
 same(s.base.agent.network.params['modules_actor_flow'],states['feq9'].base.agent.network.params['modules_actor_flow'])
 same(s.base.agent.rng,states['feq9'].base.agent.rng)
# Complete save/restore includes rule, rolling snapshots and optimizer states.
original=states['temporal4'];restored=serial.from_state_dict(init('temporal4'),serial.to_state_dict(original))
a,_=scan(original,batches);d,_=scan(restored,batches);same(a,d)
# Ring refresh only at its predetermined boundary, using the returned target.
s=init('temporal4');s=s.replace(base=s.base.replace(q_updates=jnp.asarray(999)))
out,_=scan(s,{k:v[:1] for k,v in batches.items()})
same(jax.tree_util.tree_map(lambda x:x[0],out.history),out.base.agent.network.params['modules_target_critic'])
assert np.asarray(out.history_steps).tolist()==[1000,0,0,0]
unchanged,_=scan(init('temporal4'),{k:v[:1] for k,v in batches.items()});same(unchanged.history,init('temporal4').history)
# A bank of identical snapshots gives the current-Q sample expectile.
obs=batches['next_observations'][0]
r,r9,_=c.bootstrap(init('temporal4'),obs,jax.random.PRNGKey(55));np.testing.assert_allclose(r,r9,atol=1e-6)
np.testing.assert_allclose([c.critic_scale(t) for t in (0,500000,750000,1000000)],[1,1,.55,.1],atol=1e-6)
# First update agrees with the existing FEQ/B rules to floating-point tolerance.
errors={}
for recipe,mod,old_recipe in [('feq9',c.reference,'g999_w512_n9'),('B',b,'g999_w512_v_flow9')]:
 oldcfg=mod.config_for('cube-double-play-singletask-v0',old_recipe)
 oldcfg.update(actor_hidden_dims=(32,)*4,value_hidden_dims=(32,)*4,batch_size=8)
 old=mod.create(0,jnp.zeros((1,5)),jnp.zeros((1,2)),oldcfg,old_recipe)
 old,_=mod.make_scan(mod.build_update(old_recipe,(-1000.,0.)))(old,{k:v[:1] for k,v in batches.items()})
 new,_=scan(init(recipe),{k:v[:1] for k,v in batches.items()})
 e=maxdiff(old.base.agent.network.params,new.base.agent.network.params);assert e<1e-5,e;errors[recipe]=e
report=dict(core_sha256=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest(), status='pass',updates_per_method=100,methods=list(c.RECIPES),flow_bitwise_equal=True,rng_bitwise_equal=True,resume_exact=True,ring_boundary_correct=True,identical_history_matches_direct_expectile=True,critic_schedule_correct=True,first_update_max_difference=errors,scope='CPU functional validation, width32 batch8; not performance evidence')
(DIAGNOSIS_ROOT / 'feq_temporal_controls_g0999_seed01_20261204_v1/validation/functional.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
