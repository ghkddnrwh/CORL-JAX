"""Independent scalar math and matched-graph functional checks (CPU)."""
from pathlib import Path
from math import comb
import hashlib
import json
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_direct_score_core_v1 as c
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_learned_v_target_core_v1 as b
import jax
import jax.numpy as jnp
import numpy as np
import flax.serialization as serial

from utils.codex.ukjo1.error_propagation.flow_iql_research.log_paths import DIAGNOSIS_ROOT

ROOT = DIAGNOSIS_ROOT / 'feq_direct_score_g0999_seed01_20261204_v1/validation'
ROOT.mkdir(parents=True, exist_ok=True)

def same(a,b):
    # Restoring into a freshly created TrainState reconstructs static optimizer
    # function objects. Compare the ordered numerical checkpoint leaves.
    xa=jax.tree_util.tree_leaves(a); xb=jax.tree_util.tree_leaves(b)
    assert len(xa)==len(xb)
    for x,y in zip(xa,xb): np.testing.assert_array_equal(x,y)

def maxdiff(a,b):
    return max(float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
        for x,y in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)))

# Exact binomial enumeration: sample roots are biased, sample scores are not.
p,tau,n=.1,.9,9
population=tau*p/(tau*p+(1-tau)*(1-p))
roots=[]; gradients=[]; probabilities=[]
for k in range(n+1):
    bank=jnp.asarray([1.]*k+[0.]*(n-k))[:,None]
    probability=comb(n,k)*p**k*(1-p)**(n-k)
    root=float(c.selection_v2.empirical_expectile(bank,tau)[0])
    grad=float(jax.grad(lambda q:c.score_loss(q.reshape(1,1),bank,tau))(jnp.asarray(population)))
    roots.append(root);gradients.append(grad);probabilities.append(probability)
sample_mean=float(np.dot(roots,probabilities))
expected_gradient=float(np.dot(gradients,probabilities))
assert sample_mean < population-.05 and abs(expected_gradient)<2e-7
# At tau=.5 this is ordinary squared error, and gradients cannot reach targets.
q=jnp.asarray([[.2,.8],[-.1,.4]])
z=jnp.asarray([[0.,1.],[1.,2.],[2.,3.]])
np.testing.assert_allclose(c.score_loss(q,z,.5),np.mean(np.sum((np.asarray(z)[:,None,:]-np.asarray(q)[None,:,:])**2,axis=1)),rtol=1e-6)
np.testing.assert_array_equal(jax.grad(lambda bank:c.score_loss(q,bank,.9))(z),np.zeros_like(z))
# Loss derivative agrees with the independently written expectile score.
diff=np.asarray(z)[:,None,:]-np.asarray(q)[None,:,:]
manual=-4*np.mean(np.where(diff>=0,.9,.1)*diff,axis=0)/q.shape[-1]
np.testing.assert_allclose(jax.grad(c.score_loss)(q,z,.9),manual,rtol=1e-6)

cfg=c.config_for('cube-double-play-singletask-v0','feq9')
cfg.update(actor_hidden_dims=(32,)*4,value_hidden_dims=(32,)*4,batch_size=8)
rng=np.random.RandomState(12)
batches={k:jnp.asarray(v) for k,v in dict(observations=rng.randn(100,8,5).astype('float32'),
    actions=np.tanh(rng.randn(100,8,2)).astype('float32'),next_observations=rng.randn(100,8,5).astype('float32'),
    rewards=-rng.rand(100,8).astype('float32'),masks=np.ones((100,8),np.float32)).items()}
scan=c.make_scan(c.build_update('feq9',(-1000.,0.)))
def init(recipe):return c.create(0,jnp.zeros((1,5)),jnp.zeros((1,2)),dict(cfg),recipe)
states={}
for recipe in c.RECIPES:
    s,logs=scan(init(recipe),batches);jax.block_until_ready(s.base.q_updates)
    assert int(s.base.q_updates)==100 and int(s.base.v_updates)==(100 if c.learned_value(recipe) else 0)
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(s))
    states[recipe]=s
    print('trained',recipe,flush=True)
for s in states.values():
    same(s.base.agent.network.params['modules_actor_flow'],states['feq9'].base.agent.network.params['modules_actor_flow'])
    same(s.base.agent.rng,states['feq9'].base.agent.rng)
for recipe in c.RECIPES:
    s=states[recipe]; restored=serial.from_state_dict(init(recipe),serial.to_state_dict(s))
    one,_=scan(s,{k:v[:2] for k,v in batches.items()})
    two,_=scan(restored,{k:v[:2] for k,v in batches.items()});same(one,two)
# FEQ-clipped root and score loss have identical finite-bank scalar minimizers.
batch={k:v[0] for k,v in batches.items()}
score_target=c.targets(init('score9'),batch,jax.random.PRNGKey(40),(-.2,0.))
clip_target=c.targets(init('feq_clip9'),batch,jax.random.PRNGKey(40),(-.2,0.))
same(score_target,clip_target)
y,bank=score_target[:2]
np.testing.assert_allclose(jax.grad(c.score_loss)(jnp.stack([y,y]),bank,.9),0,atol=3e-8)
terminal={**batch,'masks':jnp.zeros(8)}
for recipe in c.RECIPES:
    y,*_=c.targets(init(recipe),terminal,jax.random.PRNGKey(40),(-1000.,0.))
    np.testing.assert_allclose(y,terminal['rewards'],atol=1e-6)
# First-step checks against the existing FEQ and B implementations.
errors={}
for recipe,mod,old_recipe in [('feq9',c.reference,'g999_w512_n9'),('B',b,'g999_w512_v_flow9')]:
    oldcfg=mod.config_for('cube-double-play-singletask-v0',old_recipe)
    oldcfg.update(actor_hidden_dims=(32,)*4,value_hidden_dims=(32,)*4,batch_size=8)
    old=mod.create(0,jnp.zeros((1,5)),jnp.zeros((1,2)),oldcfg,old_recipe)
    old,_=mod.make_scan(mod.build_update(old_recipe,(-1000.,0.)))(old,{k:v[:1] for k,v in batches.items()})
    new,_=scan(init(recipe),{k:v[:1] for k,v in batches.items()})
    error=maxdiff(old.base.agent.network.params,new.base.agent.network.params)
    assert error<1e-5,error;errors[recipe]=error
report=dict(status='pass',core_sha256=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest(),
    scalar_population_expectile=population,expected_N9_sample_expectile=sample_mean,
    expected_direct_score_gradient_at_population=expected_gradient,score_gradient_analytic_check=True,
    target_stop_gradient=True,half_expectile_loss_scale_matches_MSE=True,terminal_mask_check=True,
    identical_clipped_bank_minimizer=True,updates_per_method=100,methods=list(c.RECIPES),
    flow_bitwise_equal=True,rng_bitwise_equal=True,resume_exact_all_methods=True,
    first_update_max_difference=errors,scope='CPU width32 batch8 functional and scalar checks; not OGBench performance')
(ROOT/'functional.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
