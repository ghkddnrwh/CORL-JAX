"""Real-dataset, full-width update/restore/deployment smoke check on CPU."""
from pathlib import Path
import hashlib
import json
from utils.codex.ukjo1.error_propagation.flow_iql_research import feq_direct_score_core_v1 as c
import flax.serialization as serial
import jax
import jax.numpy as jnp
import numpy as np
import ogbench

from utils.codex.ukjo1.error_propagation.flow_iql_research.log_paths import DIAGNOSIS_ROOT

env_name='cube-double-play-singletask-v0'
env,raw,_=ogbench.make_env_and_datasets(env_name)
env.close()
data={k:np.asarray(raw[k],np.float32) for k in ('observations','actions','next_observations','rewards','masks')}
data['actions']=np.clip(data['actions'],-1+1e-5,1-1e-5)
del raw
cfg=c.config_for(env_name,'feq9')
bounds=c.return_bounds(env_name,cfg['discount'],float(data['rewards'].min()),float(data['rewards'].max()),'ogbench')
indices=np.random.RandomState(0).randint(len(data['actions']),size=(4,256))
batches={k:jnp.asarray(v[indices]) for k,v in data.items()}
obs=jnp.asarray(data['observations'][:1]);act=jnp.asarray(data['actions'][:1])
metadata=c.actor_metadata(cfg,obs.shape[-1],act.shape[-1])
scan=c.make_scan(c.build_update('feq9',bounds))
probe=c.make_probe('feq9',bounds)
report={}
flow_hashes=[]
for recipe in c.RECIPES:
    initial=c.create(0,obs,act,dict(cfg),recipe)
    first,_=scan(initial,{k:v[:2] for k,v in batches.items()})
    restored=serial.from_state_dict(initial,serial.to_state_dict(first))
    final,logs=scan(restored,{k:v[2:] for k,v in batches.items()})
    jax.block_until_ready(final.base.q_updates)
    assert int(final.base.q_updates)==4 and int(final.actor_updates)==4
    assert int(final.base.v_updates)==(4 if recipe=='B' else 0)
    stats=c.probe_summary(jax.device_get(probe(final,{k:v[-1] for k,v in batches.items()})),bounds)
    assert stats['finite'] and all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(logs))
    payload=c.export_actor(final,metadata)
    actor=c.make_actor_policy(metadata)
    action=actor(payload['actor_params'],obs[0],jax.random.PRNGKey(19))
    lean=c.make_teacher_policy(final)
    lean_action=lean(c.lean.policy_parameters(final.base),obs[0],jax.random.PRNGKey(19))
    assert action.shape==lean_action.shape==(act.shape[-1],)
    assert np.isfinite(np.asarray(action)).all() and np.isfinite(np.asarray(lean_action)).all()
    digest=hashlib.sha256()
    for x in jax.tree_util.tree_leaves(final.base.agent.network.params['modules_actor_flow']):digest.update(np.asarray(x).tobytes())
    flow_hashes.append(digest.hexdigest())
    report[recipe]=dict(q_steps=4,value_steps=int(final.base.v_updates),actor_steps=4,
        flow_sha256=digest.hexdigest(),probe_finite=True,restored_checkpoint=True,
        actor_output_finite=True,lean_output_finite=True,q_rms=stats['q_rms'])
    print('real dataset validated',recipe,flush=True)
assert len(set(flow_hashes))==1
root=DIAGNOSIS_ROOT / 'feq_direct_score_g0999_seed01_20261204_v1/validation'
root.mkdir(parents=True,exist_ok=True)
result=dict(status='pass',environment=env_name,width=512,layers=4,batch=256,steps=4,
    flow_bitwise_equal=True,results=report,core_sha256=hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest(),
    scope='CPU implementation validation, not policy success evidence')
(root/'full_width_artifacts.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
