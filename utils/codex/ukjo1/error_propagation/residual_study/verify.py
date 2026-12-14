"""Check one-step Q/V equations against the archived implementations."""
import flax.serialization
import jax
import numpy as np

from .branches import make_learner, training_ops
from .common import ART, archive, atomic, split, template
from ..flow_iql_research import feq_learned_v_target_core_v1 as core


def main():
    task,seed='cube2',0
    raw,_,dims=archive(task,seed,'A',800000)
    m=template(task,seed,raw,dims)
    original=flax.serialization.from_state_dict(m,raw['state'])
    learner=make_learner(raw)
    params=original.base.agent.network.params
    data=split(task,'train')
    rng=np.random.RandomState()
    rng.set_state(raw['replay_rng'])
    idx=rng.randint(len(data['actions']),size=256)
    batch={k:jax.device_put(v[idx]) for k,v in data.items()}
    bounds=(dims['return_lower'],dims['return_upper'])
    output={}
    for arm,reference in [('data1',core.build_update(core.RECIPES[0],bounds)),
                          ('flow9_v',core.build_update(core.RECIPES[1],bounds)),
                          ('direct9',core.feq.build_update('n9',bounds))]:
        scan,_=training_ops(m,arm,bounds)
        new,_=scan(learner,params['modules_actor_flow'],{k:v[None] for k,v in batch.items()},{})
        ref,_=jax.jit(reference)(original,batch)
        report={}
        tests=[('critic',new.q),('target_critic',new.target)]
        if arm!='direct9':
            tests.append(('value',new.v))
        for k,p in tests:
            old=ref.base.agent.network.params['modules_'+k]
            leaves=jax.tree_util.tree_leaves(p);refleaves=jax.tree_util.tree_leaves(old)
            assert len(leaves)==len(refleaves)
            diffs=[]
            for x,y in zip(leaves,refleaves):
                x,y=np.asarray(x),np.asarray(y)
                np.testing.assert_allclose(x,y,rtol=2e-5,atol=2e-6)
                diffs.append(float(np.max(np.abs(x-y))))
            report[k]=max(diffs)
        output[arm]=report
    atomic(ART/'one_step_verification.json',dict(max_abs_parameter_deviation=output,atol=2e-6,rtol=2e-5,
           task=task,seed=seed,parent_step=800000))


if __name__=='__main__':
    main()
