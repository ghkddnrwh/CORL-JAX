"""Evaluate the actual 256-candidate correction against independent validation references."""
import argparse
import numpy as np
import jax

from .common import ART, GAMMA, TASKS, archive, atomic, template
from .diagnostics import Probe, rms, root
from .dose import DOSES, M, dose_name, folder, scores_fn


def empirical_score(bank, cut):
    """E[psi(q-u)] for every candidate root, one sorted evaluation bank per state."""
    n=len(bank[0])
    result=np.empty_like(cut)
    for s,x in enumerate(bank):
        ordered=np.sort(x.astype(np.float64))
        prefix=np.r_[0.,np.cumsum(ordered)]
        v=cut[:,s]
        k=np.searchsorted(ordered,v)
        result[:,s]=(.1*(prefix[k]-k*v)+.9*(prefix[-1]-prefix[k]-(n-k)*v))/n
    return result


def run(task,seed):
    directory=folder(task,seed)/'calibration'
    raw,_,dims=archive(task,seed,'B',800000)
    model=template(task,seed,raw,dims)
    probe=Probe(task,seed,model)
    params=raw['state']['base']['agent']['network']['params']
    teacher=(params['modules_actor_flow'],params['modules_target_critic'])
    get_root,get_score=scores_fn(model)
    master=jax.random.PRNGKey(663719030+seed+29*list(TASKS).index(task))
    reps=32
    observed=np.empty((reps,len(probe.obs)),np.float64)
    independent=[]
    for start in range(0,len(probe.obs),32):
        obs=probe.obs[start:start+32]
        key=jax.random.fold_in(master,start)
        for rep in range(reps):
            bank_key=jax.random.fold_in(key,rep)
            roots=np.asarray(get_root(*teacher,obs,bank_key))
            observed[rep,start:start+32]=roots[0]
            if rep==0 and start==0:
                unprocessed=get_score(*teacher,obs,bank_key,M)
                np.testing.assert_allclose(roots[0],root(np.asarray(unprocessed).T),atol=2e-5,rtol=2e-6)
        pieces=[np.asarray(get_score(*teacher,obs,jax.random.fold_in(key,300+k),128)) for k in range(16)]
        independent.append(np.concatenate(pieces,axis=0).T)
    qs=np.concatenate(independent)
    with np.load(ART/'diagnostics'/f'B_{task}_s{seed}'/'800000'/'states.npz') as old:
        ref=old['reference']; v=old['value']; refcheck=old['reference_check']
    reward=probe.data['rewards'][probe.indices]
    y_ref=np.clip(reward+GAMMA*ref,*probe.bounds)
    measured={}
    arrays=dict(reference_4096=ref,reference_check=refcheck,actual_256_roots=observed,v=v,
                indices=probe.indices,residual_score_bank=qs)
    for dose in DOSES:
        u=v[None,:]+dose*(observed-v)
        z=-empirical_score(qs,u)
        first=qs-u[0,:,None]
        np.testing.assert_allclose(z[0],-np.mean(np.where(first>=0,.9,.1)*first,axis=1),atol=1e-9)
        raw_y=reward+GAMMA*u
        y=np.clip(raw_y,*probe.bounds)
        label=dose_name(dose)
        arrays[label+'_zeta']=z
        measured[label]=dict(zeta_abs=float(np.mean(np.abs(z))),zeta_rms=rms(z),delta_rms=rms(u-ref),
               mean_continuation_discrepancy_rms=rms(np.mean(u,axis=0)-ref),
               preclip_target_error_rms=rms(raw_y-(reward+GAMMA*ref)),clipped_target_error_rms=rms(y-y_ref),
               clip_fraction=float(np.mean(raw_y!=y)))
    assert observed.shape==(32,256) and qs.shape==(256,2048)
    atomic(directory/'states.npz',arrays,'npz')
    atomic(directory/'measured.json',dict(task=task,seed=seed,training_bank_size=M,validation_repetitions=reps,
           reference_size=4096,independent_score_size=2048,source='B800K, disjoint training/reference/score/correction samples',
           results=measured))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=TASKS);ap.add_argument('seed',type=int)
    args=ap.parse_args();run(args.task,args.seed)
