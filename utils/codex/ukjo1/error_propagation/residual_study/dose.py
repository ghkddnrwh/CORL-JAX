"""Change only residual correction in one fitted Bellman backup with a common fixed teacher."""
import argparse
import hashlib
import json
import pickle
import time

from .branches import make_learner
from .common import ART, GAMMA, TASKS, archive, atomic, sha, split, template
from .diagnostics import Probe, rms, root
from ..flow_iql_research import feq_learned_v_target_core_v1 as core
from ..flow_iql_research.selection_v2 import empirical_expectile
import jax
import jax.numpy as jnp
import numpy as np
import optax

DOSES=(0.,.5,1.) if GAMMA==.999 else (0.,1.)
M=256
SIZE=131072
UPDATES=4096


def folder(task,seed):
    return ART/'fixed_teacher'/f'{task}_s{seed}'


def dose_name(dose):
    return f'correct{int(100*dose)}'


def scores_fn(model):
    agent=model.base.agent
    net=agent.network
    def values(params,target,obs,key,n):
        local=agent.replace(network=net.replace(params={'modules_actor_flow':params}))
        expanded,noise=core.lean.bank(local,obs,key,n)
        acts=core.lean.flow(local,expanded,noise,10)
        heads=net.select('target_critic')(expanded,actions=acts,params={'modules_target_critic':target})
        return core.feq.aggregate(heads,agent.config)
    @jax.jit
    def roots(params,target,obs,key):
        q=values(params,target,obs,key,M)
        full=empirical_expectile(q,.9)
        return jnp.stack((full,empirical_expectile(q[:M//2],.9),empirical_expectile(q[M//2:],.9)))
    return roots,jax.jit(values,static_argnums=(4,))


def make_labels(task,seed,p,probe,model):
    data=split(task,'train')
    rng=np.random.RandomState(167190+seed+list(TASKS).index(task)*197)
    ix=rng.choice(len(data['actions']),SIZE,replace=False)
    roots,score=scores_fn(model)
    key=jax.random.PRNGKey(816219+seed)
    lines=[]
    for k in range(0,SIZE,128):
        idx=ix[k:k+128]
        ob=data['next_observations'][idx]
        v=probe.v(p['modules_value'],ob)
        x=roots(p['modules_actor_flow'],p['modules_target_critic'],ob,jax.random.fold_in(key,k))
        lines.append(np.concatenate([np.asarray(v)[None,:],np.asarray(x)],axis=0))
        if k==0:
            bank=score(p['modules_actor_flow'],p['modules_target_critic'],ob,jax.random.fold_in(key,k),M)
            np.testing.assert_allclose(root(np.asarray(bank).T),np.asarray(x)[0],rtol=2e-6,atol=2e-5)
        if (k+128)%8192==0:
            atomic(folder(task,seed)/'label_progress.json',dict(transitions=k+128,total=SIZE))
    v,e,half1,half2=np.concatenate(lines,axis=1)
    assert np.isfinite([v,e,half1,half2]).all()
    return {'indices':ix,'v':v,'e':e,'half1':half1,'half2':half2}


def fit_ops(model):
    net=model.base.agent.network
    optimizer=optax.adam(model.base.agent.config['lr'])
    def apply(q,obs,act):
        return net.select('critic')(obs,actions=act,params={'modules_critic':q})
    @jax.jit
    def scan(q,qo,obs,act,targets):
        def step(c,b):
            p,opt=c
            def loss(par):
                return jnp.mean(jnp.sum((apply(par,b[0],b[1])-b[2])**2,axis=0))
            value,g=jax.value_and_grad(loss)(p)
            updates,opt=optimizer.update(g,opt,p)
            return (optax.apply_updates(p,updates),opt),value
        return jax.lax.scan(step,(q,qo),(obs,act,targets))
    return scan,jax.jit(apply)


def endpoint_validation(task,seed,p,model,probe,q,dose,dims,scores):
    stored=ART/'diagnostics'/f'B_{task}_s{seed}'/'800000'/'states.npz'
    old=dict(np.load(stored))
    ref,v=old['reference'],old['value']
    u=v+dose*(ref-v)
    key=jax.random.PRNGKey(190093+seed)
    qs=[]
    for i in range(0,len(probe.obs),32):
        pieces=[np.asarray(scores(p['modules_actor_flow'],p['modules_target_critic'],probe.obs[i:i+32],
                                 jax.random.fold_in(jax.random.fold_in(key,i),k),128))
                for k in range(16)]
        qs.append(np.concatenate(pieces,axis=0).T)
    independent=np.concatenate(qs)
    a=independent-u[:,None]
    z=-np.mean(np.where(a>=0,.9,.1)*a,axis=1)
    iv=probe.indices
    val=probe.data
    raw=val['rewards'][iv]+GAMMA*val['masks'][iv]*u
    yref=np.clip(val['rewards'][iv]+GAMMA*val['masks'][iv]*ref,dims['return_lower'],dims['return_upper'])
    y=np.clip(raw,dims['return_lower'],dims['return_upper'])
    _,apply=fit_ops(model)
    current=np.asarray(apply(q,val['observations'][iv],val['actions'][iv]))
    fixed=np.asarray(probe.q(q,probe.obs,probe.fixed_actions,'critic')).T
    initial=np.asarray(probe.q(p['modules_critic'],probe.obs,probe.fixed_actions,'critic')).T
    return dict(zeta_abs=float(abs(z).mean()),zeta_rms=rms(z),delta_rms=rms(u-ref),
                ref_check_rms=rms(ref-old['reference_check']),preclip_target_error_rms=rms(GAMMA*(u-ref)),
                clipped_target_error_rms=rms(y-yref),clip_fraction=float(np.mean(raw!=y)),
                q_to_common_reference_rms=rms(current-yref),q_to_assigned_target_rms=rms(current-y),
                action_gap=float(np.diff(np.sort(fixed,axis=1)[:,-2:],axis=1).mean()),
                argmax_changed_from_parent=float(np.mean(initial.argmax(1)!=fixed.argmax(1))))


def train(task,seed):
    base=folder(task,seed);base.mkdir(parents=True,exist_ok=True)
    raw,parent,dims=archive(task,seed,'B',800000)
    p=raw['state']['base']['agent']['network']['params']
    model=template(task,seed,raw,dims)
    probe=Probe(task,seed,model)
    probe.anchor(p['modules_actor_flow'])
    learner=make_learner(raw)
    label_path=base/'targets.npz'
    start=time.monotonic()
    if not label_path.exists():
        labels=make_labels(task,seed,p,probe,model)
        atomic(label_path,labels,'npz')
        atomic(base/'label_timing.json',dict(seconds=time.monotonic()-start))
    else:
        labels=dict(np.load(label_path))
    data=split(task,'train')
    ix=labels['indices']; active=data['masks'][ix]>0
    val,ref=labels['v'],labels['e']
    time_labels=json.loads((base/'label_timing.json').read_text())['seconds']
    info=dict(parent_sha256=sha(parent),labels_sha256=sha(label_path),task=task,seed=seed,
              discount=GAMMA,expectile=.9,teacher='frozen B800K Flow, target Q, and V',
              q_steps=UPDATES,n_train=SIZE,teacher_bank=M,label_seconds=time_labels,
              train_v_discrepancy_rms=rms((val-ref)[active]),
              independent_half_bank_diff_rms=rms((labels['half1']-labels['half2'])[active]))
    obs=np.asarray(data['observations'][ix]);act=np.asarray(data['actions'][ix])
    rewards=data['rewards'][ix];masks=data['masks'][ix]
    replay=np.random.RandomState(901911+seed).randint(SIZE,size=(UPDATES,256))
    info['minibatch_sha256']=hashlib.sha256(replay.astype('<i8').tobytes()).hexdigest()
    scan,_=fit_ops(model)
    _,score=scores_fn(model)
    for dose in DOSES:
        sub=base/dose_name(dose)
        if (sub/'trained.json').is_file():
            continue
        tic=time.monotonic()
        q,qo=learner.q,learner.qopt
        target=np.clip(rewards+GAMMA*masks*(val+dose*(ref-val)),dims['return_lower'],dims['return_upper'])
        for j in range(0,UPDATES,32):
            b=replay[j:j+32]
            (q,qo),loss=scan(q,qo,obs[b],act[b],target[b])
            if not np.all(np.isfinite(np.asarray(loss))):raise ValueError((task,seed,dose,j))
        assert int(qo[0].count)==800000+UPDATES
        elapsed=time.monotonic()-tic
        metrics=endpoint_validation(task,seed,p,model,probe,q,dose,dims,score)
        path=sub/'policy_q.pkl'
        atomic(path,jax.device_get(q),'pickle')
        atomic(sub/'trained.json',dict(**info,**metrics,correction=dose,fit_seconds=elapsed,q_sha256=sha(path)))
    atomic(base/'complete.json',info)


def evaluate_one(task,seed,dose,first_episode_seed=None):
    from .assess import rollout
    sub=folder(task,seed)/dose_name(dose)
    info=json.loads((sub/'trained.json').read_text())
    raw,path,dims=archive(task,seed,'B',800000)
    assert sha(path)==info['parent_sha256'] and sha(sub/'policy_q.pkl')==info['q_sha256']
    model=template(task,seed,raw,dims)
    p=dict(raw['state']['base']['agent']['network']['params'])
    with (sub/'policy_q.pkl').open('rb') as stream:
        p['modules_critic']=pickle.load(stream)
    if first_episode_seed is not None:
        from .common import BASE_ROOT
        spec=json.loads((BASE_ROOT/'holdout_registration.json').read_text())
        assert first_episode_seed in spec['blocks'] and dose in spec['corrections']
        result=rollout(model,p,task,seed,800000+UPDATES,spec['episodes_per_block'],first_episode_seed)
        result.update(correction=dose,q_sha256=info['q_sha256'],starting_parent_sha256=info['parent_sha256'])
        atomic(sub/'heldout_resets'/f'{first_episode_seed}.json',result)
        return
    probe=Probe(task,seed,model)
    probe.anchor(p['modules_actor_flow'])
    scores=np.asarray(probe.q(p['modules_critic'],probe.obs,probe.fixed_actions,'critic')).T
    atomic(sub/'heldout_ranking.npz',dict(indices=probe.indices,scores=scores),'npz')
    result=rollout(model,p,task,seed,800000+UPDATES,50)
    result.update(correction=dose,q_sha256=info['q_sha256'],starting_parent_sha256=info['parent_sha256'])
    atomic(sub/'rollout.json',result)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['train','evaluate']);ap.add_argument('task',choices=TASKS)
    ap.add_argument('seed',type=int);ap.add_argument('dose',type=float,nargs='?')
    ap.add_argument('--first-episode-seed',type=int)
    args=ap.parse_args()
    if args.mode=='evaluate':
        evaluate_one(args.task,args.seed,args.dose,args.first_episode_seed)
    else:
        train(args.task,args.seed)
