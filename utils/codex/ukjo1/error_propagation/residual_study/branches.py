"""Matched frozen-flow continuations and fixed-critic V interventions."""
import argparse
import hashlib
import pickle
import time
from typing import NamedTuple

from .common import ART, FIELDS, TASKS, archive, atomic, sha, split, template
from ..flow_iql_research import feq_learned_v_target_core_v1 as core
from ..flow_iql_research import selection_v2
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

START = 800000
ARMS = ("data1","data4","flow9_v","direct9")
STOPS = (5000,20000)


class Learner(NamedTuple):
    q: dict
    target: dict
    v: dict
    qopt: tuple
    vopt: tuple
    key: object


def make_learner(raw):
    base = raw['state']['base']
    net = base['agent']['network']
    p = net['params']
    optim = optax.adam(3e-4)
    src = net['opt_state']['0']
    state = {'0':{'count':src['count'],'mu':src['mu']['modules_critic'],'nu':src['nu']['modules_critic']},'1':{}}
    qo = flax.serialization.from_state_dict(optim.init(p['modules_critic']),state)
    vo = flax.serialization.from_state_dict(optim.init(p['modules_value']),base['v_opt'])
    assert int(qo[0].count)==int(vo[0].count)==raw['step']
    return jax.device_put(Learner(p['modules_critic'],p['modules_target_critic'],p['modules_value'],qo,vo,base['agent']['rng']))


def training_ops(model, arm, bounds):
    agent = model.base.agent
    net = agent.network
    optimizer = optax.adam(agent.config['lr'])
    tau = agent.config['expectile']
    def value(p,obs):
        return net.select('value')(obs,params={'modules_value':p})
    def teacher(target,obs,actions):
        heads = net.select('target_critic')(obs,actions=actions,params={'modules_target_critic':target})
        return core.feq.aggregate(heads,agent.config)
    def generated(target,flow,obs,key):
        local = agent.replace(network=net.replace(params={'modules_actor_flow':flow}))
        expanded, z = core.lean.bank(local,obs,jax.random.fold_in(key,61723),9)
        return teacher(target,expanded,core.lean.flow(local,expanded,z,10))
    def fit(v,vo,obs,labels):
        def loss(p):
            u=labels-value(p,obs)
            return jnp.mean(jnp.where(u>=0,tau,1-tau)*u**2)
        g=jax.grad(loss)(v)
        updates,vo=optimizer.update(g,vo,v)
        return optax.apply_updates(v,updates),vo
    def v_updates(st,flow,b,extra,key):
        obs=b['observations']
        labels = generated(st.target,flow,obs,key) if arm=='flow9_v' else teacher(st.target,obs,b['actions'])
        v,vo=fit(st.v,st.vopt,obs,labels)
        if arm=='data4':
            def add(carry, item):
                x,a=item
                return fit(*carry,x,teacher(st.target,x,a)),None
            (v,vo),_=jax.lax.scan(add,(v,vo),(extra['observations'],extra['actions']))
        return v,vo
    def kernel(flow, st,b_ex):
        b,extra=b_ex
        newkey,key=jax.random.split(st.key)
        if arm=='direct9':
            u=selection_v2.empirical_expectile(generated(st.target,flow,b['next_observations'],key),tau)
            v,vo=st.v,st.vopt
        else:
            u=value(st.v,b['next_observations'])
            v,vo=v_updates(st,flow,b,extra,key)
        raw=b['rewards']+agent.config['discount']*b['masks']*u
        y=jax.lax.stop_gradient(jnp.clip(raw,*bounds))
        def qloss(q):
            heads=net.select('critic')(b['observations'],actions=b['actions'],params={'modules_critic':q})
            return jnp.mean(jnp.sum((heads-y)**2,axis=0))
        loss,g=jax.value_and_grad(qloss)(st.q)
        upd,qo=optimizer.update(g,st.qopt,st.q)
        q=optax.apply_updates(st.q,upd)
        smoothing=agent.config['tau']
        target=jax.tree_util.tree_map(lambda old,t:old*smoothing+t*(1-smoothing),st.q,st.target)
        return Learner(q,target,v,qo,vo,newkey), jnp.stack((loss,jnp.mean(raw),jnp.mean(y),jnp.mean(raw!=y)))
    @jax.jit
    def scan(st,flow,batch,extra):
        return jax.lax.scan(lambda s,it:kernel(flow,s,it),st,(batch,extra))
    @jax.jit
    def fixed_scan(st,flow,batch):
        def step_v(s,b):
            nk,key=jax.random.split(s.key)
            v,vo=v_updates(s,flow,b,{},key)
            return s._replace(v=v,vopt=vo,key=nk),None
        return jax.lax.scan(step_v,st,batch)[0]
    return scan,fixed_scan


def snapshots(task,seed,arm):
    return ART/'branches'/f'{arm}_{task}_s{seed}'


def run(task,seed,arm,fixed=False):
    source_arm = 'B' if fixed and arm=='flow9_v' else 'A'
    out = ART/'fixed_q'/f'{source_arm}_{task}_s{seed}' if fixed else snapshots(task,seed,arm)
    end = 1024 if fixed else STOPS[-1]
    if (out/'complete.json').exists(): return
    raw,path,dims=archive(task,seed,source_arm,START)
    params=raw['state']['base']['agent']['network']['params']
    model=template(task,seed,raw,dims)
    st=make_learner(raw)
    flow=jax.device_put(params['modules_actor_flow'])
    bounds=(dims['return_lower'],dims['return_upper'])
    scan,v_scan=training_ops(model,arm,bounds)
    data=split(task,'train')
    rng=np.random.RandomState()
    rng.set_state(raw['replay_rng'])
    if fixed:
        rng=np.random.RandomState(817321 + seed)
    extra_rng=np.random.RandomState(982713+seed)
    out.mkdir(parents=True,exist_ok=True)
    start=0
    clock=0.0
    replay_digest=hashlib.sha256()
    replay_checkpoints=[]
    latest=out/'resume.pkl'
    # Soft restarts resume only checkpoints with an atomically written RNG and model state.
    if latest.exists():
        with latest.open('rb') as f: recovered=pickle.load(f)
        st=jax.device_put(recovered['learner'])
        start,clock=recovered['steps'],recovered['clock']
        rng.set_state(recovered['replay_rng']); extra_rng.set_state(recovered['extra_rng'])
        replay_checkpoints=recovered['replay_chunks']
    first=time.monotonic()
    meta=dict(arm=arm,source=source_arm,seed=seed,task=task,parent_step=START,parent=str(path),
              parent_sha256=sha(path),bounds=list(bounds),fixed_Q=fixed)
    atomic(out/'identity.json',meta)
    marks=(end,) if fixed else STOPS
    if start == end:
        with (out/f'snapshot_{end}.pkl').open('rb') as stream:
            snap = pickle.load(stream)
    while start<end:
        n=min(32 if fixed else 50,end-start, min(m-start for m in marks if m>start))
        ids=rng.randint(len(data['actions']),size=(n,256))
        replay_digest.update(ids.astype('<i8',copy=False).tobytes())
        b={k:jax.device_put(data[k][ids]) for k in (('observations','actions') if fixed else FIELDS)}
        if fixed:
            st=v_scan(st,flow,b)
            diagnostic=None
        else:
            if arm=='data4':
                extra_ids=extra_rng.randint(len(data['actions']),size=(n,3,256))
                extra={k:jax.device_put(data[k][extra_ids]) for k in ('observations','actions')}
            else:
                extra={}
            st,logs=scan(st,flow,b,extra)
            diagnostic=np.asarray(logs).mean(0).tolist()
            if not np.isfinite(diagnostic).all(): raise FloatingPointError((arm,start,diagnostic))
        st.vopt[0].count.block_until_ready()
        start+=n
        if start in marks or (not fixed and start%5000==0):
            clock_now=clock+time.monotonic()-first
            replay_checkpoints.append(replay_digest.hexdigest()); replay_digest=hashlib.sha256()
            full=jax.device_get(st)
            assert int(full.qopt[0].count)==START+(0 if fixed else start)
            assert int(full.vopt[0].count)==START+(start if fixed else {'data1':1,'data4':4,'flow9_v':1,'direct9':0}[arm]*start)
            if fixed:
                for current,old in ((full.q,params['modules_critic']),(full.target,params['modules_target_critic'])):
                    assert all(np.array_equal(a,b) for a,b in zip(jax.tree_util.tree_leaves(current),jax.tree_util.tree_leaves(old)))
            snap=dict(q=full.q,target=full.target,v=full.v,meta={**meta,'q_steps':0 if fixed else start,
                      'v_steps':int(full.vopt[0].count)-START,'elapsed':clock_now,'last_window':diagnostic,
                      'replay_chunks':list(replay_checkpoints)})
            atomic(out/f'snapshot_{start}.pkl',snap,'pickle')
            atomic(latest,dict(learner=full,steps=start,clock=clock_now,replay_rng=rng.get_state(),
                              extra_rng=extra_rng.get_state(),replay_chunks=list(replay_checkpoints)),'pickle')
        if start%1000==0 or start==end:
            atomic(out/'progress.json',dict(steps=start,seconds=clock+time.monotonic()-first,last_window=diagnostic))
    atomic(out/'complete.json',{**snap['meta'],'endpoint':end})
    print('finished',task,seed,arm,'fixed' if fixed else 'continued',end,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('task',choices=TASKS);ap.add_argument('seed',type=int)
    ap.add_argument('arm',choices=ARMS);ap.add_argument('--fixed',action='store_true')
    args=ap.parse_args()
    if args.fixed and args.arm not in ('data1','flow9_v'):ap.error('fixed stage uses one matched-source V update')
    run(args.task,args.seed,args.arm,args.fixed)
