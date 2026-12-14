"""Exact expectile and branching-MDP interventions, with an independent sampled tabular check."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numba import njit
import numpy as np
from scipy.optimize import brentq

from .common import ROOT, atomic

OUT = ROOT/'analysis'/'synthetic'
D = json.loads((ROOT/'synthetic_design.json').read_text())
P, TAU, REWARD, PREMIUM = .1, .9, .2, .05


def table(path, rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def uniform_score(v,tau):
    if v<0:
        return tau*(.5-v)
    if v>1:
        return (1-tau)*(.5-v)
    return (tau*(1-v)**2-(1-tau)*v**2)/2


def scalar():
    rows=[]
    for tau in D['taus']:
        k=np.sqrt(tau*(1-tau))
        e=np.sqrt(tau)/(np.sqrt(tau)+np.sqrt(1-tau))
        for amplitude in D['scalar_amplitudes']:
            for sign in D['signs']:
                c=sign*amplitude
                for kind in ('critic','residual'):
                    def score(v):
                        return uniform_score(v-c,tau) if kind=='critic' else uniform_score(v,tau)+c
                    root=brentq(score,-1,2,xtol=1e-14)
                    gain=(root-e)/c
                    predicted=1. if kind=='critic' else 1/k
                    if kind=='critic' or amplitude<=1e-6:
                        assert abs(gain-predicted)<.001,(tau,c,gain,predicted)
                    rows.append(dict(tau=tau,perturbation=c,kind=kind,expectile=e,kappa=k,value=root,
                                     displacement=root-e,predicted=c*predicted,gain=gain,theory_gain=predicted))
    table(OUT/'scalar.csv',rows)
    fig,ax=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
    for kind,color in [('critic','#296e89'),('residual','#ae562c')]:
        y=[r for r in rows if r['kind']==kind and r['perturbation']==1e-6]
        ax[0].plot([r['tau'] for r in y],[r['theory_gain'] for r in y],'-',color=color)
        ax[0].scatter([r['tau'] for r in y],[r['gain'] for r in y],color=color,label=kind)
    for tau in D['taus']:
        y=[r for r in rows if r['kind']=='residual' and r['tau']==tau]
        ax[1].scatter([r['predicted'] for r in y],[r['displacement'] for r in y],s=15,label=f'{tau:g}')
    ax[0].set(xlabel='Expectile level',ylabel='Value shift / perturbation')
    ax[1].set(xlabel='Local predicted shift',ylabel='Measured shift')
    ax[1].axline((0,0),slope=1,color='grey',ls='--',lw=.8)
    ax[0].legend();ax[1].legend(title='Expectile',fontsize=7,ncol=2)
    fig.savefig(OUT/'scalar_gain.png',dpi=190);plt.close(fig)
    return rows


def binary_v(lo,hi,z):
    """Solve E[psi(q-v)] + z = 0 exactly, including both tails."""
    mean=(1-P)*lo+P*hi
    k=(1-P)*(1-TAU)+P*TAU
    x=((1-P)*(1-TAU)*lo+P*TAU*hi+z)/k
    x=mean+z/TAU if x<lo else mean+z/(1-TAU) if x>hi else x
    u=np.array([lo-x,hi-x])
    assert abs(np.dot([1-P,P],np.where(u>=0,TAU,1-TAU)*u)+z)<1e-12
    return x


def solve(depth,gamma,kind,loc,c):
    # Branch 0 has bonus PREMIUM; branch 1 has none.
    q=np.zeros((2,depth,2))
    v=np.zeros((2,depth))
    for b in (0,1):
        for s in reversed(range(depth)):
            continuation=gamma*v[b,s+1] if s+1<depth else PREMIUM*(b==0)
            q[b,s]=[continuation,REWARD+continuation]
            hit=(loc=='common_all' or (b==0 and loc=='good_all') or (b==1 and
                 (loc=='bad_all' or loc=='bad_last' and s==depth-1 or loc=='bad_first' and s==0)))
            offset=c if hit else 0.
            critic=offset if kind=='critic' else 0.
            v[b,s]=binary_v(q[b,s,0]+critic,q[b,s,1]+critic,offset if kind=='residual' else 0.)
    return q,v,gamma*v[:,0]


def actual_return(depth,gamma,action):
    # One zero-reward start transition, then high immediate reward at each stage.
    return REWARD*sum(gamma**i for i in range(1,depth+1)) + gamma**depth*PREMIUM*(action==0)


def mdp():
    rows=[]
    thresholds=[]
    for depth in D['depths']:
        for g in D['discounts']:
            q0,v0,r0=solve(depth,g,'critic','bad_all',0)
            discounted_visits=sum(g**j for j in range(1,depth+1))
            kappa=P*TAU+(1-P)*(1-TAU)
            for kind,local in (('critic',1.),('residual',1/kappa)):
                _,_,perturbed=solve(depth,g,kind,'bad_all',.00025)
                gain=discounted_visits*local
                np.testing.assert_allclose((perturbed[1]-r0[1])/.00025,gain,rtol=1e-10)
                threshold=(r0[0]-r0[1])/gain
                # The two-action expectile stays between the actions up to this threshold.
                for side in (.999,1.001):
                    _,_,test=solve(depth,g,kind,'bad_all',threshold*side)
                    assert (test[0]>test[1])==(side<1)
                thresholds.append(dict(depth=depth,gamma=g,kind=kind,local_gain=local,
                                       start_q_gain=gain,flip_above=threshold))
            for loc in D['locations']:
                for kind in ('critic','residual'):
                    for c in sorted({sg*x for x in D['intensity'] for sg in D['signs']}):
                        q,v,r=solve(depth,g,kind,loc,c)
                        action=int(r[1]>r[0]+1e-12)
                        if c==0 or loc=='common_all' or (c<0 and loc.startswith('bad_')):
                            assert action==0
                        ret=actual_return(depth,g,action)
                        diff=np.concatenate([(q-q0).ravel(),r-r0])
                        rows.append(dict(depth=depth,gamma=g,location=loc,kind=kind,perturbation=c,
                                         root_q_good=r[0],root_q_bad=r[1],root_gap=r[0]-r[1],reference_gap=r0[0]-r0[1],
                                         root_target_error_bad=r[1]-r0[1],q_rmse=np.sqrt(np.mean(diff**2)),
                                         v_rmse=np.sqrt(np.mean((v-v0)**2)),chosen_branch=action,rank_flip=action,
                                         true_return=ret,regret=actual_return(depth,g,0)-ret))
    table(OUT/'branch_mdp.csv',rows)
    table(OUT/'branch_flip_thresholds.csv',thresholds)
    fig,ax=plt.subplots(1,3,figsize=(10,3.2),layout='constrained')
    for kind,col in [('critic','#296e89'),('residual','#ae562c')]:
        y=[r for r in rows if (r['depth'],r['gamma'],r['location'],r['kind'])==(8,.999,'bad_all',kind) and 0<=r['perturbation']<=.01]
        x=[r['perturbation'] for r in y]
        ax[0].plot(x,[r['root_gap'] for r in y],'.-',label=kind,color=col)
        threshold=next(t['flip_above'] for t in thresholds if (t['kind'],t['depth'],t['gamma'])==(kind,8,.999))
        ax[1].plot([0,threshold,threshold,x[-1]], [actual_return(8,.999,b) for b in (0,0,1,1)],color=col)
        ax[1].scatter(x,[r['true_return'] for r in y],s=9,color=col)
    for dep in D['depths']:
        y=[r for r in rows if (r['depth'],r['gamma'],r['location'],r['kind'])==(dep,.999,'bad_all','residual') and 0<=r['perturbation']<=.006]
        ax[2].plot([r['perturbation'] for r in y],[r['root_target_error_bad'] for r in y],label=str(dep))
    ax[0].axhline(0,ls='--',color='gray',lw=.8);ax[0].legend()
    for a,lab in zip(ax,['Start Q(good) − Q(bad)','True discounted return','Error in inferior branch Q']):
        a.set(xlabel='Local perturbation',ylabel=lab)
    ax[2].legend(title='Depth',fontsize=7,ncol=2)
    fig.savefig(OUT/'branch_return.png',dpi=190);plt.close(fig)
    return rows


@njit(cache=True)
def sampled(b,s,action,gamma,doses,depth):
    # Independent sampled TD/expectile learner. Same transition sequence for each dose/type.
    n=len(doses)
    q=np.zeros((n,2,depth,2)); v=np.zeros((n,2,depth))
    visits=np.zeros((2,depth,2)); counts=np.zeros((2,depth))
    late=np.zeros((n,4)); observations=0
    for t in range(len(b)):
        i,j,a=b[t],s[t],action[t]
        visits[i,j,a]+=1;counts[i,j]+=1
        aq=.2/(1+visits[i,j,a]/400)**.7
        av=.2/(1+counts[i,j]/400)**.7
        for h in range(n):
            q0=q[h,i,j,a]
            bootstrap=gamma*v[h,i,j+1] if j+1<depth else PREMIUM*(i==0)
            q[h,i,j,a]+=aq*(REWARD*a+bootstrap-q0)
            dz=doses[h,1] if i==1 else 0.
            delta=q0+(dz if doses[h,0]==0 else 0.)-v[h,i,j]
            v[h,i,j]+=av*((TAU if delta>=0 else 1-TAU)*delta+(dz if doses[h,0]==1 else 0.))
        if t+1>len(b)*.9 and (t+1)%1000==0:
            observations+=1
            for h in range(n):
                gap=gamma*(v[h,0,0]-v[h,1,0])
                late[h,0]+=gap;late[h,1]+=gap>=0
                chosen=0 if gap>=0 else 1
                discount=gamma
                for stage in range(depth):
                    hi=q[h,chosen,stage,1]>q[h,chosen,stage,0]
                    reward=REWARD*hi+PREMIUM*(stage==depth-1 and chosen==0)
                    late[h,2]+=discount*reward
                    late[h,3]+=(not hi)/depth
                    discount*=gamma
    return late/observations


def sampled_check():
    spec=D['matched_sampled_check']; depth=spec['depth']; steps=spec['updates']
    doses=np.array([(h,c) for h in [0,1] for c in spec['magnitudes']],float)
    rows=[]
    for seed in spec['seeds']:
        rng=np.random.default_rng(71921+seed)
        branch=rng.integers(2,size=steps,dtype='int8')
        state=rng.integers(depth,size=steps,dtype='int8')
        actions=(rng.random(steps)<P).astype('int8')
        for gamma in spec['gammas']:
            out=sampled(branch,state,actions,gamma,doses,depth)
            for (h,c),(gap,success,ret,suboptimal) in zip(doses,out):
                rows.append(dict(seed=seed,gamma=gamma,depth=depth,kind='residual' if h else 'critic',perturbation=c,
                                 updates=steps,late_mean_gap=gap,late_preferred_branch_rate=success,
                                 late_true_return=ret,late_interior_suboptimal_fraction=suboptimal))
    table(OUT/'sampled_tabular.csv',rows)
    plot_sampled(rows)
    return rows


def plot_sampled(rows):
    fig,axes=plt.subplots(1,2,figsize=(7.7,3.3),sharey=True,layout='constrained')
    for ax,gamma in zip(axes,(.995,.999)):
        for kind,color in [('critic','#296e89'),('residual','#ae562c')]:
            xs,means,sds=[],[],[]
            for c in D['matched_sampled_check']['magnitudes']:
                v=[100*float(r['late_preferred_branch_rate']) for r in rows if float(r['gamma'])==gamma and
                   r['kind']==kind and float(r['perturbation'])==c]
                xs.append(c);means.append(np.mean(v));sds.append(np.std(v,ddof=1))
            ax.errorbar(xs,means,yerr=sds,fmt='o-',capsize=3,color=color,label=kind)
        ax.set_title(f'γ = {gamma}')
        ax.set_xlabel('Local perturbation on inferior branch')
        ax.set_xticks(xs);ax.axhline(100,color='gray',lw=.5)
    axes[0].set_ylabel('Better branch chosen (%)')
    axes[1].legend(fontsize=8)
    fig.savefig(OUT/'sampled_policy.png',dpi=190);plt.close(fig)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    s=scalar();m=mdp();mc=sampled_check()
    atomic(OUT/'verification.json',dict(scalar_conditions=len(s),mdp_conditions=len(m),
           sampled_runs=len(mc),sampled_updates_per_run=D['matched_sampled_check']['updates'],
           uniform_max_critical_gain_error=max(abs(r['gain']-1) for r in s if r['kind']=='critic'),
           controls='zero and common shifts preserve the greedy branch for every tested horizon and discount'))
