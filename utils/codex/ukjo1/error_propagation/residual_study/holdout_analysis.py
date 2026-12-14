"""Independent-reset validation of the fixed-teacher policies from the initial evaluation."""
import matplotlib.pyplot as plt
import numpy as np

from .analyze import NAMES, csvfile, load, save
from .common import BASE_ROOT, TASKS


def summarize_holdout(first_intervals):
    design=load(BASE_ROOT/'holdout_registration.json')
    block_size=design['episodes_per_block']
    first,last=design['holdout_resets']
    resets=list(range(first,last+1))
    assert resets==[x for start in design['blocks'] for x in range(start,start+block_size)]
    assert set(resets).isdisjoint(range(design['original_resets'][0],design['original_resets'][1]+1))
    assert design['tasks']==list(TASKS) and design['training_seeds']==[0,1] and design['corrections']==[0,1]
    draws=np.random.default_rng(260120942).integers(0,len(resets),(20000,len(resets)),dtype=np.int32)
    rows,episodes=[],[]
    for gamma in design['discounts']:
        art=BASE_ROOT/'artifacts'
        if gamma==.995:
            art=art/'g995'
        first_scores=np.empty((len(TASKS),2,2,50))
        outcomes=np.empty((len(TASKS),2,2,len(resets)))
        for t,task in enumerate(TASKS):
            for seed in design['training_seeds']:
                for c in design['corrections']:
                    case=art/'fixed_teacher'/f'{task}_s{seed}'/f'correct{100*c}'
                    old=load(case/'rollout.json')
                    assert old['training_seed']==seed and old['task']==task and old['correction']==c
                    assert old['n_episodes']==50 and old['first_episode_seed']==design['original_resets'][0]
                    first_scores[t,seed,c]=old['episode_successes']
                    for start in design['blocks']:
                        block=load(case/'heldout_resets'/f'{start}.json')
                        for key in ('q_sha256','starting_parent_sha256','step','training_seed','task','correction','eval_device'):
                            assert block[key]==old[key],(case,key)
                        assert block['n_episodes']==block_size and block['first_episode_seed']==start
                        assert block['reset']['seed']==start and block['eval_device']=='cpu'
                        assert block['protocol']=='paired_disjoint_reset_holdout_frozen_flow'
                        success,rew,length=[np.asarray(block[key]) for key in ('episode_successes','episode_rewards','episode_lengths')]
                        assert len(success)==len(rew)==len(length)==block_size
                        assert np.all(np.isin(success,[0,1])) and np.isfinite(rew).all() and (length>0).all()
                        np.testing.assert_allclose(success.mean(),block['success_rate'])
                        outcomes[t,seed,c,start-first:start-first+block_size]=success
                        for j in range(block_size):
                            episodes.append(dict(gamma=gamma,task=task,training_seed=seed,correction=c,
                                                 reset_seed=start+j,success=success[j],reward=rew[j],length=length[j]))
        for t,task in enumerate([*TASKS,'four_task_mean']):
            valid=slice(None) if task=='four_task_mean' else slice(t,t+1)
            sub=outcomes[valid]
            difference=sub[:,:,1]-sub[:,:,0]
            per_reset=100*difference.mean(axis=(0,1))
            low,high=np.quantile(per_reset[draws].mean(axis=1),[.025,.975])
            old=first_scores[valid]
            original=next(row for row in first_intervals
                          if row['task']==task and row['contrast']==f'teacher100_g{round(1000*gamma)}')
            np.testing.assert_allclose(original['difference_pp'],100*(old[:,:,1]-old[:,:,0]).mean(),atol=1e-10)
            rows.append(dict(gamma=gamma,task=task,training_seeds=2,initial_resets_per_policy=50,
                             initial_before_pct=100*old[:,:,0].mean(),initial_after_pct=100*old[:,:,1].mean(),
                             initial_change_pp=original['difference_pp'],initial_low_pp=original['reset_bootstrap_low_pp'],
                             initial_high_pp=original['reset_bootstrap_high_pp'],fresh_resets_per_policy=len(resets),
                             fresh_before_pct=100*sub[:,:,0].mean(),fresh_after_pct=100*sub[:,:,1].mean(),
                             fresh_change_pp=per_reset.mean(),fresh_low_pp=low,fresh_high_pp=high,
                             fresh_seed0_change_pp=100*difference[:,0].mean(),fresh_seed1_change_pp=100*difference[:,1].mean(),
                             fresh_gained=int(np.count_nonzero(difference>0)),fresh_lost=int(np.count_nonzero(difference<0))))
    assert len(rows)==10 and len(episodes)==design['total_new_episodes']
    csvfile('heldout_resets_200_by_task.csv',rows)
    csvfile('heldout_resets_200_episodes.csv',episodes)
    plot_holdout(rows)
    return rows


def plot_holdout(rows):
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharex=True,sharey=True,layout='constrained')
    fig.suptitle('Full target correction · 95% paired reset intervals for the trained policies',fontsize=11)
    for ax,gamma in zip(axes,(.995,.999)):
        selected=[r for r in rows if r['gamma']==gamma]
        for shift,stage,label,color,marker in ((-.12,'initial','Initial 50 resets','#727d8b','o'),
                                                (.12,'fresh','Fresh 200 resets','#116f69','s')):
            y=np.arange(len(selected))+shift
            points=np.array([r[stage+'_change_pp'] for r in selected])
            limits=np.array([[r[stage+'_low_pp'],r[stage+'_high_pp']] for r in selected])
            ax.errorbar(points,y,xerr=np.vstack([points-limits[:,0],limits[:,1]-points]),fmt=marker,
                        color=color,markersize=4,capsize=2,label=label)
        ax.axvline(0,color='gray',linestyle='--',lw=.8)
        ax.set(title=f'γ = {gamma}',xlabel='Success change after correction (pp)')
    tasks=[NAMES[t] for t in TASKS]+['Four-task mean']
    axes[0].set_yticks(np.arange(len(tasks)),tasks)
    axes[0].invert_yaxis()
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=2,fontsize=9)
    save(fig,'heldout_reset_replication.png')
