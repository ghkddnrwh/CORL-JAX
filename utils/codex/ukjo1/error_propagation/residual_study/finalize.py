"""Check complete study coverage and render the seed-level comparisons and Korean report."""
import csv
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from . import analyze
from .analyze import NAMES, OUTPUT, avg, csvfile, load, save
from .common import BASE_ROOT, TASKS, atomic, sha
from .holdout_analysis import summarize_holdout

ART = BASE_ROOT/"artifacts"


def read(name):
    with (OUTPUT/name).open() as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k in r:
            try:r[k]=float(r[k])
            except (TypeError,ValueError):pass
    return rows


def coverage():
    for r,stage,expected in [(BASE_ROOT,'train',48),(BASE_ROOT,'probe',80),(BASE_ROOT,'rollout',64),
                             (BASE_ROOT/'g995','train',16),(BASE_ROOT/'g995','probe',24),(BASE_ROOT/'g995','rollout',16),
                             (BASE_ROOT,'dose_train',8),(BASE_ROOT,'dose_rollout',24),(BASE_ROOT,'calibrate',8),
                             (BASE_ROOT/'g995','teacher_reference',8),(BASE_ROOT/'g995','dose_train',8),
                             (BASE_ROOT/'g995','dose_rollout',16),(BASE_ROOT/'g995','calibrate',8),
                             (BASE_ROOT,'heldout_rollout',32),(BASE_ROOT/'g995','heldout_rollout',32)]:
        path=r/'jobs'/f'{stage}_status.json'
        if not path.is_file() or load(path)['complete']!=expected:
            return False
    return True


def dose_results(gamma):
    art=ART if gamma==.999 else ART/'g995'
    levels=(0,50,100) if gamma==.999 else (0,100)
    prefix='fixed_teacher' if gamma==.999 else 'fixed_teacher_g995'
    rows=[];pairs=[];episodes=[]
    for task in TASKS:
        for seed in (0,1):
            cases={}
            observed=load(art/'fixed_teacher'/f'{task}_s{seed}'/'calibration'/'measured.json')
            assert observed['training_bank_size']==256 and observed['validation_repetitions']==32
            for pct in levels:
                sub=art/'fixed_teacher'/f'{task}_s{seed}'/f'correct{pct}'
                tr=load(sub/'trained.json')
                ev=load(sub/'rollout.json')
                assert ev['q_sha256']==tr['q_sha256'] and ev['n_episodes']==50 and tr['discount']==gamma
                a=dict(np.load(sub/'heldout_ranking.npz'))
                independent=observed['results'][f'correct{pct}']
                row={('ideal_4096_'+k if k in independent or k=='q_to_assigned_target_rms' else k):v for k,v in tr.items()}
                row.update(independent,success_pct=100*ev['success_rate'],reward_mean=ev['reward_mean'])
                rows.append(row);cases[pct]=(row,a,ev)
                for ep,(s,r,l) in enumerate(zip(ev['episode_successes'],ev['episode_rewards'],ev['episode_lengths'])):
                    episodes.append(dict(gamma=gamma,task=task,seed=seed,percent_corrected=pct,reset_seed=42+ep,success=s,reward=r,length=l))
            old,a,base_ep=cases[0]
            for pct in levels[1:]:
                new,b,ep=cases[pct]
                for k in ('parent_sha256','labels_sha256','minibatch_sha256'):assert new[k]==old[k]
                assert np.array_equal(a['indices'],b['indices'])
                assert old['delta_rms']>0 and new['delta_rms']>=0
                np.testing.assert_allclose(new['ideal_4096_delta_rms'],old['ideal_4096_delta_rms']*(1-pct/100),atol=1e-8)
                s0=np.array(base_ep['episode_successes']);s1=np.array(ep['episode_successes'])
                pairs.append(dict(gamma=gamma,task=task,seed=seed,percent_corrected=pct,
                                  success_before=old['success_pct'],success_after=new['success_pct'],
                                  success_pp=new['success_pct']-old['success_pct'],
                                  reward_change=new['reward_mean']-old['reward_mean'],
                                  common_reference_q_fit_pct=100*(new['q_to_common_reference_rms']/old['q_to_common_reference_rms']-1),
                                  score_pct=100*(new['zeta_abs']/old['zeta_abs']-1),
                                  before_zeta=old['zeta_abs'],after_zeta=new['zeta_abs'],
                                  clipped_before=old['clip_fraction'],clipped_after=new['clip_fraction'],
                                  rank_change=np.mean(a['scores'].argmax(1)!=b['scores'].argmax(1)),
                                  gained=int(np.sum((s0==0)&(s1==1))),lost=int(np.sum((s0==1)&(s1==0)))))
    csvfile(prefix+"_by_seed.csv",rows);csvfile(prefix+"_paired.csv",pairs)
    csvfile(prefix+"_episodes.csv",episodes)
    fig,axes=plt.subplots(2,4,figsize=(12,5.4),layout='constrained')
    for j,task in enumerate(TASKS):
        sr=[r for r in rows if r['task']==task]
        for i,(metric,lab) in enumerate([('success_pct','Success (%)'),('zeta_abs','Mean |score residual|')]):
            yy=[]
            for seed in (0,1):
                sy=[next(r[metric] for r in sr if r['correction']==pct/100 and r['seed']==seed) for pct in levels]
                axes[i,j].plot(levels,sy,'.--',color='grey',alpha=.65,lw=1)
                yy.append(sy)
            axes[i,j].plot(levels,np.mean(yy,axis=0),'o-',color='#167764')
            axes[i,j].set_xticks(levels)
            if i==0:
                axes[i,j].set_title(NAMES[task]);axes[i,j].set_ylim(-3,103)
            else:
                axes[i,j].set_xlabel('Value correction (%)')
            if j==0:axes[i,j].set_ylabel(lab)
    save(fig,prefix+"_dose.png")
    return rows,pairs


def joint_figure(primary,dose):
    fig,grid=plt.subplots(2,2,figsize=(8,6),sharey=True,layout='constrained')
    axes=grid.ravel()
    for j,(ax,title) in enumerate(zip(axes,('V ×4 vs ×1, γ=.995','V ×4 vs ×1, γ=.999',
                                             'Fixed teacher, full correction, γ=.995','Fixed teacher, full correction, γ=.999'))):
        values=([r for r in primary if r['q_updates']==20000 and r['gamma']==(.995,.999)[j]] if j<2
                else [r for r in dose if r['percent_corrected']==100 and r['gamma']==(.995,.999)[j-2]])
        for task,col in zip(TASKS,('#3069a6','#009e73','#d55e00','#aa65a1')):
            for seed,marker in ((0,'o'),(1,'^')):
                r=next(row for row in values if row['task']==task and row['seed']==seed)
                reduction=-r['zeta_abs_pct_change' if j<2 else 'score_pct']
                ax.scatter(reduction,r['success_pp'],s=50,marker=marker,color=col,edgecolor='white',linewidth=.4,
                           label=NAMES[task] if seed==0 else None)
        ax.axhline(0,color='gray',ls='--',lw=.75)
        if j<2:ax.axvline(0,color='gray',ls='--',lw=.75)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel('Independent |score| reduction (%)')
    axes[0].set_ylabel('Paired success change (pp)')
    axes[2].set_ylabel('Paired success change (pp)')
    handles,labels=axes[0].get_legend_handles_labels()
    for seed,marker in ((0,'o'),(1,'^')):
        handles.append(Line2D([],[],color='black',marker=marker,linestyle='None'))
        labels.append(f'Training seed {seed}')
    fig.legend(handles,labels,loc='outside lower center',ncols=3,fontsize=8)
    save(fig,'residual_vs_success.png')


def rollout_uncertainty():
    """Resample the same 50 reset IDs jointly across already-trained models."""
    branch=read('paired_episodes.csv')
    dose=read('fixed_teacher_episodes.csv')+read('fixed_teacher_g995_episodes.csv')
    sampled=np.random.default_rng(8357462).integers(0,50,size=(20000,50))
    results=[]
    for label in ('data4_g995','data4_g999','teacher100_g995','teacher50_g999','teacher100_g999'):
        is_dose=label.startswith('teacher')
        if is_dose:
            field,base,treated='percent_corrected',0,50 if '50_' in label else 100
            rows=[r for r in dose if r['gamma']==(.995 if '995' in label else .999)]
        else:
            field,base,treated='arm','data1','data4'
            gamma=.995 if '995' in label else .999
            rows=[r for r in branch if r['gamma']==gamma and r['step']==820000]
        per_task=[]
        for task in TASKS:
            group=[r for r in rows if r['task']==task and r[field] in (base,treated)]
            ordered={(r[field],int(r['seed']),int(r['reset_seed'])):r['success'] for r in group}
            ds=np.asarray([[ordered[treated,s,j]-ordered[base,s,j] for j in range(42,92)] for s in (0,1)])
            per_task.append(ds)
        for task,paired in zip([*TASKS,'four_task_mean'],[*per_task,np.stack(per_task)]):
            per_reset=paired.reshape(-1,50).mean(axis=0)*100
            lo,hi=np.quantile(per_reset[sampled].mean(axis=1),[.025,.975])
            results.append(dict(contrast=label,task=task,difference_pp=per_reset.mean(),reset_bootstrap_low_pp=lo,
                                reset_bootstrap_high_pp=hi,discordant_trained_model_episodes=int(np.count_nonzero(paired)),
                                scope='shared evaluation reset resampling, conditional on these two training seeds'))
    csvfile('paired_reset_uncertainty.csv',results)
    return results


def paper_table(primary,doses,intervals):
    """One per-environment lookup for the primary and fixed-teacher contrasts."""
    rows=[]
    for ci in intervals:
        label,task=ci['contrast'],ci['task']
        gamma=.995 if label.endswith('995') else .999
        if label.startswith('data4'):
            sub=[r for r in primary if r['gamma']==gamma and r['q_updates']==20000]
            baseline_key,treated_key,score_key='baseline_success_pct','treated_success_pct','zeta_abs_pct_change'
        else:
            pct=50 if '50_' in label else 100
            sub=[r for r in doses if r['gamma']==gamma and r['percent_corrected']==pct]
            baseline_key,treated_key,score_key='success_before','success_after','score_pct'
        if task!='four_task_mean':
            sub=[r for r in sub if r['task']==task]
        assert len(sub)==(8 if task=='four_task_mean' else 2)
        np.testing.assert_allclose(avg(sub,'success_pp'),ci['difference_pp'],atol=1e-10)
        rows.append(dict(contrast=label,gamma=gamma,task=task,success_before_pct=avg(sub,baseline_key),
                         success_after_pct=avg(sub,treated_key),success_change_pp=ci['difference_pp'],
                         seed0_change_pp=avg([r for r in sub if r['seed']==0],'success_pp'),
                         seed1_change_pp=avg([r for r in sub if r['seed']==1],'success_pp'),
                         score_reduction_pct=-avg(sub,score_key),reset_conditional_low_pp=ci['reset_bootstrap_low_pp'],
                         reset_conditional_high_pp=ci['reset_bootstrap_high_pp']))
    csvfile('paper_effects_by_task.csv',rows)


def main():
    if not coverage():raise SystemExit("Still waiting for registered checkpoints and paired rollout evaluations.")
    analyze.main()
    rows,pairs=dose_results(.999)
    secondary,replicated=dose_results(.995)
    intervals=rollout_uncertainty()
    fresh=summarize_holdout(intervals)
    report=[]
    line=report.append
    line("FEQ expectile 잔차 개입 실험")
    line("OGBench와 참값을 아는 분기 MDP에서 V 잔차와 성능의 관계")
    line("")
    combined=[r for r in pairs+replicated if r['percent_corrected']==100]
    reductions=[-r['score_pct'] for r in combined]
    line(f"MDP에서는 상태별 잔차를 줄이면 잘못된 가지 선택이 회복됐다. OGBench에서는 두 할인율의 16개 환경·시드 조합에서 고정 teacher를 이용한 직접 보정이 독립 잔차를 {min(reductions):.1f}~{max(reductions):.1f}% 줄였다.")
    for gamma in (.995,.999):
        m=next(r for r in fresh if r['task']=='four_task_mean' and r['gamma']==gamma)
        line(f"γ={gamma}에서 같은 정책을 새로운 초기 조건 200개로 재평가한 네 환경 평균 성공률은 {m['fresh_before_pct']:.2f}% → {m['fresh_after_pct']:.2f}%로 "
             f"{m['fresh_change_pp']:+.2f} pp 변했다. 첫 50회 평가의 변화는 {m['initial_change_pp']:+.2f} pp였다.")
    line("")
    line("새 초기 조건 200개에서 고정된 정책의 성공률을 독립 재평가")
    line("첫 50회의 환경별 95% 구간에 모두 0이 포함되어, 네 환경·두 할인율·두 학습 시드의 0%·100% 보정 정책을 전부 다시 평가했다. 같은 정책 파라미터의 해시를 대조했다. 초기 조건과 정책 난수는 첫 평가의 42~91과 겹치지 않는 1042~1241로 고정했다. 6,400개 추가 에피소드를 시작하기 전 모든 조건과 표본 수를 정했다. 두 평가를 합산하지 않았다.")
    line("보정은 원래 V 대신 같은 고정 critic과 Flow로 구한 256행동 expectile을 Q target에 쓰는 개입이다. 각 환경의 결과는 두 훈련 시드의 성공률 평균이며, 아래 구간은 두 정책쌍에 조건부인 평가 초기 조건 bootstrap 95% 구간이다.")
    line("γ       환경                    새 보정 전(%)  새 보정 후(%)   차이(pp)   95% 구간(pp)       seed 0 / 1(pp)     첫 50회 차이(pp)")
    for r in fresh:
        name=NAMES.get(r['task'],'네 환경 동일가중 평균')
        line(f"{r['gamma']:.3f}   {name:<24}  {r['fresh_before_pct']:7.2f}      {r['fresh_after_pct']:7.2f}     {r['fresh_change_pp']:+7.2f}   [{r['fresh_low_pp']:+6.2f}, {r['fresh_high_pp']:+6.2f}]    {r['fresh_seed0_change_pp']:+6.2f} / {r['fresh_seed1_change_pp']:+6.2f}           {r['initial_change_pp']:+6.2f}")
    endpoint_diffs=[r[key] for r in fresh if r['task']!='four_task_mean'
                    for key in ('fresh_seed0_change_pp','fresh_seed1_change_pp')]
    line(f"새 평가에서 16개 환경·시드·할인율 중 보정 후 성공률이 오른 경우는 {sum(v>0 for v in endpoint_diffs)}개, "
         f"동률 {sum(v==0 for v in endpoint_diffs)}개, 하락 {sum(v<0 for v in endpoint_diffs)}개였다.")
    for task in ('cube2','scene','puzzle4'):
        r=next(r for r in fresh if r['gamma']==.999 and r['task']==task)
        line(f"γ=.999 {NAMES[task]}의 보정 효과는 첫 50회 {r['initial_change_pp']:+.2f} pp, 새 200회 {r['fresh_change_pp']:+.2f} pp였다. "
             f"새 평가의 학습 seed 0과 1에서는 각각 {r['fresh_seed0_change_pp']:+.2f}, {r['fresh_seed1_change_pp']:+.2f} pp였다.")
    line("초기 조건 수를 늘리면 이번에 얻은 정책의 성공률은 정밀하게 측정할 수 있다. 다른 학습 시드에서 같은 정책 개선이 나타날지는 이 구간의 범위 밖이다. 환경별 구간은 다중 비교 보정 없이 각각 계산했다.")
    line("")
    line("OGBench의 주 결과")
    line("환경은 이전 전체 학습에서 FEQ가 앞섰던 HM-M과 Scene, learned Flow-V가 앞섰던 Cube Double과 Puzzle 4×4를 두 개씩 사전에 골랐다. 네 환경 모두 폭 512의 네 층, τ=.9, target critic 두 head의 평균을 사용했다. 실행 시에는 같은 Flow에서 9개 행동을 뽑아 online 두 head의 최솟값이 가장 큰 행동을 골랐다.")
    line("같은 dataset-V 800K에서 분기해 2만 회 Q를 업데이트했다. 매 Q 업데이트당 V를 데이터 행동으로 한 번 또는 네 번 학습했다. 동일 학습 seed에서 50개 초기 조건을 짝지어 비교했다. 각 값은 seed 0과 1에 같은 가중치를 준 성공률이다. pp는 퍼센트포인트다.")
    line("잔차는 공식 validation split의 비종료 next state 256곳에서 계산한 평균 |G|다. 표의 잔차 변화율은 각 시드에서 계산한 상대 변화율의 평균이다. dataset-V의 Flow 기준 잔차에는 행동분포 차이도 포함된다.")
    line("")
    line("γ       환경                   1회(%)  4회(%)   차이(pp)  seed 0 / 1(pp)     잔차 변화(%)   순위 변경(%)")
    cc=read('data4_minus_data1.csv')
    joint_figure(cc,pairs+replicated)
    paper_table(cc,pairs+replicated,intervals)
    tasks=read('primary_by_task.csv')
    for gamma in (.995,.999):
        for task in TASKS:
            x=next(r for r in tasks if r['gamma']==gamma and r['task']==task)
            es=sorted([r for r in cc if r['gamma']==gamma and r['task']==task and r['q_updates']==20000],key=lambda r:r['seed'])
            line(f"{gamma:.3f}   {NAMES[task]:<21} {x['baseline_success_pct']:6.1f}  {x['treated_success_pct']:6.1f}  {x['success_pp']:+8.1f}    {es[0]['success_pp']:+5.0f} / {es[1]['success_pp']:+5.0f}       {x['zeta_abs_pct_change']:+8.1f}       {100*x['rank_change']:7.1f}")
        es=[r for r in cc if r['gamma']==gamma and r['q_updates']==20000]
        line(f"네 환경 동일가중 평균             {avg(es,'baseline_success_pct'):6.2f}  {avg(es,'treated_success_pct'):6.2f}  {avg(es,'success_pp'):+8.2f} pp")
        line(f"8개 환경·시드 중 잔차가 줄어든 조합 {sum(r['zeta_abs_pct_change']<0 for r in es)}개, 잔차 감소와 성공률 상승을 함께 보인 조합 {sum(r['zeta_abs_pct_change']<0 and r['success_pp']>0 for r in es)}개. 검증 데이터 행동의 상태그룹 score RMS가 줄어든 조합 {sum(r['data_group_score_rms_pct_change']<0 for r in es)}개.")
        line(f"환경·시드별 V×4/×1 학습 소요시간 비율 평균 {np.mean([r['treated_seconds']/r['baseline_seconds'] for r in es]):.2f}배. 병렬 실행 중 측정했으며 Q 업데이트 수 기준으로 맞췄다.")
    line("")
    line("네 가지 target 구성의 γ=0.999 결과")
    full=read('branch_by_seed_checkpoint.csv')
    line("환경                       데이터 V 1회      데이터 V 4회      Flow-9 V       FEQ-9  (%)")
    for task in TASKS:
        v=[100*avg([r for r in full if r['gamma']==.999 and r['step']==820000 and r['task']==task and r['arm']==a],'success') for a in analyze.ARMS]
        line(f"{NAMES[task]:<25}  "+"        ".join(f"{i:6.1f}" for i in v))
    line("모두 같은 데이터-V에서 시작했다. Flow-9 V는 현재 상태에서 Flow 행동 9개에 V 회귀를 수행했다. FEQ-9는 다음 상태에서 Flow 행동 9개의 empirical expectile을 바로 썼다. 그림은 800K, 805K, 820K 성공률이며 별도 actor 없이 같은 best-of-9로 실행했다.")
    line("")
    line("고정 target critic에서 V 잔차를 직접 보정한 추가 대조")
    line("계획에 추가한 별도 실험이다. 분포 혼재를 줄이기 위해 Flow-9 V가 이미 학습된 B800K에서 시작했다. 각 환경·시드에서 같은 131,072개 학습 전이와 같은 Flow 후보 256개로 기준값을 계산했다. 다음 상태 V를 기준값 방향으로 0%, 50%, 100% 이동시키고, 각 조건에서 동일한 Q minibatch로 4,096회 학습했다. target critic과 Flow, 원래 V는 고정했다.")
    line("γ=0.999 환경              0%(원래)     50%     100%       100%−0%(pp)     잔차 변화(%)")
    pfull=[r for r in pairs if r['percent_corrected']==100]
    for task in TASKS:
        m=[avg([r for r in rows if r['task']==task and r['correction']==d],'success_pct') for d in (0,.5,1.)]
        ts=[r for r in pfull if r['task']==task]
        line(f"{NAMES[task]:<25}  {m[0]:7.1f}     {m[1]:6.1f}   {m[2]:6.1f}       {m[2]-m[0]:+7.1f}          {avg(ts,'score_pct'):+7.1f}")
    m=[avg([r for r in rows if r['correction']==d],'success_pct') for d in (0,.5,1.)]
    line(f"네 환경 동일가중 평균          {m[0]:7.2f}    {m[1]:6.2f}   {m[2]:6.2f}       {m[2]-m[0]:+7.2f}")
    line(f"독립 score 감소 {sum(r['score_pct']<0 for r in pfull)}/8, 성공률 상승/동률/하락 {sum(r['success_pp']>0 for r in pfull)}/{sum(r['success_pp']==0 for r in pfull)}/{sum(r['success_pp']<0 for r in pfull)}. 정책 순위가 바뀐 검증 상태 비율의 평균 {avg(pfull,'rank_change')*100:.1f}%.")
    line("")
    line("γ=0.995 환경               0%(원래)     100%       100%−0%(pp)     잔차 변화(%)")
    for task in [*TASKS,'mean']:
        group=[r for r in replicated if task=='mean' or r['task']==task]
        line(f"{NAMES.get(task,'네 환경 동일가중 평균'):<25}  {avg(group,'success_before'):7.2f}    {avg(group,'success_after'):6.2f}     {avg(group,'success_pp'):+7.2f}          {avg(group,'score_pct'):+7.1f}")
    line(f"독립 score 감소 {sum(r['score_pct']<0 for r in replicated)}/8, 성공률 상승/동률/하락 {sum(r['success_pp']>0 for r in replicated)}/{sum(r['success_pp']==0 for r in replicated)}/{sum(r['success_pp']<0 for r in replicated)}. 두 번째 할인율에서는 0%와 100% 끝점만 비교했다.")
    line("같은 frozen teacher의 V-reference 차이를 조절한 단일 Bellman 회귀다. 참 환경 Q는 알려져 있지 않다. validation에서도 실제 학습과 같은 크기인 256개 후보를 독립적으로 32번 뽑아, 별도 2048개로 score를 평가하고 별도 4096개를 기준값으로 썼다. 100% 보정에도 유한 표본 오차가 남는다. 처음 계산했던 고정밀 기준값 자체로 보정하는 이상화된 수치는 CSV의 ideal_4096 열에 따로 보존했다. 보정 실험의 결론과 그림은 실제 256개 표본 진단을 사용한다.")
    line("여기서 줄인 잔차는 Q 학습에 실제로 전달한 다음 상태 값의 잔차다. 원래 V 네트워크의 가중치는 고정했다. 0%와 100% 조건의 검증 전이에서 target clipping이 작동한 최대 비율은 "
         f"{100*max(max(r['clipped_before'],r['clipped_after']) for r in combined):.2f}%였다.")
    line(f"후속 Q를 동일한 고정 Bellman 기준값과 비교하면, 검증 전이의 Q RMSE는 16개 중 {sum(r['common_reference_q_fit_pct']<0 for r in combined)}개에서 줄었다. "
         f"같은 상태·행동 후보에서도 최고 Q 행동이 달라진 상태의 비율은 조합별 {100*min(r['rank_change'] for r in combined):.1f}~{100*max(r['rank_change'] for r in combined):.1f}%였다. "
         "이 RMSE는 해당 critic과 Flow로 만든 target에 대한 적합도를 측정한다. 실제로 더 좋은 행동을 골랐는지는 rollout 성공률에서 확인할 수 있다.")
    line("")
    line("체크포인트 진단과 V만 추가 학습한 대조")
    line("γ=0.999에서 A와 B의 800K·900K·1M을 비교했다. 다음은 같은 Flow 행동분포로 V를 학습한 B에서 두 시드와 세 시점의 평균이다.")
    line("환경                           V 차이 RMS   두 기준 bank 차이 RMS    9개 표본 RMSE    κ 평균")
    archived_b=[r for r in read('archive_by_task.csv') if r['archive']=='B']
    for r in archived_b:
        line(f"{NAMES[r['task']]:<28}  {r['delta_rms']:8.3f}             {r['reference_check_rms']:7.3f}         {r['small_rmse']:8.3f}      {r['kappa_mean']:.3f}")
    scene=next(r for r in archived_b if r['task']=='scene')
    line(f"같은 critic과 Flow에서 9개 후보로 직접 구한 expectile은 네 환경 중 {sum(r['small_rmse']<r['delta_rms'] for r in archived_b)}개에서 learned V보다 큰 표본 기준에 가까웠다. "
         f"상태별 Δ와 ζ/κ의 상관을 각 체크포인트에서 계산한 뒤 평균하면 환경에 따라 {min(r['delta_pred_corr'] for r in archived_b):.2f}~{max(r['delta_pred_corr'] for r in archived_b):.2f}였다. "
         f"예를 들어 Scene에서 Δ의 RMS는 {scene['delta_rms']:.2f}이고, 선형식과 실제 Δ 차이의 RMS는 {scene['linear_rmse']:.2f}이었다. 큰 편차에 국소식을 그대로 사용하면 크기를 잘못 추정할 수 있다.")
    line("Flow 기준 진단은 공식 검증 전이의 동일한 256개 비종료 다음 상태에서 수행했다. 독립 후보 묶음 4096/4096개로 기준 expectile 두 개를, 별도 2048개로 score와 기울기를 계산했다. 9개 bank는 128회 반복했다. Delta와 ζ/κ는 국소 관계이며 큰 잔차에서는 차이가 날 수 있다. 상태별 진단과 finite-N의 bias·분산·RMSE가 별도로 저장돼 있다. 데이터 행동 진단은 별도의 검증 전이 8,192개를 고정된 16개 상태 그룹으로 나눠 score를 측정했다. 그룹 안에서도 부호가 상쇄될 수 있다.")
    line("아카이브 A와 B의 진단은 각각 자기 checkpoint의 target critic과 자기 Flow를 기준으로 한다. 원래 A와 B 사이의 차이는 서로 다른 학습 경로도 포함한다. 후속 분기에서만 각 비교군의 시작 가중치와 optimizer를 정확히 맞췄다.")
    fq=read('fixed_Q_before_after.csv')
    for src in ['A','B']:
        ss=[r for r in fq if r['source']==src]
        line(f"{src}800K 고정 critic에서 V 업데이트만 1,024회 추가했을 때 |score| 상대 변화 평균 {avg(ss,'zeta_abs_pct_change'):+.1f}%, 감소 {sum(r['zeta_abs_pct_change']<0 for r in ss)}/8. V 차이 RMS의 상대 변화 평균 {avg(ss,'delta_rms_pct_change'):+.1f}%. Online Q와 실행 행동 순위는 원래와 같았다.")
    line("")
    line("참값을 아는 실험")
    line("Uniform[0,1]에서 critic에 상수 c를 더했을 때 expectile 이동량은 c였다. score 식 G+ζ=0에 perturbation을 주면 국소 gain은 1/√(τ(1−τ))이었다. τ=.9에서는 3.333, τ=.99에서는 10.050이다. G와 ζ는 계획서의 비정규화 단위를 썼다.")
    sm=read('synthetic/sampled_tabular.csv')
    mdp=read('synthetic/branch_mdp.csv')
    for gamma in (.995,.999):
        def rates(c):
            return 100*avg([r for r in sm if r['gamma']==gamma and r['kind']=='residual' and r['perturbation']==c],'late_preferred_branch_rate')
        def ret(c):
            return next(r['true_return'] for r in mdp if r['gamma']==gamma and r['depth']==8 and r['kind']=='residual' and r['location']=='bad_all' and r['perturbation']==c)
        line(f"깊이 8, γ={gamma}. 열등한 경로 각 상태의 ζ를 .002 → .001 → 0으로 줄일 때 sampled tabular 학습의 좋은 가지 선택률 {rates(.002):.2f}% → {rates(.001):.2f}% → {rates(0):.2f}%. 정확한 greedy 정책 return은 ζ=.002에서 {ret(.002):.6f}, ζ=0에서 {ret(0):.6f}.")
    q_only=[r for r in sm if r['kind']=='critic' and r['perturbation']==.002]
    line(f"같은 열등 경로에 Q 출력 교란 .002만 준 대조에서 두 할인율·16개 시드의 좋은 가지 선택률은 평균 {100*avg(q_only,'late_preferred_branch_rate'):.1f}%였다. "
         "이 분기 MDP에서는 한 상태의 score 잔차가 V를 움직이는 국소 배율이 1/.18이고, 이 방향의 오차가 뒤에서 앞까지 누적된다.")
    line("좋은 가지 선택률은 16개 시드별 2M 업데이트의 마지막 10%에 기록한 greedy 선택 지표다. 두 경로에 같은 잔차를 주면 순위가 유지됐다. 부호·위치·깊이·할인율을 모두 바꿔 3,800개 정확해를 계산했다. 같은 숫자의 Q 출력 교란과 score 잔차는 서로 다른 정의의 오차다.")
    line("")
    line("해석 범위")
    line("MDP에서는 주입한 상태별 score 잔차를 줄여 선택과 실제 return을 회복시킬 수 있었다. OGBench에서는 동시에 세 가지를 확인해야 한다. 독립 score가 실제로 줄었는지, 같은 후보에서 Q의 순위가 달라졌는지, 실제 rollout 성공률이 올랐는지다. 감소와 상승이 함께 관측된 환경은 그 조건의 근거다. 잔차를 줄였는데 성공률이 내려간 경우는 단조 개선에 대한 반례로 함께 보고한다.")
    line("네 기본 task, 두 학습 시드, 체크포인트에서의 짧은 분기다. 50개 평가 에피소드는 훈련 시드 수를 늘리지 않는다. 실제 행동분포와 Flow의 차이, finite-N 목표의 편향, target clipping, 초기 학습·장기 동역학까지 한꺼번에 판정할 수 없다.")
    line("아래 다섯 비교는 원래의 50개 평가 초기 조건에 대한 결과다. 동일한 reset ID를 모든 비교군·학습시드에서 함께 20,000회 재표집했다. 95% 구간은 이번에 학습한 정책과 네 환경에 조건부이며 재학습 간 불확실성은 포함하지 않는다. 독립적인 새 200회 결과는 보고서 첫 표에 있다.")
    for r in intervals:
        if r['task']=='four_task_mean':
            line(f"{r['contrast']}  {r['difference_pp']:+.2f} pp  [{r['reset_bootstrap_low_pp']:+.2f}, {r['reset_bootstrap_high_pp']:+.2f}]")
    line("")
    line("재현 및 산출물")
    line("실험 설정은 registration.json, g995/registration.json, 고정 teacher 보완은 fixed_teacher_registration.json, toy MDP는 synthetic_design.json에 기록했다. analysis 아래 CSV는 환경·훈련 시드·학습 시점 단위며, paired_episodes.csv와 fixed_teacher_episodes.csv는 평가 reset별 성공·보상·길이를 제공한다.")
    line("paper_effects_by_task.csv에는 두 할인율의 개입별 성공률, 시드별 차이, 잔차 감소율, 평가 초기 조건에 대한 구간을 함께 정리했다.")
    line("별도 등록한 초기 조건 재검증은 holdout_registration.json, heldout_resets_200_by_task.csv, heldout_resets_200_episodes.csv, heldout_reset_replication.png에 있다. 두 할인율 각각의 heldout_rollout 대기열이 기존 Q를 불러와 평가했다. finite9_bias_variance.png는 독립 9행동 expectile의 상태별 bias RMS와 표본 표준편차 RMS를 나타낸다.")
    line("원래 학습 코드와 한 스텝 Q/V/target 파라미터를 비교했고, 보존된 체크포인트로 기존 평가의 처음 세 에피소드를 다시 실행해 성공·보상·길이를 검증했다. 세부 수치는 provenance.json에 있다.")
    line("실험 모듈은 utils.codex.ukjo1.error_propagation.residual_study에 있다. 저장된 결과에서 그림·표를 다시 만들려면 저장소 루트에서 아래 명령을 실행한다.")
    line("  python -m utils.codex.ukjo1.error_propagation.residual_study.finalize")
    line("synthetic 모듈은 Numba와 SciPy가 있는 분석 환경에서 독립 실행할 수 있다. OGBench 학습과 rollout은 training_environment.json의 JAX 환경을 쓴다. 기본 할인율은 .999이며 FEQ_RESIDUAL_DISCOUNT=.995로 별도 아카이브를 선택한다. queue.py의 train·probe·rollout 단계는 기존 완료 파일을 재사용한다. 두 할인율의 고정 teacher 추가 실험은 dose_train·calibrate·dose_rollout 단계이고, .995의 B 체크포인트 기준값은 teacher_reference 단계에서 계산한다. 고정-Q의 추가 V replay와 주 실험 Q replay는 별도 RNG를 썼고, 모델 PRNG 시작값은 각 parent checkpoint에서 복원했다.")
    (OUTPUT/'REPORT_KO.txt').write_text('\n'.join(report)+'\n')
    module=Path(__file__).resolve().parent
    original_episodes=sum(len(read(f)) for f in ('paired_episodes.csv','fixed_teacher_episodes.csv','fixed_teacher_g995_episodes.csv'))
    holdout_episodes=len(read('heldout_resets_200_episodes.csv'))
    proven=dict(phase='complete',coverage=load(OUTPUT/'coverage.json'),fixed_teacher_checkpoints=40,
                task_environment_ids=dict(TASKS),
                initial_rollout_episodes=original_episodes,independent_holdout_rollout_episodes=holdout_episodes,
                new_rollout_episodes=original_episodes+holdout_episodes,
                archived_episode_reproduction=sum(load(f)['n_episodes'] for r in (ART,ART/'g995') for f in (r/'parity').glob('*.json')),
                one_step=load(ART/'one_step_verification.json'),python_analysis=platform.python_version(),numpy_analysis=np.__version__,
                study_code={f.name:sha(f) for f in sorted(module.glob('*.py'))},
                registrations={str(f.relative_to(BASE_ROOT)):sha(f) for f in (BASE_ROOT/'registration.json',
                            BASE_ROOT/'synthetic_design.json',BASE_ROOT/'fixed_teacher_registration.json',BASE_ROOT/'calibration_note.json',BASE_ROOT/'holdout_registration.json',
                            BASE_ROOT/'g995/registration.json',BASE_ROOT/'g995/fixed_teacher_registration.json')})
    assert original_episodes==6000 and holdout_episodes==6400 and proven['archived_episode_reproduction']==96
    atomic(OUTPUT/'provenance.json',proven)
    print(OUTPUT/'REPORT_KO.txt')


if __name__=='__main__':
    import argparse
    import os
    import sys
    import time
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    if parser.parse_args().wait:
        while not coverage():
            time.sleep(20)
        os.execv(sys.executable,[sys.executable,'-m',__spec__.name])
    main()
