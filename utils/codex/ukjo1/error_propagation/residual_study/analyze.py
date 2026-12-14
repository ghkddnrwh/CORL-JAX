"""Aggregate per training seed, pair runs and make the registered residual-study figures."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import ARCHIVES, BASE_ROOT, TASKS, atomic

OUTPUT = BASE_ROOT/"analysis"
NAMES = {"hmm":"HumanoidMaze Medium","scene":"Scene","cube2":"Cube Double","puzzle4":"Puzzle 4×4"}
ARMS = ("data1","data4","flow9_v","direct9")
LABELS = {"data1":"Dataset V ×1","data4":"Dataset V ×4","flow9_v":"Flow-9 V","direct9":"Direct FEQ-9"}
COLORS = {"data1":"#465971","data4":"#c06432","flow9_v":"#168578","direct9":"#785999"}
METRICS = ("zeta_abs","zeta_rms","delta_rms","kappa_mean","small_bias_mean","small_sd_rms","small_rmse",
           "reference_check_rms","data_group_score_rms","data_expectile_loss","linear_rmse")


def load(path):
    return json.loads(path.read_text())


def csvfile(name,rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUTPUT/name).open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=fields,extrasaction="raise")
        w.writeheader()
        w.writerows(rows)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))


def avg(rows,key):
    return float(np.mean([r[key] for r in rows]))


def save(fig,name):
    fig.savefig(OUTPUT/name,dpi=190,bbox_inches="tight")
    plt.close(fig)


def diagnostic_outputs():
    rows, arrays = [], {}
    files=(BASE_ROOT/"artifacts"/"diagnostics").glob("*/*/metrics.json")
    for f in sorted(files,key=lambda path:(path.parents[1].name,int(path.parent.name))):
        row = load(f)
        task,seed,arm,step = (row[k] for k in ("task","seed","archive","step"))
        a=dict(np.load(f.with_name("states.npz")))
        delta,pred = a["delta"],a["local_prediction"]
        local=(np.abs(delta)<=np.sqrt(a["small_var"]))
        row.update(local_state_fraction=float(np.mean(local)),nearby_local_rmse=rms((delta-pred)[local]) if local.any() else None,
                   delta_pred_corr=float(np.corrcoef(delta,pred)[0,1]))
        np.testing.assert_allclose(row["small_rmse"]**2,row["small_bias_rms"]**2+row["small_sd_rms"]**2,rtol=2e-6)
        arrays[task,seed,arm,step]=a
        old=arrays.get((task,seed,arm,800000))
        if old is not None:
            row["argmax_changed_vs_800k"]=float(np.mean(a["rank_scores"].argmax(1)!=old["rank_scores"].argmax(1)))
        rows.append(row)
    assert len(rows)==48
    csvfile("archive_by_seed_checkpoint.csv",rows)
    out=[]
    for task in TASKS:
        for arm in ("A","B"):
            subset=[r for r in rows if r["task"]==task and r["archive"]==arm]
            out.append(dict(task=task,archive=arm,seeds=2,checkpoints_per_seed=3,
                            **{k:avg(subset,k) for k in (*METRICS,"small_bias_rms","delta_pred_corr","local_state_fraction")}))
    csvfile("archive_by_task.csv",out)
    fig,axes=plt.subplots(3,4,figsize=(12,7.1),layout="constrained")
    for col,task in enumerate(TASKS):
        for arm,style in (("A","--"),("B","-")):
            sub=[r for r in rows if r["task"]==task and r["archive"]==arm]
            xs=[800000,900000,1000000]
            for i,metric in enumerate(["zeta_rms","delta_rms"]):
                means=[avg([r for r in sub if r["step"]==s],metric) for s in xs]
                axes[i,col].plot(np.array(xs)/1e6,means,style,marker=".",label={"A":"Dataset V","B":"Flow-9 V"}[arm])
            if arm=='B':
                axes[1,col].plot(np.array(xs)/1e6,[avg([r for r in sub if r["step"]==s],"small_rmse") for s in xs],
                                 ":",color="#846f36",lw=2,label="Direct N=9 RMSE")
                axes[1,col].plot(np.array(xs)/1e6,[avg([r for r in sub if r["step"]==s],"reference_check_rms") for s in xs],
                                 "-.",color="gray",lw=1,label="Two reference banks")
                d=np.concatenate([arrays[task,sd,arm,step]["delta"] for sd in (0,1) for step in xs])
                p=np.concatenate([arrays[task,sd,arm,step]["local_prediction"] for sd in (0,1) for step in xs])
                axes[2,col].scatter(p,d,s=4,alpha=.16,linewidths=0,color="#107c70")
                lo,hi=min(p.min(),d.min()),max(p.max(),d.max())
                axes[2,col].plot([lo,hi],[lo,hi],color="gray",lw=.9,ls="--")
                axes[2,col].set_xlabel("Predicted ζ / κ")
        axes[0,col].set_title(NAMES[task])
        axes[1,col].set_xlabel("Training steps (millions)")
    axes[0,0].set_ylabel("Score residual RMS")
    axes[1,0].set_ylabel("Value error (Q units)")
    axes[2,0].set_ylabel("Observed V − reference")
    axes[0,0].legend(fontsize=7);axes[1,0].legend(fontsize=6)
    save(fig,"archive_diagnostics.png")
    fig,axes=plt.subplots(1,4,figsize=(11,3.2),layout="constrained")
    for ax,task in zip(axes,TASKS):
        subset=[r for r in rows if r["task"]==task and r["archive"]=="B"]
        steps=sorted({r["step"] for r in subset})
        for key,label,style in (("small_bias_rms","RMS bias","o-"),
                                ("small_sd_rms","Sampling SD (RMS)","s--"),
                                ("small_rmse","Total RMSE","^:")):
            values=[avg([r for r in subset if r["step"]==step],key) for step in steps]
            ax.plot(np.asarray(steps)/1000,values,style,label=label,ms=4)
        ax.set(title=NAMES[task],xlabel="Training steps (thousands)",xticks=[800,900,1000],ylim=(0,None))
    axes[0].set_ylabel("Direct 9-action expectile error")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=3,fontsize=8)
    save(fig,"finite9_bias_variance.png")
    return rows,out


def fixed_outputs():
    rows=[]
    for f in sorted((BASE_ROOT/"artifacts/fixed_q").glob("*/probe_1024/metrics.json")):
        new=load(f); olddir=BASE_ROOT/"artifacts/diagnostics"/f.parents[1].name/"800000"
        old=load(olddir/"metrics.json")
        a,b=np.load(olddir/"states.npz"),np.load(f.with_name("states.npz"))
        np.testing.assert_array_equal(a["rank_scores"],b["rank_scores"])
        np.testing.assert_allclose(a["reference"],b["reference"],atol=3e-4,rtol=3e-6)
        row={k:new[k] for k in ("source","task","seed","q_steps","v_steps")}
        for k in ("zeta_abs","zeta_rms","delta_rms","data_group_score_rms","data_expectile_loss"):
            row.update({k+"_before":old[k],k+"_after":new[k],k+"_pct_change":100*(new[k]/old[k]-1)})
        rows.append(row)
    csvfile("fixed_Q_before_after.csv",rows)
    if len(rows)==16:
        fig,axes=plt.subplots(1,2,figsize=(8.5,3.4),layout="constrained")
        for ax,metric,title in zip(axes,("zeta_abs","delta_rms"),("Independent |score|","V discrepancy RMS")):
            for j,arm in enumerate(("A","B")):
                sub=[r for r in rows if r["source"]==arm]
                x=np.array([list(TASKS).index(r["task"]) for r in sub])+(.11 if j else -.11)
                ax.scatter(x,[r[metric+"_pct_change"] for r in sub],label=("Dataset V","Flow-9 V")[j],alpha=.8)
            ax.set_xticks(range(4),["HM-M","Scene","Cube-D","Puzzle-4"])
            ax.set_title(title);ax.axhline(0,color="grey",ls="--",lw=.8)
        axes[0].set_ylabel("Change after 1,024 V updates (%)");axes[1].legend()
        save(fig,"fixed_Q_before_after.png")
    return rows


def experiment(gamma):
    art=BASE_ROOT/"artifacts"
    if gamma==.995:
        art=art/"g995"
    parent=BASE_ROOT.parent/ARCHIVES[gamma]
    rows=[]; delta=[]; comparisons=[]; episodes=[]
    for task in TASKS:
        for seed in (0,1):
            base=art/"diagnostics"/f"A_{task}_s{seed}"/"800000"
            if not (base/"metrics.json").exists():
                continue
            prev=load(base/"metrics.json")
            arrays=np.load(base/"states.npz")
            first=load(parent/"evaluations"/f"A_{task}_s{seed}"/"800000_lean.json")
            rows.append(dict(gamma=gamma,task=task,seed=seed,arm="start",step=800000,
                             success=first["success_rate"],reward_mean=first["reward_mean"],**{k:prev[k] for k in METRICS}))
            for n in ((5000,20000) if gamma==.999 else (20000,)):
                window={}
                for arm in (ARMS if gamma==.999 else ARMS[:2]):
                    case=art/"branches"/f"{arm}_{task}_s{seed}"
                    probe=case/f"probe_{n}"
                    evpath=case/f"rollout_{n}.json"
                    if not (probe/"metrics.json").exists() or not evpath.exists():
                        continue
                    d=load(probe/"metrics.json"); e=load(evpath); a=dict(np.load(probe/"states.npz"))
                    assert d["snapshot_sha256"]==e["snapshot_sha256"] and d["q_steps"]==e["q_steps"]==n
                    assert len(e["episode_successes"])==50 and e["first_episode_seed"]==42
                    assert d["parent_sha256"]==prev["checkpoint_sha256"]==e["parent_sha256"]
                    rank0=arrays["rank_scores"].argmax(1)
                    metrics={k:v for k,v in d.items() if isinstance(v,(float,int)) and k not in ("seed","step")}
                    row=dict(**metrics,task=task,seed=seed,arm=arm,step=800000+n,
                             success=e["success_rate"],reward_mean=e["reward_mean"],rollout_seconds=e["seconds"],
                             rank_change_vs_start=float(np.mean(a["rank_scores"].argmax(1)!=rank0)),
                             target_change_rms_vs_start=rms(a["clipped_target"]-arrays["clipped_target"]))
                    with (case/f"snapshot_{n}.pkl").open("rb") as stream:
                        import pickle
                        meta=pickle.load(stream)["meta"]
                    row["training_seconds"]=meta["elapsed"]
                    rows.append(row);window[arm]=(row,a,e,meta)
                    for i,(s,r,l) in enumerate(zip(e["episode_successes"],e["episode_rewards"],e["episode_lengths"])):
                        episodes.append(dict(gamma=gamma,task=task,seed=seed,arm=arm,step=800000+n,reset_seed=42+i,success=s,reward=r,length=l))
                for arm in window:
                    if "data1" not in window or arm=="data1":
                        continue
                    ref,old,old_ep,meta1=window["data1"]; now,new,ep,meta2=window[arm]
                    assert meta1["replay_chunks"]==meta2["replay_chunks"]
                    assert np.array_equal(old["indices"],new["indices"])
                    a,b=np.array(old_ep["episode_successes"]),np.array(ep["episode_successes"])
                    one=dict(gamma=gamma,task=task,seed=seed,arm=arm,q_updates=n,
                             baseline_success_pct=100*a.mean(),treated_success_pct=100*b.mean(),
                             success_pp=100*np.mean(b-a),reward_change=now["reward_mean"]-ref["reward_mean"],
                             gained_episodes=int(np.sum((a==0)&(b==1))),lost_episodes=int(np.sum((a==1)&(b==0))),
                             rank_change=float(np.mean(old["rank_scores"].argmax(1)!=new["rank_scores"].argmax(1))),
                             preclip_target_delta_rms=rms(new["raw_target"]-old["raw_target"]),
                             clipped_target_delta_rms=rms(new["clipped_target"]-old["clipped_target"]),
                             baseline_clip_fraction=ref["clip_fraction"],treated_clip_fraction=now["clip_fraction"],
                             baseline_action_gap=ref["action_gap_mean"],treated_action_gap=now["action_gap_mean"],
                             baseline_seconds=ref["training_seconds"],treated_seconds=now["training_seconds"])
                    if arm!="direct9":
                        for key in ("zeta_abs","zeta_rms","delta_rms","data_group_score_rms","data_expectile_loss"):
                            one[key+"_pct_change"]=100*(now[key]/ref[key]-1)
                    comparisons.append(one)
                    if arm=="data4":
                        delta.append(one)
    return rows,delta,comparisons,episodes


def plot_branches(rows,paired):
    for gamma in (.999,.995):
        complete=[r for r in paired if r["gamma"]==gamma and r["q_updates"]==20000]
        if len(complete)!=8:
            continue
        fig,axes=plt.subplots(2,4,figsize=(12,5.8),layout="constrained")
        for col,task in enumerate(TASKS):
            sub=[r for r in rows if r["gamma"]==gamma and r["task"]==task]
            for arm in (ARMS if gamma==.999 else ARMS[:2]):
                xs=[800000,805000,820000] if gamma==.999 else [800000,820000]
                for i,key in enumerate(("success","zeta_abs")):
                    if i==1 and arm=="direct9":
                        continue
                    y=[];sx=[];seed_ys=[[],[]]
                    for x in xs:
                        sr=[r for r in sub if r["arm"]==("start" if x==800000 else arm) and r["step"]==x]
                        if len(sr)!=2:
                            continue
                        scale=100 if i==0 else 1
                        sx.append(x/1000);y.append(scale*avg(sr,key))
                        for s in (0,1):seed_ys[s].append(scale*next(r[key] for r in sr if r["seed"]==s))
                    if len(sx)>1:
                        axes[i,col].plot(sx,y,".-",color=COLORS[arm],label=LABELS[arm])
                        for sy in seed_ys:axes[i,col].plot(sx,sy,lw=.6,color=COLORS[arm],alpha=.21)
            axes[0,col].set_title(NAMES[task]);axes[0,col].set_ylim(-3,103);axes[1,col].set_xlabel("Q updates (thousands)")
        axes[0,0].set_ylabel("Rollout success (%)");axes[1,0].set_ylabel("Mean |score residual|")
        axes[0,0].legend(fontsize=7)
        save(fig,f"interventions_g{int(1000*gamma)}.png")


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    archived,summary=diagnostic_outputs(); fixed=fixed_outputs()
    rows=[]; paired=[]; comp=[]; eps=[]
    for gamma in (.999,.995):
        a,b,c,d=experiment(gamma)
        rows.extend(a);paired.extend(b);comp.extend(c);eps.extend(d)
    csvfile("branch_by_seed_checkpoint.csv",rows)
    csvfile("data4_minus_data1.csv",paired)
    csvfile("all_arms_minus_data1.csv",comp)
    csvfile("paired_episodes.csv",eps)
    plot_branches(rows,paired)
    final=[r for r in paired if r["q_updates"]==20000]
    bounds=[]
    for gamma in (.995,.999):
        for task in TASKS:
            es=[r for r in final if r["gamma"]==gamma and r["task"]==task]
            if len(es)!=2:continue
            merged={"gamma":gamma,"task":task,"seeds":2}
            for k in ("baseline_success_pct","treated_success_pct","success_pp","zeta_abs_pct_change","delta_rms_pct_change",
                      "data_group_score_rms_pct_change","rank_change","clipped_target_delta_rms"):
                merged[k]=avg(es,k)
            bounds.append(merged)
    csvfile("primary_by_task.csv",bounds)
    desc=dict(archive_checkpoints=len(archived),fixed_q_endpoints=len(fixed),scored_branch_checkpoints=len(eps)//50,
              scheduled_branch_checkpoints=80,matched_20k_contrasts=len(final),expected_paired_20k=16,
              synthetic=load(OUTPUT/"synthetic/verification.json"))
    atomic(OUTPUT/"coverage.json",desc)
    print(json.dumps(desc))


if __name__=="__main__":
    main()
