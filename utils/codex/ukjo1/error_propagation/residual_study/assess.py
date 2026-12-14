"""Held-out diagnostics and original CPU rollout protocol for continuation snapshots."""
import argparse
import json
import pickle
from types import SimpleNamespace

from .common import ART, PARENT, TASKS, archive, atomic, sha, template
from .diagnostics import Probe
from ..flow_iql_research import feq_learned_v_target_core_v1 as core
from ..flow_iql_research.train_mean_empirical_backup_v1 import evaluate
from ..propagation_research.seeded_reset import prepare_seeded_action_space
import jax
import numpy as np


def rollout(model, params, task, seed, step, episodes, first_episode_seed=42):
    import ogbench
    assert jax.devices()[0].platform == 'cpu'
    policy = core.make_teacher_policy(model)
    payload = core.lean.policy_parameters(model.base)
    payload.update(base=params, q_updates=step)
    namespace = SimpleNamespace(agent=SimpleNamespace(network=SimpleNamespace(params=payload)))
    env = ogbench.make_env_and_datasets(TASKS[task],env_only=True)
    try:
        reset = prepare_seeded_action_space(env,first_episode_seed)
        result = evaluate(namespace,env,policy,step,episodes,seed=first_episode_seed)
    finally:
        env.close()
    result.update(task=task,training_seed=seed,reset=reset,
                  protocol="paired_cpu50_independent_seeded_episodes_frozen_flow" if episodes==50 else "archived_episode_reproduction")
    if first_episode_seed!=42:
        result["protocol"]="paired_disjoint_reset_holdout_frozen_flow"
    return result


def assess(stage,task,seed,arm,count):
    source = "B" if stage in ("fixed","parity") and arm == "flow9_v" else "A"
    raw, parent, dims = archive(task,seed,source,800000)
    model = template(task,seed,raw,dims)
    params = dict(raw["state"]["base"]["agent"]["network"]["params"])
    if stage == "parity":
        previous = json.loads((PARENT/"evaluations"/f"{source}_{task}_s{seed}"/"800000_lean.json").read_text())
        result = rollout(model,params,task,seed,800000,count)
        for k in ("episode_rewards","episode_successes","episode_lengths"):
            np.testing.assert_array_equal(result[k], previous[k][:count],err_msg=k)
        result.update(archive_sha256=sha(parent),aligned=True)
        result["source"]=source
        name=f"{task}_s{seed}.json" if source=="A" else f"B_{task}_s{seed}.json"
        atomic(ART/"parity"/name,result)
        return
    base = ART/"fixed_q"/f"{source}_{task}_s{seed}" if stage == "fixed" else ART/"branches"/f"{arm}_{task}_s{seed}"
    path = base/f"snapshot_{count}.pkl"
    with path.open("rb") as stream:
        snap = pickle.load(stream)
    assert sha(parent)==snap["meta"]["parent_sha256"]
    assert snap["meta"]["fixed_Q"] == (stage=="fixed")
    params.update(modules_critic=snap["q"], modules_target_critic=snap["target"], modules_value=snap["v"])
    meta = dict(parent_sha256=snap["meta"]["parent_sha256"],snapshot_sha256=sha(path),
                arm=arm,source=source,q_steps=snap["meta"]["q_steps"],v_steps=snap["meta"]["v_steps"])
    if stage == "rollout":
        result = rollout(model,params,task,seed,800000+count,50)
        result.update(meta)
        atomic(base/f"rollout_{count}.json",result)
    else:
        probe = Probe(task,seed,model)
        if source == "B":
            anchor = archive(task,seed,"A",800000)[0]["state"]["base"]["agent"]["network"]["params"]["modules_actor_flow"]
        else:
            anchor = params["modules_actor_flow"]
        same_flow = all(np.array_equal(a,b) for a,b in zip(jax.tree_util.tree_leaves(anchor),
                                                           jax.tree_util.tree_leaves(params["modules_actor_flow"])))
        probe.anchor(anchor)
        probe.measure(params,base/f"probe_{count}",direct=(arm=="direct9"),cache=same_flow,
                      meta={**meta,"frozen_flow_eq_A800k":same_flow})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("probe","fixed","rollout","parity"))
    ap.add_argument("task",choices=TASKS)
    ap.add_argument("seed",type=int)
    ap.add_argument("arm",choices=("data1","data4","flow9_v","direct9"))
    ap.add_argument("count",type=int)
    args=ap.parse_args()
    assess(args.stage,args.task,args.seed,args.arm,args.count)
