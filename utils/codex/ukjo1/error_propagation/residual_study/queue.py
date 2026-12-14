"""Run the registered continuations, independent probes and CPU50 evaluations."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import ART, BASE_ROOT, GAMMA, ROOT, TASKS, atomic

PACKAGE = "utils.codex.ukjo1.error_propagation.residual_study."
METHODS = ("data1", "data4", "flow9_v", "direct9")
STOPS = (5000, 20000)


def jobs(stage):
    pairs = [(task, seed) for seed in (0, 1) for task in TASKS]
    if stage=="heldout_rollout":
        design=json.loads((BASE_ROOT/"holdout_registration.json").read_text())
        for first in design["blocks"]:
            for task,seed in pairs:
                for dose in design["corrections"]:
                    case=ART/"fixed_teacher"/f"{task}_s{seed}"/f"correct{int(100*dose)}"
                    args=["dose","evaluate",task,str(seed),str(dose),"--first-episode-seed",str(first)]
                    yield args,case/"rollout.json",case/"heldout_resets"/f"{first}.json"
        return
    if stage=="teacher_reference":
        assert GAMMA==.995
        for task,seed in pairs:
            yield ["diagnostics",task,str(seed),"--source","B"],None,ART/"diagnostics"/f"B_{task}_s{seed}"/"800000"/"metrics.json"
        return
    if stage=="calibrate":
        for task,seed in pairs:
            ref=ART/"diagnostics"/f"B_{task}_s{seed}"/"800000"/"metrics.json"
            yield ["calibrate",task,str(seed)],ref,ART/"fixed_teacher"/f"{task}_s{seed}"/"calibration"/"measured.json"
        return
    if stage in ("dose_train","dose_rollout"):
        for task,seed in pairs:
            base=ART/"fixed_teacher"/f"{task}_s{seed}"
            if stage=="dose_train":
                ref=ART/"diagnostics"/f"B_{task}_s{seed}"/"800000"/"metrics.json"
                yield ["dose","train",task,str(seed)], ref, base/"complete.json"
            else:
                for pct in ((0,50,100) if GAMMA==.999 else (0,100)):
                    run=base/f"correct{pct}"
                    yield ["dose","evaluate",task,str(seed),str(pct/100)], run/"trained.json", run/"rollout.json"
        return
    if GAMMA == .995:
        for task,seed in pairs:
            baseline = ART/"diagnostics"/f"A_{task}_s{seed}"/"800000"/"metrics.json"
            if stage == "probe":
                yield ["diagnostics", task, str(seed)], None, baseline
            for arm in METHODS[:2]:
                base = ART/"branches"/f"{arm}_{task}_s{seed}"
                if stage == "train":
                    yield ["branches",task,str(seed),arm], None, base/"complete.json"
                elif stage == "rollout":
                    yield ["assess","rollout",task,str(seed),arm,"20000"], base/"snapshot_20000.pkl", base/"rollout_20000.json"
                else:
                    yield ["assess","probe",task,str(seed),arm,"20000"], (base/"snapshot_20000.pkl",baseline), base/"probe_20000"/"metrics.json"
        return
    for task, seed in pairs:
        for arm, source in (("data1", "A"), ("flow9_v", "B")):
            base = ART / "fixed_q" / f"{source}_{task}_s{seed}"
            if stage == "train":
                yield ["branches", task, str(seed), arm, "--fixed"], None, base / "complete.json"
            if stage == "probe":
                yield ["assess", "fixed", task, str(seed), arm, "1024"], base / "snapshot_1024.pkl", base / "probe_1024" / "metrics.json"
    for group in (METHODS[:2], METHODS[2:]):
        for task, seed in pairs:
            for arm in group:
                base = ART / "branches" / f"{arm}_{task}_s{seed}"
                if stage == "train":
                    yield ["branches", task, str(seed), arm], None, base / "complete.json"
                else:
                    for stop in STOPS:
                        marker = base / (f"probe_{stop}/metrics.json" if stage == "probe" else f"rollout_{stop}.json")
                        yield ["assess", stage, task, str(seed), arm, str(stop)], base / f"snapshot_{stop}.pkl", marker


def run(stage, slots):
    logdir = ROOT / "jobs"
    logdir.mkdir(parents=True,exist_ok=True)
    with (logdir / f"{stage}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active, failures, attempted = {}, {}, {}
        specs = list(jobs(stage))
        while True:
            for slot, (p, args, done) in list(active.items()):
                if p.poll() is not None:
                    if p.returncode or not done.is_file():
                        failures[" ".join(args)] = p.returncode
                    del active[slot]
            waiting = [(args, marker) for args, dep, marker in specs if not marker.exists()
                       and (dep is None or all(p.is_file() for p in (dep if isinstance(dep,tuple) else (dep,))))
                       and not any(marker == x[2] for x in active.values())
                       and attempted.get(str(marker), 0) < 2]
            for slot in range(slots):
                if slot in active or not waiting:
                    continue
                args, marker = waiting.pop(0)
                base_env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                                TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1", PYTHONUNBUFFERED="1",
                                PYTHONHASHSEED="0", MUJOCO_GL="egl", XLA_PYTHON_CLIENT_PREALLOCATE="false")
                if stage in ("rollout","dose_rollout","heldout_rollout"):
                    base_env.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
                    cpu = (16 if GAMMA==.999 else 48) + slot * 4
                    if stage=="dose_rollout":
                        cpu=(80 if GAMMA==.999 else 0)+slot*4
                    if stage=="heldout_rollout":
                        cpu=(0 if GAMMA==.999 else 48)+slot*4
                    cores = range(cpu,cpu+4)
                else:
                    base_env.pop("JAX_PLATFORMS", None)
                    base_env.pop("JAX_PLATFORM_NAME", None)
                    base_env["CUDA_VISIBLE_DEVICES"] = str(slot % 2)
                    cpu = (slot * 2) if stage == "train" else 48 + slot * 2
                    if GAMMA==.995:
                        cpu = (64 if stage=="train" else 72) + slot * 2
                    if stage=="dose_train":
                        cpu=(76 if GAMMA==.999 else 0)+slot*2
                    if stage=="calibrate":
                        cpu=slot*2
                    if stage=="teacher_reference":
                        cpu=8+slot*2
                    cores = range(cpu,cpu+2)
                cmd = ["taskset", "-c", ",".join(map(str,cores)), sys.executable, "-u", "-m", PACKAGE+args[0], *args[1:]]
                with (logdir / ("_".join(args).replace("--","")+".log")).open("a") as stream:
                    p = subprocess.Popen(cmd, env=base_env, stdout=stream, stderr=subprocess.STDOUT)
                active[slot] = (p, args, marker)
                attempted[str(marker)] = attempted.get(str(marker),0) + 1
            complete = sum(marker.is_file() for _,_,marker in specs)
            atomic(logdir / f"{stage}_status.json",
                   dict(stage=stage,total=len(specs),complete=complete,active={s:[v[0].pid,*v[1]] for s,v in active.items()},
                        failures=failures,updated=time.time()))
            if complete == len(specs) and not active:
                return
            if not active and not waiting and any(c >= 2 and not Path(path).exists() for path,c in attempted.items()):
                raise RuntimeError(f"{stage} worker repeatedly failed; see job logs")
            time.sleep(4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","probe","rollout","dose_train","dose_rollout","calibrate","teacher_reference","heldout_rollout"))
    p.add_argument("slots",type=int)
    args = p.parse_args()
    run(args.stage,args.slots)
