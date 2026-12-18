"""Shared archived FEQ configuration and OGBench splits for the residual study."""
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np

from ..flow_iql_research.log_paths import DIAGNOSIS_ROOT

BASE_ROOT = (DIAGNOSIS_ROOT / 'feq_residual_intervention_20261212_v1').resolve()
GAMMA = float(os.environ.get("FEQ_RESIDUAL_DISCOUNT","0.999"))
ARCHIVES = {.999:"feq_learned_v_target_ablation_g0999_seed01_20261129_v1",
            .995:"feq_learned_v_target_ablation_g0995_seed01_20261201_v1"}
PARENT = BASE_ROOT.parent / ARCHIVES[GAMMA]
ROOT = BASE_ROOT if GAMMA == .999 else BASE_ROOT/"g995"
TASKS = {"hmm": "humanoidmaze-medium-navigate-singletask-v0", "scene": "scene-play-singletask-v0",
         "cube2": "cube-double-play-singletask-v0", "puzzle4": "puzzle-4x4-play-singletask-v0"}
ART = BASE_ROOT/"artifacts" if GAMMA == .999 else BASE_ROOT/"artifacts"/"g995"
DATA = BASE_ROOT/"artifacts"/"data"
FIELDS = ("observations", "actions", "next_observations", "rewards", "masks")


def atomic(path, value, kind="json"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial") as out:
        try:
            if kind == "json":
                out.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())
            elif kind == "npz":
                np.savez_compressed(out, **value)
            elif kind == "pickle":
                pickle.dump(value, out, protocol=pickle.HIGHEST_PROTOCOL)
            else:
                raise ValueError(kind)
        except BaseException:
            os.unlink(out.name)
            raise
    os.replace(out.name, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(task):
    import ogbench
    output = DATA / task
    if (output / "ready.json").is_file():
        return
    output.mkdir(parents=True, exist_ok=True)
    env, train, validation = ogbench.make_env_and_datasets(TASKS[task])
    env.close()
    for name, split in (("train", train), ("validation", validation)):
        for field in FIELDS:
            x = np.asarray(split[field], dtype=np.float32)
            if field == "actions":
                x = np.clip(x, -1 + 1e-5, 1 - 1e-5)
            np.save(output / f"{name}_{field}.npy", x)
    # Per-observation stratification for held-out action/score moments. No training outcome used.
    rng = np.random.RandomState(818319 + list(TASKS).index(task))
    valid = np.flatnonzero(np.asarray(validation["masks"]).reshape(-1) > 0)
    indices = rng.choice(valid, 256, replace=False)
    data_indices = rng.choice(len(validation["actions"]), min(8192,len(validation["actions"])), replace=False)
    obs = validation["observations"][data_indices].astype(np.float64)
    proj = ((obs - obs.mean(0)) / (obs.std(0) + 1e-5)) @ rng.normal(size=obs.shape[1])
    strata = np.empty(len(obs), dtype=np.int64)
    strata[np.argsort(proj)] = np.arange(len(obs)) * 16 // len(obs)
    atomic(output / "indices.npz",dict(next_indices=indices,data_indices=data_indices,strata=strata),"npz")
    atomic(output / "ready.json",dict(task=task,env=TASKS[task],train=len(train["actions"]),
           validation=len(validation["actions"]),validation_masked_out=int(len(validation["actions"])-len(valid))))


def split(task, name):
    return {f: np.load(DATA / task / f"{name}_{f}.npy", mmap_mode="r") for f in FIELDS}


def archive(task, seed, arm, step):
    run = PARENT / "runs" / f"{arm}_{task}_s{seed}"
    checkpoint = run / f"checkpoint_{step}.pkl"
    with checkpoint.open("rb") as stream:
        raw = pickle.load(stream)
    config = json.loads((run / "config.json").read_text())["identity"]
    assert raw["identity"] == config and raw["step"] == step and config["environment"] == TASKS[task]
    return raw, checkpoint, json.loads((run / "dataset.json").read_text())


def template(task, seed, raw, dims):
    from ..flow_iql_research import feq_learned_v_target_core_v1 as core
    if GAMMA == .995:
        from ..flow_iql_research import feq_learned_v_target_g995_core_v1 as core
    import jax.numpy as jnp
    ident = raw["identity"]
    cfg = core.config_for(TASKS[task], ident["recipe"])
    assert json.loads(json.dumps(cfg)) == ident["config"]
    return core.create(seed, jnp.zeros((1, dims["observation_dim"])), jnp.zeros((1, dims["action_dim"])),cfg,ident["recipe"])


if __name__ == "__main__":
    import sys
    prepare(sys.argv[1])
