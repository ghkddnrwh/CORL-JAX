# Adapted from the FQL repository, commit e8cd16eb490332924dfa2492097219f181765933.
# Official IQL update + user-style offline experiment/checkpoint interface.
# See the MIT license at the end of this file.
import os

os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

import collections
import pickle
from functools import partial
import random
import re
import sys
import time
import uuid
import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

try:
    import scipy.linalg as scipy_linalg
    if not hasattr(scipy_linalg, "tril"):
        scipy_linalg.tril = np.tril
    if not hasattr(scipy_linalg, "triu"):
        scipy_linalg.triu = np.triu
except ImportError:
    pass

import distrax
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
import pyrallis
from flax import serialization
from flax.core import FrozenDict, freeze, unfreeze
from flax.core.frozen_dict import FrozenDict as DatasetFrozenDict
from tqdm.auto import trange

try:
    import gymnasium
    from gymnasium.spaces import Box
except ImportError:
    gymnasium = None
    Box = None

try:
    import ogbench
except ImportError:
    ogbench = None

try:
    import wandb
except ImportError:
    class _UnavailableWandb:
        run = None

        def init(self, *args, **kwargs):
            raise ImportError(
                "wandb is unavailable in this environment; run with --log_wandb False "
                "or install wandb."
            )

        def save(self, *args, **kwargs):
            return None

        def log(self, *args, **kwargs):
            return None

        def mark_preempting(self, *args, **kwargs):
            return None

    wandb = _UnavailableWandb()


d4rl = None

# Automatic training resume utilities shared by all offline-RL algorithms.
_PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "algorithms").is_dir()),
    None,
)
if _PROJECT_ROOT is None:
    raise ImportError("Place iql_jax_interface.py inside the existing project containing algorithms/uk_offline/common/checkpointing.py.")
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from algorithms.uk_offline.common.checkpointing import (
    DEFAULT_IDENTITY_IGNORED_FIELDS,
    TrainingCheckpointManager,
    best_eval_metric,
    find_eval_log,
    log_training_exceptions,
    upsert_eval_log,
)

ALGORITHM_NAME = "IQL"
ALGORITHM_FULL_NAME = "FQL-codepath Implicit Q-Learning with user-style experiment plumbing"


# -----------------------------------------------------------------------------
# Config / experiment plumbing
# -----------------------------------------------------------------------------

@dataclass
class TrainConfig:
    # Experiment.
    device: str = "gpu"
    env: str = "cube-double-play-singletask-v0"
    seed: int = 0
    eval_seed: int = 42

    # Schedule.
    max_timesteps: int = int(1e6)
    eval_freq: int = int(100000)
    n_episodes: int = 50

    # I/O and modes.
    checkpoints_path: Optional[str] = None
    load_model: str = ""
    mode: str = "train"  # Offline training only, matching the FQL interface.
    hyperparams_path: Optional[str] = "hyperparams/iql_jax.yml"
    use_hyperparams: bool = True
    dataset_name: Optional[str] = None

    # Dataset / env options from FQL main.py.
    batch_size: int = 256
    normalize_states: bool = False  # Kept for interface compatibility; FQL original does not use it.
    normalize_reward: bool = False  # Kept for interface compatibility; FQL original does not use it.
    action_clip_eps: Optional[float] = 1e-5
    frame_stack: Optional[int] = None
    p_aug: Optional[float] = None

    # Official FQL-repository IQL parameters.
    lr: Optional[float] = None
    actor_learning_rate: float = 3e-4  # Fallback alias for the shared Adam learning rate.
    critic_learning_rate: float = 3e-4  # Compatibility only; not a separate optimizer.
    hidden_dim: int = 512
    actor_n_hiddens: int = 4
    critic_n_hiddens: int = 4
    actor_hidden_dims: Optional[Tuple[int, ...]] = None
    value_hidden_dims: Optional[Tuple[int, ...]] = None
    layer_norm: Optional[bool] = None
    actor_layer_norm: Optional[bool] = None
    critic_ln: bool = True       # Alias for layer_norm.
    actor_ln: bool = False       # Alias for actor_layer_norm.
    discount: float = 0.99
    tau: float = 0.005
    num_critics: int = 2
    expectile: float = 0.9
    actor_loss: str = "awr"  # Official alternatives: awr, ddpgbc.
    alpha: float = 10.0     # AWR inverse temperature or DDPG+BC coefficient, NOT FQL alpha.
    const_std: bool = True  # Unit std; False learns a state-independent log_std.
    encoder: Optional[str] = None

    # Logging / saving.
    project: str = "ORL-SMOOTH"
    group: str = "IQL-JAX-FQL"
    name: str = "IQL-JAX-FQL"
    log_wandb: bool = True
    log_every: int = 5000
    save_best_model: bool = True
    eval_at_first_step: bool = True

    checkpoint_freq: int = int(25e3)
    save_final_model: bool = True
    wandb_entity: Optional[str] = None

    def __post_init__(self):
        normalize_config_aliases(self)
        refresh_algorithm_names(self)
        validate_config(self)


def normalize_config_aliases(config: TrainConfig) -> None:
    if config.dataset_name is not None:
        config.env = config.dataset_name
    if config.mode == "refit":
        config.mode = "actor_refit"
    if config.actor_hidden_dims is not None:
        config.actor_hidden_dims = tuple(config.actor_hidden_dims)
    if config.value_hidden_dims is not None:
        config.value_hidden_dims = tuple(config.value_hidden_dims)


def resolve_algorithm_defaults(config: TrainConfig) -> None:
    # Do this only after merging YAML and explicit CLI options. Otherwise the
    # derived defaults would mask hidden_dim, *_n_hiddens, *_ln and lr aliases.
    if config.actor_hidden_dims is None:
        config.actor_hidden_dims = (int(config.hidden_dim),) * int(config.actor_n_hiddens)
    if config.value_hidden_dims is None:
        config.value_hidden_dims = (int(config.hidden_dim),) * int(config.critic_n_hiddens)
    if config.layer_norm is None:
        config.layer_norm = bool(config.critic_ln)
    if config.actor_layer_norm is None:
        config.actor_layer_norm = bool(config.actor_ln)
    if config.lr is None:
        config.lr = float(config.actor_learning_rate)


def refresh_algorithm_names(config: TrainConfig) -> None:
    config.project = "ORL-SMOOTH"
    config.group = f"{ALGORITHM_NAME}-JAX-FQL"
    config.name = f"{ALGORITHM_NAME}-JAX-FQL-{config.env}"


def validate_config(config: TrainConfig) -> None:
    if config.mode != "train":
        raise NotImplementedError("IQL supports mode='train' only; actor_refit is not part of the official IQL implementation.")
    assert config.batch_size > 0
    assert config.eval_freq > 0
    assert config.n_episodes > 0
    assert config.max_timesteps >= 0
    assert config.log_every > 0
    assert config.checkpoint_freq > 0
    assert 0.0 <= config.discount <= 1.0
    assert 0.0 <= config.tau <= 1.0
    assert config.num_critics == 2, "Official IQL uses exactly two critics."
    assert 0.0 < config.expectile < 1.0
    assert config.actor_loss in ("awr", "ddpgbc")
    assert np.isfinite(config.alpha) and config.alpha >= 0.0
    lr = config.lr if config.lr is not None else config.actor_learning_rate
    assert np.isfinite(lr) and lr > 0.0
    for dims, count in ((config.actor_hidden_dims, config.actor_n_hiddens),
                        (config.value_hidden_dims, config.critic_n_hiddens)):
        if dims is None:
            assert config.hidden_dim > 0 and count > 0
        else:
            assert len(dims) > 0 and all(d > 0 for d in dims)
    assert config.frame_stack is None or config.frame_stack > 0
    assert config.p_aug is None or 0.0 <= config.p_aug <= 1.0
    assert config.action_clip_eps is None or 0.0 <= config.action_clip_eps < 1.0


def _finalize_hyperparams(config: TrainConfig) -> TrainConfig:
    normalize_config_aliases(config)
    resolve_algorithm_defaults(config)
    refresh_algorithm_names(config)
    validate_config(config)
    if config.actor_learning_rate != config.critic_learning_rate:
        print(
            "Warning: official IQL uses one shared Adam optimizer. "
            f"Using lr={config.lr}; critic_learning_rate={config.critic_learning_rate} is ignored."
        )
    if config.normalize_states or config.normalize_reward:
        print("Warning: normalization is not used in official IQL; normalize_states and normalize_reward are ignored.")
    return config


def _cli_overridden_fields(argv: Optional[List[str]] = None) -> set:
    argv = sys.argv[1:] if argv is None else argv
    overridden = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        key = token[2:].split("=", 1)[0].replace("-", "_")
        if key:
            overridden.add(key)
    return overridden


def _coerce_hparam_value(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return tuple(value)
    return value


def apply_env_hyperparams(config: TrainConfig) -> TrainConfig:
    normalize_config_aliases(config)
    if not config.use_hyperparams or config.hyperparams_path is None:
        return _finalize_hyperparams(config)

    hparam_path = Path(config.hyperparams_path)
    if not hparam_path.exists():
        raise FileNotFoundError(f"Hyperparameter file not found: {hparam_path}.")

    with open(hparam_path, "r") as f:
        all_hyperparams = yaml.safe_load(f) or {}

    if config.env not in all_hyperparams:
        print(
            f"No hyperparameters found for env '{config.env}' in {hparam_path}. "
            "Using dataclass/CLI values."
        )
        return _finalize_hyperparams(config)

    env_hyperparams = all_hyperparams[config.env] or {}
    cli_overrides = _cli_overridden_fields()
    aliases = {
        "dataset_name": "env",
        "env_name": "env",
        "offline_steps": "max_timesteps",
        "n_timesteps": "max_timesteps",
        "eval_interval": "eval_freq",
        "eval_episodes": "n_episodes",
        "learning_rate": "lr",
    }
    # Canonical keys and their fallback aliases must not mask explicit CLI values.
    cli_fields = {aliases.get(key, key) for key in cli_overrides}
    alias_groups = (
        {"lr", "actor_learning_rate"},
        {"layer_norm", "critic_ln"},
        {"actor_layer_norm", "actor_ln"},
    )
    config_fields = set(TrainConfig.__dataclass_fields__.keys())
    applied, skipped_unknown, skipped_cli = [], [], []
    applied_fields = set()

    for raw_key, raw_value in env_hyperparams.items():
        key = aliases.get(raw_key, raw_key)
        if key not in config_fields:
            skipped_unknown.append(raw_key)
            continue
        if key in applied_fields:
            continue
        alias_overridden = any(key in group and group & cli_fields for group in alias_groups)
        dims_overridden = (
            (key == "actor_hidden_dims" and bool(cli_fields & {"hidden_dim", "actor_n_hiddens"}))
            or (key == "value_hidden_dims" and bool(cli_fields & {"hidden_dim", "critic_n_hiddens"}))
        )
        if key in cli_fields or raw_key in cli_overrides or alias_overridden or dims_overridden:
            skipped_cli.append(raw_key)
            continue
        setattr(config, key, _coerce_hparam_value(raw_value))
        applied.append(f"{raw_key}->{key}" if raw_key != key else key)
        applied_fields.add(key)

    _finalize_hyperparams(config)

    if applied:
        print(f"Loaded hyperparameters for {config.env} from {hparam_path}: {', '.join(applied)}")
    if skipped_cli:
        print(f"Kept CLI overrides for: {', '.join(skipped_cli)}")
    if skipped_unknown:
        print(f"Ignored unknown hyperparameter keys for IQL: {', '.join(skipped_unknown)}")
    return config


def finalize_checkpoint_path(config: TrainConfig) -> TrainConfig:
    if config.checkpoints_path is not None:
        config.checkpoints_path = os.path.join(config.checkpoints_path, config.name, str(config.seed))
    return config


def select_jax_device(device: str):
    backend = device.lower()
    if backend == "cuda":
        backend = "gpu"
    try:
        dev = jax.devices(backend)[0]
    except Exception:
        print(f"Requested JAX backend '{device}' is not available. Falling back to default device.")
        dev = jax.devices()[0]
    print(f"Using JAX device: {dev}")
    return dev


def tree_to_device(tree, device):
    return jax.device_put(tree, device)


def set_seed(seed: int, env: Optional[Any] = None):
    if env is not None:
        try:
            env.reset(seed=seed)
        except TypeError:
            try:
                env.seed(seed)
            except Exception:
                pass
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(seed)
        if hasattr(env.observation_space, "seed"):
            env.observation_space.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    random.seed(seed)


def wandb_init(config: dict) -> None:
    run = wandb.init(
        config=config,
        project=config["project"],
        group=config["group"],
        name=config["name"],
        id=str(uuid.uuid4()),
    )
    if run is not None and hasattr(run, "log_code"):
        run.log_code(".")


def is_scalar_value(value: Any) -> bool:
    if isinstance(value, (int, float, bool, np.number)):
        return True
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return True
    return False


def to_python_scalar(value: Any) -> Union[int, float, bool]:
    if isinstance(value, np.ndarray):
        return value.item()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, jnp.ndarray) and value.ndim == 0:
        return float(value)
    return value


def save_logs_npz(logs: List[Dict[str, Any]], path: Union[str, Path]) -> None:
    if len(logs) == 0:
        return
    keys = logs[0].keys()
    data_to_save: Dict[str, np.ndarray] = {}
    for key in keys:
        values = [log.get(key, np.nan) for log in logs]
        try:
            data_to_save[key] = np.asarray(values)
        except ValueError:
            data_to_save[key] = np.asarray(values, dtype=object)
    np.savez(path, **data_to_save)


def save_and_upload_eval_logs(eval_logs, checkpoints_path, log_wandb):
    if checkpoints_path is None or len(eval_logs) == 0:
        return
    eval_logs_path = os.path.join(checkpoints_path, "eval_logs.npz")
    save_logs_npz(eval_logs, eval_logs_path)


def save_pickle(path: Union[str, Path], obj: Any) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Union[str, Path]) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


# -----------------------------------------------------------------------------
# Original FQL-repository dataset/env/evaluation utilities, adapted only for a single file
# -----------------------------------------------------------------------------

def get_size(data):
    sizes = jax.tree_util.tree_map(lambda arr: len(arr), data)
    return max(jax.tree_util.tree_leaves(sizes))


@partial(jax.jit, static_argnames=("padding",))
def random_crop(img, crop_from, padding):
    padded_img = jnp.pad(img, ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    return jax.lax.dynamic_slice(padded_img, crop_from, img.shape)


@partial(jax.jit, static_argnames=("padding",))
def batched_random_crop(imgs, crop_froms, padding):
    return jax.vmap(random_crop, (0, 0, None))(imgs, crop_froms, padding)


class Dataset(DatasetFrozenDict):
    @classmethod
    def create(cls, freeze_arrays=True, **fields):
        data = fields
        assert "observations" in data
        if freeze_arrays:
            jax.tree_util.tree_map(lambda arr: arr.setflags(write=False), data)
        return cls(data)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = get_size(self._dict)
        self.frame_stack = None
        self.p_aug = None
        self.return_next_actions = False
        self.terminal_locs = np.nonzero(self["terminals"] > 0)[0]
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])

    def get_random_idxs(self, num_idxs):
        return np.random.randint(self.size, size=num_idxs)

    def sample(self, batch_size: int, idxs=None):
        if idxs is None:
            idxs = self.get_random_idxs(batch_size)
        batch = self.get_subset(idxs)
        if self.frame_stack is not None:
            initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side="right") - 1]
            obs = []
            next_obs = []
            for i in reversed(range(self.frame_stack)):
                cur_idxs = np.maximum(idxs - i, initial_state_idxs)
                obs.append(jax.tree_util.tree_map(lambda arr: arr[cur_idxs], self["observations"]))
                if i != self.frame_stack - 1:
                    next_obs.append(jax.tree_util.tree_map(lambda arr: arr[cur_idxs], self["observations"]))
            next_obs.append(jax.tree_util.tree_map(lambda arr: arr[idxs], self["next_observations"]))
            batch["observations"] = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs, axis=-1), *obs)
            batch["next_observations"] = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs, axis=-1), *next_obs)
        if self.p_aug is not None:
            if np.random.rand() < self.p_aug:
                self.augment(batch, ["observations", "next_observations"])
        return batch

    def get_subset(self, idxs):
        result = jax.tree_util.tree_map(lambda arr: arr[idxs], self._dict)
        if self.return_next_actions:
            result["next_actions"] = self._dict["actions"][np.minimum(idxs + 1, self.size - 1)]
        return result

    def augment(self, batch, keys):
        padding = 3
        batch_size = len(batch[keys[0]])
        crop_froms = np.random.randint(0, 2 * padding + 1, (batch_size, 2))
        crop_froms = np.concatenate([crop_froms, np.zeros((batch_size, 1), dtype=np.int64)], axis=1)
        for key in keys:
            batch[key] = jax.tree_util.tree_map(
                lambda arr: np.array(batched_random_crop(arr, crop_froms, padding)) if len(arr.shape) == 4 else arr,
                batch[key],
            )


class EpisodeMonitor(gymnasium.Wrapper if gymnasium is not None else object):
    def __init__(self, env, filter_regexes=None):
        super().__init__(env)
        self._reset_stats()
        self.total_timesteps = 0
        self.filter_regexes = filter_regexes if filter_regexes is not None else []

    def _reset_stats(self):
        self.reward_sum = 0.0
        self.episode_length = 0
        self.start_time = time.time()

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        for filter_regex in self.filter_regexes:
            for key in list(info.keys()):
                if re.match(filter_regex, key) is not None:
                    del info[key]
        self.reward_sum += reward
        self.episode_length += 1
        self.total_timesteps += 1
        info["total"] = {"timesteps": self.total_timesteps}
        if terminated or truncated:
            info["episode"] = {}
            info["episode"]["final_reward"] = reward
            info["episode"]["return"] = self.reward_sum
            info["episode"]["length"] = self.episode_length
            info["episode"]["duration"] = time.time() - self.start_time
            if hasattr(self.unwrapped, "get_normalized_score"):
                info["episode"]["normalized_return"] = self.unwrapped.get_normalized_score(info["episode"]["return"]) * 100.0
        return observation, reward, terminated, truncated, info

    def reset(self, *args, **kwargs):
        self._reset_stats()
        return self.env.reset(*args, **kwargs)


class FrameStackWrapper(gymnasium.Wrapper if gymnasium is not None else object):
    def __init__(self, env, num_stack):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = collections.deque(maxlen=num_stack)
        low = np.concatenate([self.observation_space.low] * num_stack, axis=-1)
        high = np.concatenate([self.observation_space.high] * num_stack, axis=-1)
        self.observation_space = Box(low=low, high=high, dtype=self.observation_space.dtype)

    def get_observation(self):
        assert len(self.frames) == self.num_stack
        return np.concatenate(list(self.frames), axis=-1)

    def reset(self, **kwargs):
        ob, info = self.env.reset(**kwargs)
        for _ in range(self.num_stack):
            self.frames.append(ob)
        if "goal" in info:
            info["goal"] = np.concatenate([info["goal"]] * self.num_stack, axis=-1)
        return self.get_observation(), info

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(ob)
        return self.get_observation(), reward, terminated, truncated, info


def d4rl_make_env(env_name):
    global d4rl
    # Import D4RL before creating the environment so Gym IDs are registered.
    if d4rl is None:
        import d4rl as d4rl_module
        d4rl = d4rl_module
    if any(name in env_name for name in ("pen", "hammer", "relocate", "door")):
        import d4rl.hand_manipulation_suite  # noqa: F401
    env = gymnasium.make("GymV21Environment-v0", env_id=env_name)
    return EpisodeMonitor(env)


def d4rl_get_dataset(env, env_name):
    global d4rl
    if d4rl is None:
        import d4rl as d4rl_module
        d4rl = d4rl_module
    dataset = d4rl.qlearning_dataset(env)
    terminals = np.zeros_like(dataset["rewards"])
    masks = np.zeros_like(dataset["rewards"])
    rewards = dataset["rewards"].copy().astype(np.float32)
    if "antmaze" in env_name:
        for i in range(len(terminals) - 1):
            terminals[i] = float(np.linalg.norm(dataset["observations"][i + 1] - dataset["next_observations"][i]) > 1e-6)
            masks[i] = 1 - dataset["terminals"][i]
        rewards = rewards - 1.0
    else:
        for i in range(len(terminals) - 1):
            if np.linalg.norm(dataset["observations"][i + 1] - dataset["next_observations"][i]) > 1e-6 or dataset["terminals"][i] == 1.0:
                terminals[i] = 1
            else:
                terminals[i] = 0
            masks[i] = 1 - dataset["terminals"][i]
    masks[-1] = 1 - dataset["terminals"][-1]
    terminals[-1] = 1
    return Dataset.create(
        observations=dataset["observations"].astype(np.float32),
        actions=dataset["actions"].astype(np.float32),
        next_observations=dataset["next_observations"].astype(np.float32),
        terminals=terminals.astype(np.float32),
        rewards=rewards,
        masks=masks,
    )


def make_env_and_datasets(env_name, frame_stack=None, action_clip_eps=1e-5):
    if gymnasium is None:
        raise ImportError("gymnasium is required for environment creation.")
    if "singletask" in env_name:
        if ogbench is None:
            raise ImportError("OGBench environment requested, but ogbench is not installed.")
        env, train_dataset, val_dataset = ogbench.make_env_and_datasets(env_name)
        eval_env = ogbench.make_env_and_datasets(env_name, env_only=True)
        env = EpisodeMonitor(env, filter_regexes=[".*privileged.*", ".*proprio.*"])
        eval_env = EpisodeMonitor(eval_env, filter_regexes=[".*privileged.*", ".*proprio.*"])
        train_dataset = Dataset.create(**train_dataset)
        val_dataset = Dataset.create(**val_dataset)
    elif "antmaze" in env_name and ("diverse" in env_name or "play" in env_name or "umaze" in env_name):
        env = d4rl_make_env(env_name)
        eval_env = d4rl_make_env(env_name)
        train_dataset = d4rl_get_dataset(env, env_name)
        val_dataset = None
    elif "pen" in env_name or "hammer" in env_name or "relocate" in env_name or "door" in env_name:
        env = d4rl_make_env(env_name)
        eval_env = d4rl_make_env(env_name)
        train_dataset = d4rl_get_dataset(env, env_name)
        val_dataset = None
    else:
        raise ValueError(f"Unsupported environment: {env_name}")

    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)
        eval_env = FrameStackWrapper(eval_env, frame_stack)

    env.reset()
    eval_env.reset()

    if action_clip_eps is not None:
        train_dataset = train_dataset.copy(
            add_or_replace=dict(actions=np.clip(train_dataset["actions"], -1 + action_clip_eps, 1 - action_clip_eps))
        )
        if val_dataset is not None:
            val_dataset = val_dataset.copy(
                add_or_replace=dict(actions=np.clip(val_dataset["actions"], -1 + action_clip_eps, 1 - action_clip_eps))
            )
    return env, eval_env, train_dataset, val_dataset


def flatten(d, parent_key="", sep="."):
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if hasattr(v, "items"):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def add_to(dict_of_lists, single_dict):
    for k, v in single_dict.items():
        dict_of_lists[k].append(v)


def supply_rng(f, rng=jax.random.PRNGKey(0)):
    def wrapped(*args, **kwargs):
        nonlocal rng
        rng, key = jax.random.split(rng)
        return f(*args, seed=key, **kwargs)
    return wrapped


def evaluate(agent, env, num_eval_episodes=50, eval_temperature=0, seed=0):
    actor_fn = supply_rng(agent.sample_actions, rng=jax.random.PRNGKey(seed))
    stats = collections.defaultdict(list)
    returns = []
    successes = []
    for _ in trange(num_eval_episodes, desc="Eval", leave=False):
        observation, info = env.reset()
        done = False
        while not done:
            action = actor_fn(observations=observation, temperature=eval_temperature)
            action = np.array(action)
            action = np.clip(action, -1, 1)
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            observation = next_observation
        flat_info = flatten(info)
        add_to(stats, flat_info)
        if "episode.return" in flat_info:
            returns.append(flat_info["episode.return"])
        if "success" in flat_info:
            successes.append(flat_info["success"])
        elif "episode.success" in flat_info:
            successes.append(flat_info["episode.success"])
    averaged = {k: float(np.mean(v)) for k, v in stats.items()}
    return_array = np.asarray(returns, dtype=np.float32)
    success_array = np.asarray(successes, dtype=np.float32)
    return averaged, return_array, success_array


# -----------------------------------------------------------------------------
# Official FQL-repository IQL network / TrainState / agent
# -----------------------------------------------------------------------------

def nonpytree_field():
    return flax.struct.field(pytree_node=False)


class ModuleDict(nn.Module):
    modules: Dict[str, nn.Module]

    @nn.compact
    def __call__(self, *args, name=None, **kwargs):
        if name is None:
            if kwargs.keys() != self.modules.keys():
                raise ValueError(
                    f"When name is not specified, kwargs must contain arguments for each module. "
                    f"Got {kwargs.keys()} but module keys are {self.modules.keys()}"
                )
            out = {}
            for key, value in kwargs.items():
                if isinstance(value, Mapping):
                    out[key] = self.modules[key](**value)
                elif isinstance(value, Sequence):
                    out[key] = self.modules[key](*value)
                else:
                    out[key] = self.modules[key](value)
            return out
        return self.modules[name](*args, **kwargs)


class IQLTrainState(flax.struct.PyTreeNode):
    step: int
    apply_fn: Any = flax.struct.field(pytree_node=False)
    model_def: Any = flax.struct.field(pytree_node=False)
    params: Any
    tx: Any = flax.struct.field(pytree_node=False)
    opt_state: Any

    @classmethod
    def create(cls, model_def, params, tx=None, **kwargs):
        opt_state = tx.init(params) if tx is not None else None
        return cls(step=1, apply_fn=model_def.apply, model_def=model_def, params=params, tx=tx, opt_state=opt_state, **kwargs)

    def __call__(self, *args, params=None, method=None, **kwargs):
        if params is None:
            params = self.params
        variables = {"params": params}
        method_name = getattr(self.model_def, method) if method is not None else None
        return self.apply_fn(variables, *args, method=method_name, **kwargs)

    def select(self, name):
        return partial(self, name=name)

    def apply_gradients(self, grads, **kwargs):
        updates, new_opt_state = self.tx.update(grads, self.opt_state, self.params)
        new_params = optax.apply_updates(self.params, updates)
        return self.replace(step=self.step + 1, params=new_params, opt_state=new_opt_state, **kwargs)

    def apply_loss_fn(self, loss_fn):
        # The original FQL-repository TrainState logs gradient statistics, but those stats make JIT compilation heavy.
        # Removing them does not change the optimization update.
        grads, info = jax.grad(loss_fn, has_aux=True)(self.params)
        return self.apply_gradients(grads=grads), info


def default_init(scale=1.0):
    return nn.initializers.variance_scaling(scale, "fan_avg", "uniform")


def ensemblize(cls, num_qs, in_axes=None, out_axes=0, **kwargs):
    return nn.vmap(
        cls,
        variable_axes={"params": 0, "intermediates": 0},
        split_rngs={"params": True},
        in_axes=in_axes,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )


class Identity(nn.Module):
    def __call__(self, x):
        return x


class MLP(nn.Module):
    hidden_dims: Sequence[int]
    activations: Any = nn.gelu
    activate_final: bool = False
    kernel_init: Any = default_init()
    layer_norm: bool = False

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activations(x)
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
            if i == len(self.hidden_dims) - 2:
                self.sow("intermediates", "feature", x)
        return x


class TransformedWithMode(distrax.Transformed):
    def mode(self):
        return self.bijector.forward(self.distribution.mode())


class Actor(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    log_std_min: Optional[float] = -5
    log_std_max: Optional[float] = 2
    tanh_squash: bool = False
    state_dependent_std: bool = False
    const_std: bool = True
    final_fc_init_scale: float = 1e-2
    encoder: nn.Module = None

    def setup(self):
        self.actor_net = MLP(self.hidden_dims, activate_final=True, layer_norm=self.layer_norm)
        self.mean_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        if self.state_dependent_std:
            self.log_std_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        else:
            if not self.const_std:
                self.log_stds = self.param("log_stds", nn.initializers.zeros, (self.action_dim,))

    def __call__(self, observations, temperature=1.0):
        if self.encoder is not None:
            inputs = self.encoder(observations)
        else:
            inputs = observations
        outputs = self.actor_net(inputs)

        means = self.mean_net(outputs)
        if self.state_dependent_std:
            log_stds = self.log_std_net(outputs)
        else:
            if self.const_std:
                log_stds = jnp.zeros_like(means)
            else:
                log_stds = self.log_stds

        log_stds = jnp.clip(log_stds, self.log_std_min, self.log_std_max)
        distribution = distrax.MultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds) * temperature)
        if self.tanh_squash:
            distribution = TransformedWithMode(distribution, distrax.Block(distrax.Tanh(), ndims=1))
        return distribution


class Value(nn.Module):
    hidden_dims: Sequence[int]
    layer_norm: bool = True
    num_ensembles: int = 2
    encoder: nn.Module = None

    def setup(self):
        mlp_class = MLP
        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        self.value_net = mlp_class((*self.hidden_dims, 1), activate_final=False, layer_norm=self.layer_norm)

    def __call__(self, observations, actions=None):
        if self.encoder is not None:
            inputs = [self.encoder(observations)]
        else:
            inputs = [observations]
        if actions is not None:
            inputs.append(actions)
        inputs = jnp.concatenate(inputs, axis=-1)
        return self.value_net(inputs).squeeze(-1)


class ResnetStack(nn.Module):
    num_features: int
    num_blocks: int
    max_pooling: bool = True

    @nn.compact
    def __call__(self, x):
        initializer = nn.initializers.xavier_uniform()
        conv_out = nn.Conv(
            features=self.num_features,
            kernel_size=(3, 3),
            strides=1,
            kernel_init=initializer,
            padding="SAME",
        )(x)
        if self.max_pooling:
            conv_out = nn.max_pool(conv_out, window_shape=(3, 3), padding="SAME", strides=(2, 2))
        for _ in range(self.num_blocks):
            block_input = conv_out
            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(features=self.num_features, kernel_size=(3, 3), strides=1, padding="SAME", kernel_init=initializer)(conv_out)
            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(features=self.num_features, kernel_size=(3, 3), strides=1, padding="SAME", kernel_init=initializer)(conv_out)
            conv_out += block_input
        return conv_out


class ImpalaEncoder(nn.Module):
    width: int = 1
    stack_sizes: tuple = (16, 32, 32)
    num_blocks: int = 2
    dropout_rate: Optional[float] = None
    mlp_hidden_dims: Sequence[int] = (512,)
    layer_norm: bool = False

    def setup(self):
        self.stack_blocks = [
            ResnetStack(num_features=self.stack_sizes[i] * self.width, num_blocks=self.num_blocks)
            for i in range(len(self.stack_sizes))
        ]
        if self.dropout_rate is not None:
            self.dropout = nn.Dropout(rate=self.dropout_rate)

    @nn.compact
    def __call__(self, x, train=True, cond_var=None):
        x = x.astype(jnp.float32) / 255.0
        conv_out = x
        for idx in range(len(self.stack_blocks)):
            conv_out = self.stack_blocks[idx](conv_out)
            if self.dropout_rate is not None:
                conv_out = self.dropout(conv_out, deterministic=not train)
        conv_out = nn.relu(conv_out)
        if self.layer_norm:
            conv_out = nn.LayerNorm()(conv_out)
        out = conv_out.reshape((*x.shape[:-3], -1))
        return MLP(self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(out)


encoder_modules = {
    "impala": ImpalaEncoder,
    "impala_debug": partial(ImpalaEncoder, num_blocks=1, stack_sizes=(4, 4)),
    "impala_small": partial(ImpalaEncoder, num_blocks=1),
    "impala_large": partial(ImpalaEncoder, stack_sizes=(64, 128, 128), mlp_hidden_dims=(1024,)),
}


class IQLAgent(flax.struct.PyTreeNode):
    """Implicit Q-learning (IQL) agent."""

    rng: Any
    network: Any
    config: Any = flax.struct.field(pytree_node=False)

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)

    def value_loss(self, batch, grad_params):
        """Compute the IQL value loss."""
        # Stored target Q parameters are fixed with respect to grad_params.
        q1, q2 = self.network.select('target_critic')(batch['observations'], actions=batch['actions'])
        q = jnp.minimum(q1, q2)
        v = self.network.select('value')(batch['observations'], params=grad_params)
        value_loss = self.expectile_loss(q - v, q - v, self.config['expectile']).mean()

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
        }

    def critic_loss(self, batch, grad_params):
        """Compute the IQL critic loss."""
        next_v = self.network.select('value')(batch['next_observations'])
        q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v

        q1, q2 = self.network.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
        # Sum the two critic errors, then average over the batch (not over critics).
        critic_loss = ((q1 - q) ** 2 + (q2 - q) ** 2).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def actor_loss(self, batch, grad_params, rng=None):
        """Compute the actor loss (AWR or DDPG+BC)."""
        if self.config['actor_loss'] == 'awr':
            # AWR uses the online critic, not the target critic, as in official IQL.
            v = self.network.select('value')(batch['observations'])
            q1, q2 = self.network.select('critic')(batch['observations'], actions=batch['actions'])
            q = jnp.minimum(q1, q2)
            adv = q - v

            exp_a = jnp.exp(adv * self.config['alpha'])
            exp_a = jnp.minimum(exp_a, 100.0)

            dist = self.network.select('actor')(batch['observations'], params=grad_params)
            log_prob = dist.log_prob(batch['actions'])

            actor_loss = -(exp_a * log_prob).mean()

            actor_info = {
                'actor_loss': actor_loss,
                'adv': adv.mean(),
                'bc_log_prob': log_prob.mean(),
                'mse': jnp.mean((dist.mode() - batch['actions']) ** 2),
                'std': jnp.mean(dist.scale_diag),
            }

            return actor_loss, actor_info
        elif self.config['actor_loss'] == 'ddpgbc':
            # DDPG+BC loss.
            dist = self.network.select('actor')(batch['observations'], params=grad_params)
            if self.config['const_std']:
                q_actions = jnp.clip(dist.mode(), -1, 1)
            else:
                q_actions = jnp.clip(dist.sample(seed=rng), -1, 1)
            q1, q2 = self.network.select('critic')(batch['observations'], actions=q_actions)
            q = jnp.minimum(q1, q2)

            # Normalize Q values by the absolute mean to make the loss scale invariant.
            q_loss = -q.mean() / jax.lax.stop_gradient(jnp.abs(q).mean())
            log_prob = dist.log_prob(batch['actions'])

            bc_loss = -(self.config['alpha'] * log_prob).mean()

            actor_loss = q_loss + bc_loss

            return actor_loss, {
                'actor_loss': actor_loss,
                'q_loss': q_loss,
                'bc_loss': bc_loss,
                'q_mean': q.mean(),
                'q_abs_mean': jnp.abs(q).mean(),
                'bc_log_prob': log_prob.mean(),
                'mse': jnp.mean((dist.mode() - batch['actions']) ** 2),
                'std': jnp.mean(dist.scale_diag),
            }
        else:
            raise ValueError(f'Unsupported actor loss: {self.config["actor_loss"]}')

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v

        critic_loss, critic_info = self.critic_loss(batch, grad_params)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        rng, actor_rng = jax.random.split(rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = value_loss + critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Polyak update using PRE-Adam parameters, exactly as official IQL.

        Do not switch these sources to network.params: that would change the
        original FQL-repository IQL algorithm by one optimizer step.
        """
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        params = unfreeze(network.params)
        params[f'modules_target_{module_name}'] = new_target_params
        return network.replace(params=freeze(params))

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        new_network = self.target_update(new_network, 'critic')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor."""
        dist = self.network.select('actor')(observations, temperature=temperature)
        actions = dist.sample(seed=seed)
        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['value'] = encoder_module()
            encoders['critic'] = encoder_module()
            encoders['actor'] = encoder_module()

        # Define networks.
        value_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=1,
            encoder=encoders.get('value'),
        )
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            encoder=encoders.get('critic'),
        )
        # Official Actor defaults: unsquashed Gaussian, final_fc_init_scale=1e-2.
        actor_def = Actor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            state_dependent_std=False,
            const_std=config['const_std'],
            encoder=encoders.get('actor'),
        )

        network_info = dict(
            value=(value_def, (ex_observations,)),
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            actor=(actor_def, (ex_observations,)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        params = unfreeze(network_def.init(init_rng, **network_args)['params'])
        params['modules_target_critic'] = copy.deepcopy(params['modules_critic'])
        # Adam starts with zero moments, so copying the target before creating
        # the optimizer state is equivalent to the original initialization.
        network = IQLTrainState.create(network_def, freeze(params), tx=network_tx)

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))



# -----------------------------------------------------------------------------
# Checkpointing
# -----------------------------------------------------------------------------

def config_to_agent_config(config: TrainConfig) -> Dict[str, Any]:
    # Also usable with an unmerged TrainConfig in unit tests or external runners.
    actor_dims = config.actor_hidden_dims or (config.hidden_dim,) * config.actor_n_hiddens
    value_dims = config.value_hidden_dims or (config.hidden_dim,) * config.critic_n_hiddens
    return dict(
        agent_name="iql",
        lr=float(config.lr if config.lr is not None else config.actor_learning_rate),
        batch_size=int(config.batch_size),
        actor_hidden_dims=tuple(actor_dims),
        value_hidden_dims=tuple(value_dims),
        layer_norm=bool(config.layer_norm if config.layer_norm is not None else config.critic_ln),
        actor_layer_norm=bool(config.actor_layer_norm if config.actor_layer_norm is not None else config.actor_ln),
        discount=float(config.discount),
        tau=float(config.tau),
        expectile=float(config.expectile),
        actor_loss=config.actor_loss,
        alpha=float(config.alpha),
        const_std=bool(config.const_std),
        encoder=config.encoder,
    )


def make_checkpoint_payload(agent: IQLAgent, config: TrainConfig) -> Dict[str, Any]:
    return {
        "agent": serialization.to_state_dict(agent),
        "config": asdict(config),
    }


def save_checkpoint(checkpoint_path, agent: IQLAgent, config: TrainConfig, log_wandb: bool) -> None:
    save_pickle(checkpoint_path, make_checkpoint_payload(agent=agent, config=config))
    if log_wandb and wandb.run is not None:
        wandb.save(str(checkpoint_path), policy="now")


def load_checkpoint(agent: IQLAgent, checkpoint_path: Union[str, Path]) -> IQLAgent:
    checkpoint = load_pickle(checkpoint_path)
    state = checkpoint["agent"] if isinstance(checkpoint, dict) and "agent" in checkpoint else checkpoint
    return serialization.from_state_dict(agent, state)


def resolve_checkpoint_path(load_model: Union[str, Path], run_name: Optional[str] = None, seed: Optional[int] = None) -> Tuple[Path, Path]:
    load_path = Path(load_model)
    if load_path.is_file():
        return load_path.parent, load_path
    if not load_path.exists():
        raise FileNotFoundError(f"load_model path does not exist: {load_path}")
    for filename in ("checkpoint.pkl", "best_checkpoint.pkl"):
        direct = load_path / filename
        if direct.exists():
            return direct.parent, direct
    if run_name is not None and seed is not None:
        for filename in ("checkpoint.pkl", "best_checkpoint.pkl"):
            exact = load_path / run_name / str(seed) / filename
            if exact.exists():
                return exact.parent, exact
    candidates = []
    candidates.extend(sorted(load_path.glob("*/checkpoint.pkl")))
    candidates.extend(sorted(load_path.glob("*/best_checkpoint.pkl")))
    candidates.extend(sorted(load_path.glob("*/*/checkpoint.pkl")))
    candidates.extend(sorted(load_path.glob("*/*/best_checkpoint.pkl")))
    candidates = [c.resolve() for c in candidates if c.exists()]
    if len(candidates) == 0:
        raise FileNotFoundError(f"checkpoint file not found under: {load_path}")
    if len(candidates) > 1:
        found = "\n".join(str(c) for c in candidates)
        raise FileNotFoundError(f"Multiple checkpoint files found under {load_path}. Please provide a specific path.\n{found}")
    return candidates[0].parent, candidates[0]


# -----------------------------------------------------------------------------
# Main train entry
# -----------------------------------------------------------------------------

def _train_impl(config: TrainConfig):
    normalize_config_aliases(config)
    config = apply_env_hyperparams(config)
    config = finalize_checkpoint_path(config)

    checkpoint_manager = None
    checkpoint_preparation = None
    if config.checkpoints_path is not None and (config.mode == "train"):
        current_config_dict = asdict(config)
        checkpoint_manager = TrainingCheckpointManager(
            run_dir=config.checkpoints_path,
            current_config=current_config_dict,
            default_config=asdict(TrainConfig()),
            max_timesteps=int(config.max_timesteps),
            checkpoint_type="iql_jax_training_progress",
            identity_ignored_fields=DEFAULT_IDENTITY_IGNORED_FIELDS,
            checkpoint_version=2,
            accepted_checkpoint_versions=(1, 2),
            wandb_enabled=bool(config.log_wandb),
            wandb_entity=getattr(config, "wandb_entity", None),
            wandb_project=config.project,
            final_checkpoint_name="checkpoint.pkl",
        )
        checkpoint_preparation = checkpoint_manager.prepare()
        print(checkpoint_preparation.message)
        if checkpoint_preparation.is_completed:
            return

    jax_device = select_jax_device(config.device)
    env, eval_env, train_dataset, val_dataset = make_env_and_datasets(
        config.env,
        frame_stack=config.frame_stack,
        action_clip_eps=config.action_clip_eps,
    )

    # Pure offline training: use the same Dataset.sample as the official replay
    # buffer, without allocating unused capacity (important for visual datasets).
    train_dataset = Dataset.create(**train_dataset)
    replay_buffer = train_dataset
    for dataset in [train_dataset, val_dataset]:
        if dataset is not None:
            dataset.p_aug = config.p_aug
            dataset.frame_stack = config.frame_stack
            dataset.return_next_actions = False

    set_seed(config.seed, eval_env)


    print("---------------------------------------")
    print(f"Training {ALGORITHM_NAME}-JAX-FQL, Env: {config.env}, Seed: {config.seed}")
    print("---------------------------------------")

    random.seed(config.seed)
    np.random.seed(config.seed)
    example_batch = replay_buffer.sample(1)
    agent_config = config_to_agent_config(config)
    agent = IQLAgent.create(
        config.seed,
        example_batch["observations"],
        example_batch["actions"],
        agent_config,
    )
    agent = tree_to_device(agent, jax_device)

    if config.load_model != "":
        _, checkpoint_path = resolve_checkpoint_path(config.load_model, run_name=config.name, seed=config.seed)
        print(f"Loading checkpoint from: {checkpoint_path}")
        agent = load_checkpoint(agent, checkpoint_path)
        agent = tree_to_device(agent, jax_device)

    training_timestep = 0

    def _progress_state():
        payload = make_checkpoint_payload(agent=agent, config=config)
        payload["_training_timestep"] = int(training_timestep)
        payload["_numpy_rng_state"] = np.random.get_state()
        payload["_python_rng_state"] = random.getstate()
        return payload

    def _final_state():
        return make_checkpoint_payload(agent=agent, config=config)

    def _load_progress_state(payload):
        nonlocal agent, training_timestep
        raw_agent = payload["agent"] if isinstance(payload, dict) and "agent" in payload else payload
        agent = serialization.from_state_dict(agent, raw_agent)
        agent = tree_to_device(agent, jax_device)
        training_timestep = int(payload.get("_training_timestep", 0)) if isinstance(payload, dict) else 0
        if isinstance(payload, dict):
            if "_numpy_rng_state" in payload:
                np.random.set_state(payload["_numpy_rng_state"])
            if "_python_rng_state" in payload:
                random.setstate(payload["_python_rng_state"])

    def _training_timestep():
        return int(training_timestep)

    start_timestep = _training_timestep()
    eval_logs: List[Dict[str, Any]] = []
    if checkpoint_manager is not None:
        if checkpoint_preparation.is_resuming:
            start_timestep, eval_logs, _ = checkpoint_manager.restore(
                load_trainer_state=_load_progress_state,
                get_restored_timestep=_training_timestep,
            )
            print(f"Restored training at timestep {start_timestep}.")
        else:
            start_timestep = _training_timestep()
            checkpoint_manager.save_progress(
                timestep=start_timestep,
                trainer_state=_progress_state(),
                eval_logs=eval_logs,
                status="running",
            )

    if config.log_wandb:
        if checkpoint_manager is not None:
            if not checkpoint_manager.initialize_wandb_with_fallback(
                wandb_module=wandb,
                config=asdict(config),
                code_root=_PROJECT_ROOT,
            ):
                config.log_wandb = False
        else:
            try:
                wandb_init(asdict(config))
            except Exception as exc:
                print(f"Warning: W&B initialization failed: {exc}")
                print("Continuing local training with W&B disabled.")
                config.log_wandb = False


    def _wandb_log(metrics, step):
        if not config.log_wandb:
            return
        if checkpoint_manager is not None:
            checkpoint_manager.log_wandb(metrics, int(step))
        else:
            wandb.log(metrics, step=int(step))


    best_eval_metric_mean = best_eval_metric(eval_logs)
    last_update_info: Dict[str, Any] = {}
    first_time = time.time()
    last_time = time.time()

    def _evaluation_required(step):
        step = int(step)
        return (
            (config.eval_at_first_step and step == 1)
            or step % int(config.eval_freq) == 0
            or step == int(config.max_timesteps)
        )

    try:
        for i in trange(start_timestep + 1, int(config.max_timesteps) + 1, desc=f"{ALGORITHM_NAME}-FQL Training"):
            batch = replay_buffer.sample(int(config.batch_size))
            agent, update_info = agent.update(batch)
            training_timestep = int(i)
            last_update_info = {k: float(jax.device_get(v)) for k, v in update_info.items()}
    
            if i % int(config.log_every) == 0:
                train_metrics = {f"training/{k}": v for k, v in last_update_info.items()}
                if val_dataset is not None:
                    val_batch = val_dataset.sample(int(config.batch_size))
                    _, val_info = agent.total_loss(val_batch, grad_params=None)
                    val_info = {k: float(jax.device_get(v)) for k, v in val_info.items()}
                    train_metrics.update({f"validation/{k}": v for k, v in val_info.items()})
                train_metrics["time/epoch_time"] = (time.time() - last_time) / int(config.log_every)
                train_metrics["time/total_time"] = time.time() - first_time
                last_time = time.time()
                _wandb_log(train_metrics, i)
    
            should_eval = (
                (config.eval_at_first_step and i == 1)
                or i % int(config.eval_freq) == 0
                or i == int(config.max_timesteps)
            )
            if should_eval:
                print(f"Time steps: {i}")
                eval_info, eval_returns, eval_successes = evaluate(
                    agent=agent,
                    env=eval_env,
                    num_eval_episodes=int(config.n_episodes),
                    eval_temperature=0,
                    seed=int(config.eval_seed),
                )
                eval_log: Dict[str, Any] = {"timestep": int(i)}
                for k, v in eval_info.items():
                    eval_log[f"eval/{k}"] = float(v)
                if eval_returns.size > 0:
                    eval_log["eval/reward_mean"] = float(np.mean(eval_returns))
                    eval_log["eval/reward_std"] = float(np.std(eval_returns))
                else:
                    eval_log["eval/reward_mean"] = float(eval_info.get("episode.return", np.nan))
                    eval_log["eval/reward_std"] = np.nan
                if "episode.normalized_return" in eval_info:
                    eval_log["eval/d4rl_normalized_score_mean"] = float(eval_info["episode.normalized_return"])
                    eval_log["eval/d4rl_normalized_score_std"] = np.nan
                else:
                    eval_log["eval/d4rl_normalized_score_mean"] = np.nan
                    eval_log["eval/d4rl_normalized_score_std"] = np.nan
                if eval_successes.size > 0:
                    eval_log["eval/success_rate"] = float(np.mean(eval_successes))
                    eval_log["eval/success_std"] = float(np.std(eval_successes))
                else:
                    eval_log["eval/success_rate"] = float(eval_info.get("success", np.nan))
                    eval_log["eval/success_std"] = np.nan
    
                upsert_eval_log(eval_logs, eval_log)
                print(
                    f"Evaluation over {config.n_episodes} episodes: "
                    f"reward={eval_log['eval/reward_mean']:.3f} ± {eval_log['eval/reward_std']:.3f}, "
                    f"d4rl_normalized={eval_log['eval/d4rl_normalized_score_mean']:.3f}, "
                    f"success_rate={eval_log['eval/success_rate']:.3f} ± {eval_log['eval/success_std']:.3f}"
                )
    
                if config.log_wandb:
                    wandb_eval_log = {
                        key: to_python_scalar(value)
                        for key, value in eval_log.items()
                        if is_scalar_value(value)
                    }
                    _wandb_log(wandb_eval_log, i)
    
                save_and_upload_eval_logs(eval_logs, config.checkpoints_path, config.log_wandb)
    
                if config.checkpoints_path is not None and config.save_best_model:
                    metric = eval_log["eval/success_rate"]
                    if not np.isfinite(metric):
                        metric = eval_log["eval/d4rl_normalized_score_mean"]
                    if not np.isfinite(metric):
                        metric = eval_log["eval/reward_mean"]
                    if np.isfinite(metric) and metric > best_eval_metric_mean:
                        best_eval_metric_mean = metric
                        save_checkpoint(
                            os.path.join(config.checkpoints_path, "best_checkpoint.pkl"),
                            agent=agent,
                            config=config,
                            log_wandb=config.log_wandb,
                        )
    
            current_timestep = _training_timestep()
            if (
                checkpoint_manager is not None
                and current_timestep % int(config.checkpoint_freq) == 0
            ):
                checkpoint_manager.save_progress(
                    timestep=current_timestep,
                    trainer_state=_progress_state(),
                    eval_logs=eval_logs,
                    status="running",
                )
    except BaseException:
        if checkpoint_manager is not None:
            interrupted_timestep = _training_timestep()
            evaluation_complete = (
                not _evaluation_required(interrupted_timestep)
                or find_eval_log(eval_logs, interrupted_timestep) is not None
            )
            if evaluation_complete:
                checkpoint_manager.save_progress(
                    timestep=interrupted_timestep,
                    trainer_state=_progress_state(),
                    eval_logs=eval_logs,
                    status="interrupted",
                )
                print(f"Saved interrupted checkpoint at timestep {interrupted_timestep}.")
            else:
                print(
                    "Evaluation was interrupted before its result was committed; "
                    "retaining the previous safe checkpoint so evaluation cannot be skipped."
                )
        raise
    final_timestep = _training_timestep()
    if checkpoint_manager is not None:
        final_path = checkpoint_manager.complete(
            timestep=final_timestep,
            final_state=_final_state(),
            save_final_model=bool(config.save_final_model),
            eval_logs=eval_logs,
        )
        if final_path is not None:
            print("---------------------------------------")
            print(f"Saved final checkpoint to: {final_path}")
            print("---------------------------------------")



@pyrallis.wrap()
@log_training_exceptions
def train(config: TrainConfig):
    exit_code = 0
    try:
        return _train_impl(config)
    except BaseException:
        exit_code = 1
        raise
    finally:
        if getattr(wandb, "run", None) is not None:
            wandb.finish(exit_code=exit_code)


if __name__ == "__main__":
    train()

# Original FQL source license:
# The MIT License (MIT)
#
# Copyright (c) 2025 FQL Authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
