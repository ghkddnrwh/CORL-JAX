# GC-IQL from OGBench commit 6eda27402c69681cfe584cc9f3a3fe2a24ec9163.
# DD-GC-IQL: paired Q/V ensembles with decoupled delayed expectile filtering.
# Based on the user's dual-actor GC-IQL; retain its networks, optimizer,
# goal sampling, hyperparameters, evaluation and checkpoint interface.
# OGBench and FQL MIT license notices are included at the end of this file.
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
import dataclasses
import functools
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


# Automatic resume utilities shared by the user's existing offline-RL runners.
_PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "algorithms").is_dir()),
    None,
)
if _PROJECT_ROOT is not None and str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
try:
    from algorithms.uk_offline.common.checkpointing import (
        DEFAULT_IDENTITY_IGNORED_FIELDS,
        TrainingCheckpointManager,
        best_eval_metric,
        find_eval_log,
        log_training_exceptions,
        upsert_eval_log,
    )
except ModuleNotFoundError as exc:
    if exc.name not in ("algorithms", "algorithms.uk_offline", "algorithms.uk_offline.common",
                        "algorithms.uk_offline.common.checkpointing"):
        raise
    # Agent and dataset imports remain usable for parity tests. Training requires the real manager.
    TrainingCheckpointManager = None
    def log_training_exceptions(fn):
        return fn


ALGORITHM_NAME = "DDGCIQL"
ALGORITHM_FULL_NAME = "Decoupled Delayed Goal-Conditioned Implicit Q-Learning"


# -----------------------------------------------------------------------------
# Config / experiment plumbing
# -----------------------------------------------------------------------------

@dataclass
class TrainConfig:
    # Experiment.
    device: str = "gpu"
    env: str = "antmaze-large-navigate-v0"
    seed: int = 0
    eval_seed: Optional[int] = 42  # None uses the original shared NumPy RNG stream.

    # Schedule.
    max_timesteps: int = int(1e6)
    eval_freq: int = int(100000)
    n_episodes: int = 50

    # I/O and modes.
    checkpoints_path: Optional[str] = None
    load_model: str = ""
    mode: str = "train"  # Offline training only, matching the FQL interface.
    hyperparams_path: Optional[str] = "hyperparams/goal_conditioned/gciql_jax.yml"
    use_hyperparams: bool = True
    dataset_name: Optional[str] = None

    # OGBench dataset / environment options.
    batch_size: int = 1024
    normalize_states: bool = False  # Kept for interface compatibility; OGBench GC-IQL does not use it.
    normalize_reward: bool = False  # Kept for interface compatibility; OGBench GC-IQL does not use it.
    action_clip_eps: Optional[float] = None  # Official GC-IQL does not clip dataset actions.
    frame_stack: Optional[int] = None
    p_aug: Optional[float] = 0.0

    # Official OGBench GC-IQL parameters.
    lr: Optional[float] = None
    actor_learning_rate: float = 3e-4  # Fallback alias for the shared Adam learning rate.
    critic_learning_rate: float = 3e-4  # Compatibility only; not a separate optimizer.
    hidden_dim: int = 512
    actor_n_hiddens: int = 3
    critic_n_hiddens: int = 3
    actor_hidden_dims: Optional[Tuple[int, ...]] = None
    value_hidden_dims: Optional[Tuple[int, ...]] = None
    layer_norm: Optional[bool] = None
    actor_layer_norm: Optional[bool] = None
    critic_ln: bool = True       # Alias for layer_norm.
    actor_ln: bool = False       # Alias for actor_layer_norm.
    discount: float = 0.99
    tau: float = 0.005
    num_critics: int = 2  # Compatibility alias for the number of Q/V pairs.
    # DD-IQL extension. Existing GC-IQL YAML remains valid and unchanged.
    ensemble_size: Optional[int] = None  # Defaults to num_critics (2).
    delayed_update_period: int = 250
    expectile: float = 0.9
    actor_loss: str = "ddpgbc"  # awr, ddpgbc (official), both (dual-actor extension).
    alpha: float = 0.3     # Legacy single-mode alpha; DDPG+BC fallback in both mode.
    awr_alpha: Optional[float] = None  # Both mode defaults to 3.0; single AWR falls back to alpha.
    ddpgbc_alpha: Optional[float] = None  # Falls back to the existing environment-specific alpha.
    const_std: bool = True  # Unit std; False learns a state-independent log_std.
    encoder: Optional[str] = None
    discrete: bool = False

    # Official GCDataset goal sampling and reward relabeling.
    dataset_class: str = "GCDataset"
    value_p_curgoal: float = 0.2
    value_p_trajgoal: float = 0.5
    value_p_randomgoal: float = 0.3
    value_geom_sample: bool = True
    actor_p_curgoal: float = 0.0
    actor_p_trajgoal: float = 1.0
    actor_p_randomgoal: float = 0.0
    actor_geom_sample: bool = False
    gc_negative: bool = True
    preprocess_frame_stack: bool = False  # Official on-the-fly option: same arrays, lower RAM.

    # Goal-conditioned evaluation: None evaluates every task in the official env.
    eval_task_id: Optional[int] = None
    eval_on_cpu: bool = True
    eval_temperature: float = 0.0
    eval_gaussian: Optional[float] = None
    eval_singletask_env: bool = False  # Optional FQL/IQL fixed-task evaluation protocol.

    # Logging / saving.
    project: str = "ORL-SMOOTH"
    group: str = "DDGCIQL-JAX"
    name: str = "DDGCIQL-JAX"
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
        # Cross-field validation happens after merging YAML and CLI.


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
    # ensemble_size is canonical; old YAMLs specify num_critics only.
    if config.ensemble_size is None:
        config.ensemble_size = config.num_critics
    else:
        config.num_critics = config.ensemble_size
    if config.actor_loss == "both":
        if config.awr_alpha is None:
            config.awr_alpha = 3.0
        if config.ddpgbc_alpha is None:
            config.ddpgbc_alpha = float(config.alpha)


def refresh_algorithm_names(config: TrainConfig) -> None:
    config.project = "ORL-SMOOTH"
    config.group = f"{ALGORITHM_NAME}-JAX"
    config.name = f"{ALGORITHM_NAME}-JAX-{config.env}"
    if config.actor_loss == "both":
        # Keep dual-actor runs separate from legacy single-actor checkpoints.
        config.group += "-both"
        config.name += "-both"


def validate_config(config: TrainConfig) -> None:
    if config.mode != "train":
        raise NotImplementedError("DD-GC-IQL supports mode='train' only; actor_refit is not enabled in this GC-IQL-based implementation.")
    assert config.batch_size > 0
    assert config.eval_freq > 0
    assert config.n_episodes > 0
    assert config.max_timesteps >= 0
    assert config.log_every > 0
    assert config.checkpoint_freq > 0
    assert 0.0 <= config.discount <= 1.0
    assert 0.0 <= config.tau <= 1.0
    n = config.ensemble_size if config.ensemble_size is not None else config.num_critics
    assert isinstance(n, int) and not isinstance(n, bool) and n >= 1, "ensemble_size must be >= 1."
    assert isinstance(config.delayed_update_period, int) and config.delayed_update_period > 0
    assert 0.0 < config.expectile < 1.0
    assert config.actor_loss in ("awr", "ddpgbc", "both")
    assert np.isfinite(config.alpha) and config.alpha >= 0.0
    for alpha in (config.awr_alpha, config.ddpgbc_alpha):
        assert alpha is None or (np.isfinite(alpha) and alpha >= 0.0)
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
    assert config.dataset_class == "GCDataset", "GC-IQL uses GCDataset."
    for prefix in ("value", "actor"):
        probs = [getattr(config, f"{prefix}_p_{suffix}") for suffix in ("curgoal", "trajgoal", "randomgoal")]
        assert all(np.isfinite(p) and 0 <= p <= 1 for p in probs) and np.isclose(sum(probs), 1.0)
    if config.value_geom_sample or config.actor_geom_sample:
        assert config.discount < 1.0, "Geometric goal sampling requires discount < 1."
    if config.discrete and config.actor_loss != "awr":
        raise ValueError("Discrete DD-GC-IQL supports only actor_loss='awr'; both requires continuous actions.")
    assert not config.discrete or config.action_clip_eps is None, "Do not clip discrete actions."
    assert not (config.actor_layer_norm if config.actor_layer_norm is not None else config.actor_ln), (
        "Official GCActor does not use actor layer normalization."
    )
    assert config.encoder is None or config.encoder in encoder_modules
    assert config.eval_task_id is None or config.eval_task_id >= 1
    assert np.isfinite(config.eval_temperature) and config.eval_temperature >= 0
    assert config.eval_gaussian is None or (np.isfinite(config.eval_gaussian) and config.eval_gaussian >= 0)
    assert config.eval_seed is None or 0 <= config.eval_seed < 2**32



def _finalize_hyperparams(config: TrainConfig) -> TrainConfig:
    normalize_config_aliases(config)
    resolve_algorithm_defaults(config)
    refresh_algorithm_names(config)
    validate_config(config)
    if config.actor_learning_rate != config.critic_learning_rate:
        print(
            "Warning: official GC-IQL uses one shared Adam optimizer. "
            f"Using lr={config.lr}; critic_learning_rate={config.critic_learning_rate} is ignored."
        )
    if config.normalize_states or config.normalize_reward:
        print("Warning: normalization is not used in official GC-IQL; normalize_states and normalize_reward are ignored.")
    if config.action_clip_eps is not None:
        print("Warning: action_clip_eps changes official GC-IQL training data; default is None.")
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
        "train_steps": "max_timesteps",
        "log_interval": "log_every",
    }
    # Canonical keys and their fallback aliases must not mask explicit CLI values.
    cli_fields = {aliases.get(key, key) for key in cli_overrides}
    alias_groups = (
        {"lr", "actor_learning_rate"},
        {"layer_norm", "critic_ln"},
        {"actor_layer_norm", "actor_ln"},
        {"num_critics", "ensemble_size"},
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
        print(f"Ignored unknown hyperparameter keys for GC-IQL: {', '.join(skipped_unknown)}")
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
    if isinstance(value, (int, float, bool, np.number, np.bool_)):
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
    keys = sorted(set().union(*(log.keys() for log in logs)))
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
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def load_pickle(path: Union[str, Path]) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


# -----------------------------------------------------------------------------
# Official OGBench compact dataset and goal relabeling (single-file adaptation)
# -----------------------------------------------------------------------------

def get_size(data):
    """Return the size of the dataset."""
    sizes = jax.tree_util.tree_map(lambda arr: len(arr), data)
    return max(jax.tree_util.tree_leaves(sizes))


@partial(jax.jit, static_argnames=('padding',))
def random_crop(img, crop_from, padding):
    """Randomly crop an image.

    Args:
        img: Image to crop.
        crop_from: Coordinates to crop from.
        padding: Padding size.
    """
    padded_img = jnp.pad(img, ((padding, padding), (padding, padding), (0, 0)), mode='edge')
    return jax.lax.dynamic_slice(padded_img, crop_from, img.shape)


@partial(jax.jit, static_argnames=('padding',))
def batched_random_crop(imgs, crop_froms, padding):
    """Batched version of random_crop."""
    return jax.vmap(random_crop, (0, 0, None))(imgs, crop_froms, padding)


class Dataset(DatasetFrozenDict):
    """Dataset class.

    This class supports both regular datasets (i.e., storing both observations and next_observations) and
    compact datasets (i.e., storing only observations). It assumes 'observations' is always present in the keys. If
    'next_observations' is not present, it will be inferred from 'observations' by shifting the indices by 1. In this
    case, set 'valids' appropriately to mask out the last state of each trajectory.
    """

    @classmethod
    def create(cls, freeze=True, **fields):
        """Create a dataset from the fields.

        Args:
            freeze: Whether to freeze the arrays.
            **fields: Keys and values of the dataset.
        """
        data = fields
        assert 'observations' in data
        if freeze:
            jax.tree_util.tree_map(lambda arr: arr.setflags(write=False), data)
        return cls(data)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = get_size(self._dict)
        if 'valids' in self._dict:
            (self.valid_idxs,) = np.nonzero(self['valids'] > 0)

    def get_random_idxs(self, num_idxs):
        """Return `num_idxs` random indices."""
        if 'valids' in self._dict:
            return self.valid_idxs[np.random.randint(len(self.valid_idxs), size=num_idxs)]
        else:
            return np.random.randint(self.size, size=num_idxs)

    def sample(self, batch_size, idxs=None):
        """Sample a batch of transitions."""
        if idxs is None:
            idxs = self.get_random_idxs(batch_size)
        return self.get_subset(idxs)

    def get_subset(self, idxs):
        """Return a subset of the dataset given the indices."""
        result = jax.tree_util.tree_map(lambda arr: arr[idxs], self._dict)
        if 'next_observations' not in result:
            result['next_observations'] = self._dict['observations'][np.minimum(idxs + 1, self.size - 1)]
        return result


@dataclasses.dataclass
class GCDataset:
    """Dataset class for goal-conditioned RL.

    This class provides a method to sample a batch of transitions with goals (value_goals and actor_goals) from the
    dataset. The goals are sampled from the current state, future states in the same trajectory, and random states.
    It also supports frame stacking and random-cropping image augmentation.

    It reads the following keys from the config:
    - discount: Discount factor for geometric sampling.
    - value_p_curgoal: Probability of using the current state as the value goal.
    - value_p_trajgoal: Probability of using a future state in the same trajectory as the value goal.
    - value_p_randomgoal: Probability of using a random state as the value goal.
    - value_geom_sample: Whether to use geometric sampling for future value goals.
    - actor_p_curgoal: Probability of using the current state as the actor goal.
    - actor_p_trajgoal: Probability of using a future state in the same trajectory as the actor goal.
    - actor_p_randomgoal: Probability of using a random state as the actor goal.
    - actor_geom_sample: Whether to use geometric sampling for future actor goals.
    - gc_negative: Whether to use '0 if s == g else -1' (True) or '1 if s == g else 0' (False) as the reward.
    - p_aug: Probability of applying image augmentation.
    - frame_stack: Number of frames to stack.

    Attributes:
        dataset: Dataset object.
        config: Configuration dictionary.
        preprocess_frame_stack: Whether to preprocess frame stacks. If False, frame stacks are computed on-the-fly. This
            saves memory but may slow down training.
    """

    dataset: Dataset
    config: Any
    preprocess_frame_stack: bool = True

    def __post_init__(self):
        self.size = self.dataset.size

        # Pre-compute trajectory boundaries.
        (self.terminal_locs,) = np.nonzero(self.dataset['terminals'] > 0)
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])
        assert self.terminal_locs[-1] == self.size - 1

        # Assert probabilities sum to 1.
        assert np.isclose(
            self.config['value_p_curgoal'] + self.config['value_p_trajgoal'] + self.config['value_p_randomgoal'], 1.0
        )
        assert np.isclose(
            self.config['actor_p_curgoal'] + self.config['actor_p_trajgoal'] + self.config['actor_p_randomgoal'], 1.0
        )

        if self.config['frame_stack'] is not None:
            # Only support compact (observation-only) datasets.
            assert 'next_observations' not in self.dataset
            if self.preprocess_frame_stack:
                stacked_observations = self.get_stacked_observations(np.arange(self.size))
                self.dataset = Dataset(self.dataset.copy(dict(observations=stacked_observations)))

    def sample(self, batch_size, idxs=None, evaluation=False):
        """Sample a batch of transitions with goals.

        This method samples a batch of transitions with goals (value_goals and actor_goals) from the dataset. They are
        stored in the keys 'value_goals' and 'actor_goals', respectively. It also computes the 'rewards' and 'masks'
        based on the indices of the goals.

        Args:
            batch_size: Batch size.
            idxs: Indices of the transitions to sample. If None, random indices are sampled.
            evaluation: Whether to sample for evaluation. If True, image augmentation is not applied.
        """
        if idxs is None:
            idxs = self.dataset.get_random_idxs(batch_size)

        batch = self.dataset.sample(batch_size, idxs)
        if self.config['frame_stack'] is not None:
            batch['observations'] = self.get_observations(idxs)
            batch['next_observations'] = self.get_observations(idxs + 1)

        value_goal_idxs = self.sample_goals(
            idxs,
            self.config['value_p_curgoal'],
            self.config['value_p_trajgoal'],
            self.config['value_p_randomgoal'],
            self.config['value_geom_sample'],
        )
        actor_goal_idxs = self.sample_goals(
            idxs,
            self.config['actor_p_curgoal'],
            self.config['actor_p_trajgoal'],
            self.config['actor_p_randomgoal'],
            self.config['actor_geom_sample'],
        )

        batch['value_goals'] = self.get_observations(value_goal_idxs)
        batch['actor_goals'] = self.get_observations(actor_goal_idxs)
        successes = (idxs == value_goal_idxs).astype(float)
        batch['masks'] = 1.0 - successes
        batch['rewards'] = successes - (1.0 if self.config['gc_negative'] else 0.0)

        if self.config['p_aug'] is not None and not evaluation:
            if np.random.rand() < self.config['p_aug']:
                self.augment(batch, ['observations', 'next_observations', 'value_goals', 'actor_goals'])

        return batch

    def sample_goals(self, idxs, p_curgoal, p_trajgoal, p_randomgoal, geom_sample):
        """Sample goals for the given indices."""
        batch_size = len(idxs)

        # Random goals.
        random_goal_idxs = self.dataset.get_random_idxs(batch_size)

        # Goals from the same trajectory (excluding the current state, unless it is the final state).
        final_state_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        if geom_sample:
            # Geometric sampling.
            offsets = np.random.geometric(p=1 - self.config['discount'], size=batch_size)  # in [1, inf)
            traj_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
        else:
            # Uniform sampling.
            distances = np.random.rand(batch_size)  # in [0, 1)
            traj_goal_idxs = np.round(
                (np.minimum(idxs + 1, final_state_idxs) * distances + final_state_idxs * (1 - distances))
            ).astype(int)
        if p_curgoal == 1.0:
            goal_idxs = idxs
        else:
            goal_idxs = np.where(
                np.random.rand(batch_size) < p_trajgoal / (1.0 - p_curgoal), traj_goal_idxs, random_goal_idxs
            )

            # Goals at the current state.
            goal_idxs = np.where(np.random.rand(batch_size) < p_curgoal, idxs, goal_idxs)

        return goal_idxs

    def augment(self, batch, keys):
        """Apply image augmentation to the given keys."""
        padding = 3
        batch_size = len(batch[keys[0]])
        crop_froms = np.random.randint(0, 2 * padding + 1, (batch_size, 2))
        crop_froms = np.concatenate([crop_froms, np.zeros((batch_size, 1), dtype=np.int64)], axis=1)
        for key in keys:
            batch[key] = jax.tree_util.tree_map(
                lambda arr: np.array(batched_random_crop(arr, crop_froms, padding)) if len(arr.shape) == 4 else arr,
                batch[key],
            )

    def get_observations(self, idxs):
        """Return the observations for the given indices."""
        if self.config['frame_stack'] is None or self.preprocess_frame_stack:
            return jax.tree_util.tree_map(lambda arr: arr[idxs], self.dataset['observations'])
        else:
            return self.get_stacked_observations(idxs)

    def get_stacked_observations(self, idxs):
        """Return the frame-stacked observations for the given indices."""
        initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side='right') - 1]
        rets = []
        for i in reversed(range(self.config['frame_stack'])):
            cur_idxs = np.maximum(idxs - i, initial_state_idxs)
            rets.append(jax.tree_util.tree_map(lambda arr: arr[cur_idxs], self.dataset['observations']))
        return jax.tree_util.tree_map(lambda *args: np.concatenate(args, axis=-1), *rets)


# -----------------------------------------------------------------------------
# Environment and goal-conditioned evaluation
# -----------------------------------------------------------------------------

class EpisodeMonitor(gymnasium.Wrapper if gymnasium is not None else object):
    """Environment wrapper to monitor episode statistics."""

    def __init__(self, env):
        super().__init__(env)
        self._reset_stats()
        self.total_timesteps = 0

    def _reset_stats(self):
        self.reward_sum = 0.0
        self.episode_length = 0
        self.start_time = time.time()

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        self.reward_sum += reward
        self.episode_length += 1
        self.total_timesteps += 1
        info['total'] = {'timesteps': self.total_timesteps}

        if terminated or truncated:
            info['episode'] = {}
            info['episode']['return'] = self.reward_sum
            info['episode']['length'] = self.episode_length
            info['episode']['duration'] = time.time() - self.start_time

        return observation, reward, terminated, truncated, info

    def reset(self, *args, **kwargs):
        self._reset_stats()
        return self.env.reset(*args, **kwargs)


class FrameStackWrapper(gymnasium.Wrapper if gymnasium is not None else object):
    """Environment wrapper to stack observations."""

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
        if 'goal' in info:
            info['goal'] = np.concatenate([info['goal']] * self.num_stack, axis=-1)
        return self.get_observation(), info

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(ob)
        return self.get_observation(), reward, terminated, truncated, info


def resolve_goal_env(env_name: str) -> Tuple[str, Optional[int]]:
    """Map the user's singletask aliases to the original GC dataset and task ID.

    The aliases do NOT select a single-task reward dataset for training.
    Default IDs are from the attached OGBench README and env registrations.
    """
    match = re.fullmatch(r"(.+)-singletask(?:-task([1-9][0-9]*))?-(v[0-9]+)", env_name)
    if match is None:
        if "singletask" in env_name:
            raise ValueError(f"Invalid single-task alias: {env_name}")
        return env_name, None
    stem, task, version = match.groups()
    if task is not None:
        task_id = int(task)
    else:
        family = stem.removeprefix("visual-")
        if family.startswith(("pointmaze-", "antmaze-", "humanoidmaze-")):
            task_id = 1
        elif family.startswith("antsoccer-"):
            task_id = 4
        elif family.startswith(("cube-", "scene-", "puzzle-4x5-", "puzzle-4x6-")):
            task_id = 2
        elif family.startswith(("puzzle-3x3-", "puzzle-4x4-")):
            task_id = 4
        else:
            raise ValueError(f"Unknown default task for {env_name}; specify -singletask-taskN-v0.")
    return f"{stem}-{version}", task_id


def make_env_and_datasets(env_name, frame_stack=None, action_clip_eps=None, eval_singletask_env=False):
    if gymnasium is None or ogbench is None:
        raise ImportError("Install gymnasium and the OGBench version matching the attached repository.")
    gc_env_name, alias_task_id = resolve_goal_env(env_name)
    if "oraclerep" in gc_env_name:
        raise ValueError("Oracle goal representations are not supported by the official GCIQL/GCDataset path.")
    # Same compact data as impls/utils/env_utils.py. Never load relabeled singletask rewards.
    env, train_data, val_data = ogbench.make_env_and_datasets(gc_env_name, compact_dataset=True)
    if eval_singletask_env:
        if alias_task_id is None:
            raise ValueError("eval_singletask_env=True requires a singletask alias in --env.")
        env.close()
        env = ogbench.make_env_and_datasets(env_name, env_only=True)
    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)
    env = EpisodeMonitor(env)
    env.reset()

    def make_dataset(data):
        if data is None:
            return None
        if "valids" not in data or "next_observations" in data:
            raise ValueError("GC-IQL requires the official compact dataset with valids.")
        if action_clip_eps is not None:
            data = dict(data, actions=np.clip(data["actions"], -1 + action_clip_eps, 1 - action_clip_eps))
        return Dataset.create(**data)

    return env, make_dataset(train_data), make_dataset(val_data)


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


def evaluate(agent, env, task_id, num_eval_episodes=50, eval_temperature=0.0, eval_gaussian=None, actor_mode=None):
    """Official evaluation policy/goal protocol, with user-style episode statistics."""
    sample_actions = agent.sample_actions
    if actor_mode is not None:
        sample_actions = partial(sample_actions, actor_mode=actor_mode)
    actor_fn = supply_rng(sample_actions, rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
    stats = collections.defaultdict(list)
    returns, successes = [], []
    for _ in trange(num_eval_episodes, desc=f"Eval task {task_id}", leave=False):
        observation, info = env.reset(options=dict(task_id=task_id, render_goal=False))
        goal = info.get("goal")
        if goal is None:
            raise RuntimeError("OGBench reset did not return info['goal']; a goal-conditioned env is required.")
        done = False
        while not done:
            action = np.array(actor_fn(observations=observation, goals=goal, temperature=eval_temperature))
            if not agent.config["discrete"]:
                if eval_gaussian is not None:
                    action = np.random.normal(action, eval_gaussian)
                action = np.clip(action, -1, 1)
            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        flat_info = flatten(info)
        # Keep scalar terminal metrics; avoid storing privileged state arrays in logs.
        add_to(stats, {k: v for k, v in flat_info.items() if is_scalar_value(v)})
        returns.append(float(flat_info["episode.return"]))
        if "success" not in flat_info:
            raise RuntimeError("OGBench terminal info is missing 'success'.")
        successes.append(float(flat_info["success"]))
    averaged = {k: float(np.mean(v)) for k, v in stats.items()}
    return averaged, np.asarray(returns), np.asarray(successes)


def evaluate_tasks(agent, env, config, task_ids, actor_mode=None):
    """Evaluate one actor, or both actors when no explicit mode is selected."""
    if config.actor_loss == "both" and actor_mode is None:
        return evaluate_both_actors(agent, env, config, task_ids)
    eval_agent = jax.device_put(agent, device=jax.devices("cpu")[0]) if config.eval_on_cpu else agent
    task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, "task_infos") else env.task_infos
    # With a fixed evaluation seed, isolate the evaluation's NumPy/Python RNG usage.
    np_state, py_state = np.random.get_state(), random.getstate()
    metrics, task_stats, returns, successes = {}, [], [], []
    try:
        if config.eval_seed is not None:
            np.random.seed(config.eval_seed)
            random.seed(config.eval_seed)
            env.action_space.seed(config.eval_seed)
            env.observation_space.seed(config.eval_seed)
            env.reset(seed=config.eval_seed)
        for task_id in task_ids:
            info, ret, suc = evaluate(eval_agent, env, task_id, config.n_episodes,
                                      config.eval_temperature, config.eval_gaussian, actor_mode=actor_mode)
            task_name = task_infos[task_id - 1]["task_name"]
            metrics[f"eval/task{task_id}/success_rate"] = float(suc.mean())
            metrics[f"eval/task{task_id}/success_std"] = float(suc.std())
            metrics[f"eval/task{task_id}/reward_mean"] = float(ret.mean())
            metrics[f"eval/task{task_id}/reward_std"] = float(ret.std())
            metrics[f"evaluation/{task_name}_success"] = float(suc.mean())
            task_stats.append(info)
            returns.extend(ret)
            successes.extend(suc)
    finally:
        if config.eval_seed is not None:
            np.random.set_state(np_state)
            random.setstate(py_state)
    for key in set().union(*(d.keys() for d in task_stats)):
        metrics[f"eval/{key}"] = float(np.mean([d[key] for d in task_stats if key in d]))
    metrics.update({
        "eval/reward_mean": float(np.mean(returns)),
        "eval/reward_std": float(np.std(returns)),
        "eval/success_rate": float(np.mean(successes)),
        "eval/success_std": float(np.std(successes)),
        "eval/d4rl_normalized_score_mean": np.nan,
        "eval/d4rl_normalized_score_std": np.nan,
        "evaluation/overall_success": float(np.mean([d["success"] for d in task_stats])),
    })
    return metrics


def evaluate_both_actors(agent, env, config, task_ids):
    """Evaluate each policy on the same tasks, independently of the other policy.

    With a fixed eval_seed both evaluations reset to that seed. With eval_seed=None,
    replay the starting NumPy/Python RNG state for AWR and preserve the state after
    the primary DDPG+BC rollout; the environment's own RNG need not be identical.
    The unqualified legacy metrics always refer to DDPG+BC, not an average of actors.
    """
    np_before, py_before = np.random.get_state(), random.getstate()
    primary = evaluate_tasks(agent, env, config, task_ids, actor_mode="ddpgbc")
    np_after, py_after = np.random.get_state(), random.getstate()
    try:
        if config.eval_seed is None:
            np.random.set_state(np_before)
            random.setstate(py_before)
        secondary = evaluate_tasks(agent, env, config, task_ids, actor_mode="awr")
    finally:
        np.random.set_state(np_after)
        random.setstate(py_after)

    metrics = dict(primary)
    for mode, actor_metrics in (("ddpgbc", primary), ("awr", secondary)):
        for key, value in actor_metrics.items():
            prefix, sep, suffix = key.partition("/")
            if sep:
                metrics[f"{prefix}/{mode}/{suffix}"] = value
    return metrics


def actor_eval_metric(eval_log, actor_mode):
    """Same success-first best-model criterion, for a specific actor."""
    for key in ("success_rate", "d4rl_normalized_score_mean", "reward_mean"):
        value = float(eval_log.get(f"eval/{actor_mode}/{key}", np.nan))
        if np.isfinite(value):
            return value
    return -np.inf


# -----------------------------------------------------------------------------
# Official OGBench GC-IQL networks, encoder, TrainState and agent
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


class DDGCIQLTrainState(flax.struct.PyTreeNode):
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
        # The original OGBench TrainState logs gradient statistics, but those stats make JIT compilation heavy.
        # Removing them does not change the optimization update.
        grads, info = jax.grad(loss_fn, has_aux=True)(self.params)
        return self.apply_gradients(grads=grads), info


def default_init(scale=1.0):
    """Default kernel initializer."""
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


def ensemblize(cls, num_qs, out_axes=0, **kwargs):
    """Ensemblize a module."""
    return nn.vmap(
        cls,
        variable_axes={'params': 0},
        split_rngs={'params': True},
        in_axes=None,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )


class Identity(nn.Module):
    """Identity layer."""

    def __call__(self, x):
        return x


class MLP(nn.Module):
    """Multi-layer perceptron.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        activations: Activation function.
        activate_final: Whether to apply activation to the final layer.
        kernel_init: Kernel initializer.
        layer_norm: Whether to apply layer normalization.
    """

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
        return x


class TransformedWithMode(distrax.Transformed):
    """Transformed distribution with mode calculation."""

    def mode(self):
        return self.bijector.forward(self.distribution.mode())


class GCActor(nn.Module):
    """Goal-conditioned actor.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        log_std_min: Minimum value of log standard deviation.
        log_std_max: Maximum value of log standard deviation.
        tanh_squash: Whether to squash the action with tanh.
        state_dependent_std: Whether to use state-dependent standard deviation.
        const_std: Whether to use constant standard deviation.
        final_fc_init_scale: Initial scale of the final fully-connected layer.
        gc_encoder: Optional GCEncoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    log_std_min: Optional[float] = -5
    log_std_max: Optional[float] = 2
    tanh_squash: bool = False
    state_dependent_std: bool = False
    const_std: bool = True
    final_fc_init_scale: float = 1e-2
    gc_encoder: nn.Module = None

    def setup(self):
        self.actor_net = MLP(self.hidden_dims, activate_final=True)
        self.mean_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        if self.state_dependent_std:
            self.log_std_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        else:
            if not self.const_std:
                self.log_stds = self.param('log_stds', nn.initializers.zeros, (self.action_dim,))

    def __call__(
        self,
        observations,
        goals=None,
        goal_encoded=False,
        temperature=1.0,
    ):
        """Return the action distribution.

        Args:
            observations: Observations.
            goals: Goals (optional).
            goal_encoded: Whether the goals are already encoded.
            temperature: Scaling factor for the standard deviation.
        """
        if self.gc_encoder is not None:
            inputs = self.gc_encoder(observations, goals, goal_encoded=goal_encoded)
        else:
            inputs = [observations]
            if goals is not None:
                inputs.append(goals)
            inputs = jnp.concatenate(inputs, axis=-1)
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


class GCDiscreteActor(nn.Module):
    """Goal-conditioned actor for discrete actions.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        final_fc_init_scale: Initial scale of the final fully-connected layer.
        gc_encoder: Optional GCEncoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    final_fc_init_scale: float = 1e-2
    gc_encoder: nn.Module = None

    def setup(self):
        self.actor_net = MLP(self.hidden_dims, activate_final=True)
        self.logit_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))

    def __call__(
        self,
        observations,
        goals=None,
        goal_encoded=False,
        temperature=1.0,
    ):
        """Return the action distribution.

        Args:
            observations: Observations.
            goals: Goals (optional).
            goal_encoded: Whether the goals are already encoded.
            temperature: Inverse scaling factor for the logits (set to 0 to get the argmax).
        """
        if self.gc_encoder is not None:
            inputs = self.gc_encoder(observations, goals, goal_encoded=goal_encoded)
        else:
            inputs = [observations]
            if goals is not None:
                inputs.append(goals)
            inputs = jnp.concatenate(inputs, axis=-1)
        outputs = self.actor_net(inputs)

        logits = self.logit_net(outputs)

        distribution = distrax.Categorical(logits=logits / jnp.maximum(1e-6, temperature))

        return distribution


class GCValue(nn.Module):
    """Goal-conditioned value/critic function.

    This module can be used for both value V(s, g) and critic Q(s, a, g) functions.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        layer_norm: Whether to apply layer normalization.
        ensemble: Whether to ensemble the value function.
        gc_encoder: Optional GCEncoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    layer_norm: bool = True
    ensemble: bool = True
    gc_encoder: nn.Module = None

    def setup(self):
        mlp_module = MLP
        if self.ensemble:
            mlp_module = ensemblize(mlp_module, 2)
        value_net = mlp_module((*self.hidden_dims, 1), activate_final=False, layer_norm=self.layer_norm)

        self.value_net = value_net

    def __call__(self, observations, goals=None, actions=None):
        """Return the value/critic function.

        Args:
            observations: Observations.
            goals: Goals (optional).
            actions: Actions (optional).
        """
        if self.gc_encoder is not None:
            inputs = [self.gc_encoder(observations, goals)]
        else:
            inputs = [observations]
            if goals is not None:
                inputs.append(goals)
        if actions is not None:
            inputs.append(actions)
        inputs = jnp.concatenate(inputs, axis=-1)

        v = self.value_net(inputs).squeeze(-1)

        return v


class GCDiscreteCritic(GCValue):
    """Goal-conditioned critic for discrete actions."""

    action_dim: int = None

    def __call__(self, observations, goals=None, actions=None):
        actions = jnp.eye(self.action_dim)[actions]
        return super().__call__(observations, goals, actions)


class ResnetStack(nn.Module):
    """ResNet stack module."""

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
            padding='SAME',
        )(x)

        if self.max_pooling:
            conv_out = nn.max_pool(
                conv_out,
                window_shape=(3, 3),
                padding='SAME',
                strides=(2, 2),
            )

        for _ in range(self.num_blocks):
            block_input = conv_out
            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features,
                kernel_size=(3, 3),
                strides=1,
                padding='SAME',
                kernel_init=initializer,
            )(conv_out)

            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features,
                kernel_size=(3, 3),
                strides=1,
                padding='SAME',
                kernel_init=initializer,
            )(conv_out)
            conv_out += block_input

        return conv_out


class ImpalaEncoder(nn.Module):
    """IMPALA encoder."""

    width: int = 1
    stack_sizes: tuple = (16, 32, 32)
    num_blocks: int = 2
    dropout_rate: float = None
    mlp_hidden_dims: Sequence[int] = (512,)
    layer_norm: bool = False

    def setup(self):
        stack_sizes = self.stack_sizes
        self.stack_blocks = [
            ResnetStack(
                num_features=stack_sizes[i] * self.width,
                num_blocks=self.num_blocks,
            )
            for i in range(len(stack_sizes))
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

        out = MLP(self.mlp_hidden_dims, activate_final=True, layer_norm=self.layer_norm)(out)

        return out


class GCEncoder(nn.Module):
    """Helper module to handle inputs to goal-conditioned networks.

    It takes in observations (s) and goals (g) and returns the concatenation of `state_encoder(s)`, `goal_encoder(g)`,
    and `concat_encoder([s, g])`. It ignores the encoders that are not provided. This way, the module can handle both
    early and late fusion (or their variants) of state and goal information.
    """

    state_encoder: nn.Module = None
    goal_encoder: nn.Module = None
    concat_encoder: nn.Module = None

    @nn.compact
    def __call__(self, observations, goals=None, goal_encoded=False):
        """Returns the representations of observations and goals.

        If `goal_encoded` is True, `goals` is assumed to be already encoded representations. In this case, either
        `goal_encoder` or `concat_encoder` must be None.
        """
        reps = []
        if self.state_encoder is not None:
            reps.append(self.state_encoder(observations))
        if goals is not None:
            if goal_encoded:
                # Can't have both goal_encoder and concat_encoder in this case.
                assert self.goal_encoder is None or self.concat_encoder is None
                reps.append(goals)
            else:
                if self.goal_encoder is not None:
                    reps.append(self.goal_encoder(goals))
                if self.concat_encoder is not None:
                    reps.append(self.concat_encoder(jnp.concatenate([observations, goals], axis=-1)))
        reps = jnp.concatenate(reps, axis=-1)
        return reps


encoder_modules = {
    'impala': ImpalaEncoder,
    'impala_debug': functools.partial(ImpalaEncoder, num_blocks=1, stack_sizes=(4, 4)),
    'impala_small': functools.partial(ImpalaEncoder, num_blocks=1),
    'impala_large': functools.partial(ImpalaEncoder, stack_sizes=(64, 128, 128), mlp_hidden_dims=(1024,)),
}
class PairedGCValue(nn.Module):
    """One original GC-IQL value/critic, including its own visual encoder.

    Lift the entire member with nn.vmap instead of only the MLP: otherwise
    pixel-based members would share encoder parameters and would not be
    decoupled Q/V pairs. The underlying GCValue/GCDiscreteCritic architecture,
    initialization, activations and encoder settings are unmodified.
    """

    hidden_dims: Sequence[int]
    layer_norm: bool = True
    encoder_name: Optional[str] = None
    discrete_action_dim: Optional[int] = None

    @nn.compact
    def __call__(self, observations, goals=None, actions=None):
        gc_encoder = None
        if self.encoder_name is not None:
            gc_encoder = GCEncoder(concat_encoder=encoder_modules[self.encoder_name]())
        kwargs = dict(hidden_dims=self.hidden_dims, layer_norm=self.layer_norm,
                      ensemble=False, gc_encoder=gc_encoder)
        if self.discrete_action_dim is not None:
            return GCDiscreteCritic(action_dim=self.discrete_action_dim, **kwargs)(observations, goals, actions)
        return GCValue(**kwargs)(observations, goals, actions)


def scheduled_filter_indices(
    ensemble_size: int,
    delayed_round: Union[int, jnp.ndarray],
) -> jnp.ndarray:
    """Cross-filter mapping i -> j, cycling through all non-self shifts.

    For N=1 the sole member necessarily filters itself. For N=2 members
    always filter each other. For N>=3 the shift cycles through 1..N-1
    at each delayed snapshot refresh.
    """
    if ensemble_size < 1:
        raise ValueError("ensemble_size must be >= 1")
    indices = jnp.arange(ensemble_size, dtype=jnp.int32)
    if ensemble_size == 1:
        return indices

    delayed_round = jnp.asarray(delayed_round, dtype=jnp.int32)
    shift = 1 + delayed_round % (ensemble_size - 1)
    return (indices + shift) % ensemble_size


class DDGCIQLAgent(flax.struct.PyTreeNode):
    """DD-IQL filtering transplanted into the dual-actor GC-IQL implementation.

    Q_i bootstraps from V_i. V_i regresses to its own EMA target Q_i, with
    expectile weights chosen by the delayed pair j(i). Actors use the mean
    of ONLINE Q/V, preserving GC-IQL's online-critic policy extraction.
    In both mode, 'actor' is DDPG+BC and 'actor_awr' is the separate AWR actor.
    """

    rng: Any
    network: Any
    # These snapshots are outside Adam; they are still serialized with the agent.
    delayed_params: Any
    filter_indices: jnp.ndarray
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)

    def value_loss(self, batch, grad_params):
        """Own-pair regression with a decoupled delayed expectile sign."""
        q = self.network.select('target_critic')(batch['observations'], batch['value_goals'], batch['actions'])  # [N, B]
        v = self.network.select('value')(batch['observations'], batch['value_goals'], params=grad_params)  # [N, B]
        delayed_q = self.network.select('target_critic')(
            batch['observations'], batch['value_goals'], batch['actions'], params=self.delayed_params
        )
        delayed_v = self.network.select('value')(
            batch['observations'], batch['value_goals'], params=self.delayed_params
        )
        delayed_adv = jax.lax.stop_gradient((delayed_q - delayed_v)[self.filter_indices])
        residual = jax.lax.stop_gradient(q) - v
        # Keep GC-IQL's per-network gradient scale: sum ensemble losses, mean
        # over the batch. DD-IQL's separate implementation averages over N;
        # summing here avoids introducing an additional gradient-scale change.
        value_loss = self.expectile_loss(delayed_adv, residual, self.config['expectile']).mean(axis=1).sum()
        weight = jnp.where(delayed_adv >= 0, self.config['expectile'], 1 - self.config['expectile'])

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
            'delayed_adv_mean': delayed_adv.mean(),
            'delayed_adv_min': delayed_adv.min(),
            'delayed_adv_max': delayed_adv.max(),
            'delayed_weight_mean': weight.mean(),
            'delayed_negative_adv_frac': (delayed_adv < 0).mean(),
            'filter_shift': self.filter_indices[0].astype(jnp.float32),
        }

    def critic_loss(self, batch, grad_params):
        """Each critic bootstraps only from its paired online value network."""
        next_v = self.network.select('value')(batch['next_observations'], batch['value_goals'])  # [N, B]
        q = batch['rewards'][None, :] + self.config['discount'] * batch['masks'][None, :] * next_v
        q = jax.lax.stop_gradient(q)

        q_all = self.network.select('critic')(
            batch['observations'], batch['value_goals'], batch['actions'], params=grad_params
        )
        critic_loss = ((q_all - q) ** 2).mean(axis=1).sum()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def actor_module_name(self, actor_mode=None):
        """Resolve a policy name; the legacy/default actor is DDPG+BC in both mode."""
        mode = self.config['actor_loss']
        if actor_mode is None:
            return 'actor'
        if actor_mode not in ('awr', 'ddpgbc'):
            raise ValueError(f'Unknown actor mode: {actor_mode}')
        if mode == 'both':
            return 'actor_awr' if actor_mode == 'awr' else 'actor'
        if mode != actor_mode:
            raise ValueError(f'Actor {actor_mode} is not available in {mode} mode.')
        return 'actor'

    def actor_loss(self, batch, grad_params, rng=None, actor_mode=None):
        """Compute one official actor objective, or sum both independent objectives."""
        mode = self.config['actor_loss'] if actor_mode is None else actor_mode
        if mode == 'both':
            if self.config['actor_loss'] != 'both':
                raise ValueError('Both actor losses require actor_loss=both.')
            # AWR is deterministic; use the original actor RNG for DDPG+BC.
            awr_loss, awr_info = self.actor_loss(batch, grad_params, rng, actor_mode='awr')
            ddpgbc_loss, ddpgbc_info = self.actor_loss(batch, grad_params, rng, actor_mode='ddpgbc')
            info = {f'awr/{k}': v for k, v in awr_info.items()}
            info.update({f'ddpgbc/{k}': v for k, v in ddpgbc_info.items()})
            return awr_loss + ddpgbc_loss, info

        actor_name = self.actor_module_name(mode)
        alpha = self.config.get(f'{mode}_alpha')
        if alpha is None:
            alpha = 3.0 if mode == 'awr' and self.config['actor_loss'] == 'both' else self.config['alpha']

        if mode == 'awr':
            # AWR loss.
            v = self.network.select('value')(batch['observations'], batch['actor_goals']).mean(axis=0)
            q = self.network.select('critic')(batch['observations'], batch['actor_goals'], batch['actions']).mean(axis=0)
            adv = q - v

            exp_a = jnp.exp(adv * alpha)
            exp_a = jnp.minimum(exp_a, 100.0)

            dist = self.network.select(actor_name)(batch['observations'], batch['actor_goals'], params=grad_params)
            log_prob = dist.log_prob(batch['actions'])

            actor_loss = -(exp_a * log_prob).mean()

            actor_info = {
                'actor_loss': actor_loss,
                'adv': adv.mean(),
                'bc_log_prob': log_prob.mean(),
            }
            if not self.config['discrete']:
                actor_info.update(
                    {
                        'mse': jnp.mean((dist.mode() - batch['actions']) ** 2),
                        'std': jnp.mean(dist.scale_diag),
                    }
                )

            return actor_loss, actor_info
        elif mode == 'ddpgbc':
            # DDPG+BC loss.
            assert not self.config['discrete']

            dist = self.network.select(actor_name)(batch['observations'], batch['actor_goals'], params=grad_params)
            if self.config['const_std']:
                q_actions = jnp.clip(dist.mode(), -1, 1)
            else:
                q_actions = jnp.clip(dist.sample(seed=rng), -1, 1)
            # Freeze critic parameters as in GC-IQL, but retain the action gradient.
            q = self.network.select('critic')(batch['observations'], batch['actor_goals'], q_actions).mean(axis=0)

            # Normalize Q values by the absolute mean to make the loss scale invariant.
            q_loss = -q.mean() / jax.lax.stop_gradient(jnp.abs(q).mean() + 1e-6)
            log_prob = dist.log_prob(batch['actions'])

            bc_loss = -(alpha * log_prob).mean()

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
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        # Official GC-IQL uses self.network (PRE-Adam) for both EMA sources.
        # Replace only the target subtree in the new immutable TrainState.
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

        # TrainState starts at step=1; after the t-th optimizer update its step
        # is t+1. Use the completed update count, not the logging timestep.
        total_it = new_network.step - 1
        period = self.config['delayed_update_period']
        should_refresh = (total_it % period) == 0

        def refresh_delayed(_):
            # Exactly the DD-IQL snapshot sources, but the EMA above retains
            # the base GC-IQL PRE-Adam convention.
            delayed_params = freeze({
                'modules_target_critic': new_network.params['modules_target_critic'],
                'modules_value': new_network.params['modules_value'],
            })
            filter_indices = scheduled_filter_indices(
                ensemble_size=self.config['ensemble_size'],
                delayed_round=total_it // period,
            )
            return delayed_params, filter_indices

        def keep_delayed(_):
            return self.delayed_params, self.filter_indices

        delayed_params, filter_indices = jax.lax.cond(should_refresh, refresh_delayed, keep_delayed, operand=None)
        info['value/delayed_update'] = should_refresh.astype(jnp.float32)
        info['value/next_filter_shift'] = filter_indices[0].astype(jnp.float32)
        return self.replace(network=new_network, rng=new_rng, delayed_params=delayed_params,
                            filter_indices=filter_indices), info

    @partial(jax.jit, static_argnames=('actor_mode',))
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
        actor_mode=None,
    ):
        """Sample one policy; pass actor_mode='awr' for the extra policy in both mode."""
        dist = self.network.select(self.actor_module_name(actor_mode))(observations, goals, temperature=temperature)
        actions = dist.sample(seed=seed)
        if not self.config['discrete']:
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
            ex_actions: Example batch of actions. In discrete-action MDPs, this should contain the maximum action value.
            config: Configuration dictionary.
        """
        if config['actor_loss'] == 'both' and config['discrete']:
            raise ValueError("Both actor modes require continuous actions; use actor_loss='awr' for discrete actions.")
        config = dict(config)
        # Also accept agent configs built directly by callers, not only the CLI.
        ensemble_size = config.get('ensemble_size', config.get('num_critics', 2))
        if not isinstance(ensemble_size, (int, np.integer)) or isinstance(ensemble_size, (bool, np.bool_)) or ensemble_size < 1:
            raise ValueError('ensemble_size must be a positive integer.')
        config['ensemble_size'] = int(ensemble_size)
        config.setdefault('delayed_update_period', 250)
        if not isinstance(config['delayed_update_period'], int) or config['delayed_update_period'] < 1:
            raise ValueError('delayed_update_period must be a positive integer.')
        filter_indices = scheduled_filter_indices(config['ensemble_size'], delayed_round=0)
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_goals = ex_observations
        if config['discrete']:
            action_dim = int(np.asarray(ex_actions).max()) + 1
        else:
            action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['actor'] = GCEncoder(concat_encoder=encoder_module())

        # The original MLP/encoder definitions are retained per member.
        # Even N=1 has a leading ensemble axis, simplifying all loss shapes.
        value_module = ensemblize(PairedGCValue, config['ensemble_size'])
        value_def = value_module(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            encoder_name=config['encoder'],
        )
        critic_def = value_module(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            encoder_name=config['encoder'],
            discrete_action_dim=action_dim if config['discrete'] else None,
        )

        if config['discrete']:
            actor_def = GCDiscreteActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                gc_encoder=encoders.get('actor'),
            )
        else:
            actor_def = GCActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                state_dependent_std=False,
                const_std=config['const_std'],
                gc_encoder=encoders.get('actor'),
            )

        network_info = dict(
            value=(value_def, (ex_observations, ex_goals)),
            critic=(critic_def, (ex_observations, ex_goals, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_goals, ex_actions)),
            actor=(actor_def, (ex_observations, ex_goals)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        params = unfreeze(network_def.init(init_rng, **network_args)['params'])
        params['modules_target_critic'] = copy.deepcopy(params['modules_critic'])
        # Initialize the original network first, preserving Q/V/actor initialization.
        # Both actors have the same architecture, so the extra actor starts at the
        # same weights but has its own module, parameter subtree and Adam moments.
        # Deep-copying the actor definition also separates visual encoders.
        if config['actor_loss'] == 'both':
            network_def = ModuleDict({**networks, 'actor_awr': copy.deepcopy(actor_def)})
            params['modules_actor_awr'] = copy.deepcopy(params['modules_actor'])
        # Same target initialization and zero Adam moments as the original.
        network = DDGCIQLTrainState.create(network_def, freeze(params), tx=network_tx)

        delayed_params = freeze({
            'modules_target_critic': network.params['modules_target_critic'],
            'modules_value': network.params['modules_value'],
        })
        return cls(rng, network=network, delayed_params=delayed_params,
                   filter_indices=filter_indices, config=flax.core.FrozenDict(**config))


# -----------------------------------------------------------------------------
# Checkpointing
# -----------------------------------------------------------------------------


def config_to_agent_config(config: TrainConfig) -> Dict[str, Any]:
    agent_config = dict(
        agent_name="ddgciql",
        lr=float(config.lr if config.lr is not None else config.actor_learning_rate),
        batch_size=int(config.batch_size),
        actor_hidden_dims=tuple(config.actor_hidden_dims or (config.hidden_dim,) * config.actor_n_hiddens),
        value_hidden_dims=tuple(config.value_hidden_dims or (config.hidden_dim,) * config.critic_n_hiddens),
        layer_norm=bool(config.layer_norm if config.layer_norm is not None else config.critic_ln),
        discount=float(config.discount),
        tau=float(config.tau),
        expectile=float(config.expectile),
        ensemble_size=config.ensemble_size if config.ensemble_size is not None else config.num_critics,
        delayed_update_period=config.delayed_update_period,
        actor_loss=config.actor_loss,
        alpha=float(config.alpha),
        const_std=bool(config.const_std),
        discrete=bool(config.discrete),
        encoder=config.encoder,
        dataset_class=config.dataset_class,
        value_p_curgoal=config.value_p_curgoal,
        value_p_trajgoal=config.value_p_trajgoal,
        value_p_randomgoal=config.value_p_randomgoal,
        value_geom_sample=config.value_geom_sample,
        actor_p_curgoal=config.actor_p_curgoal,
        actor_p_trajgoal=config.actor_p_trajgoal,
        actor_p_randomgoal=config.actor_p_randomgoal,
        actor_geom_sample=config.actor_geom_sample,
        gc_negative=config.gc_negative,
        p_aug=config.p_aug,
        frame_stack=config.frame_stack,
    )
    # Preserve the original GC-IQL alpha resolution for single and dual modes.
    if config.actor_loss == "both" or config.awr_alpha is not None:
        agent_config["awr_alpha"] = float(config.awr_alpha if config.awr_alpha is not None else 3.0)
    if config.actor_loss == "both" or config.ddpgbc_alpha is not None:
        agent_config["ddpgbc_alpha"] = float(config.ddpgbc_alpha if config.ddpgbc_alpha is not None else config.alpha)
    return agent_config


def make_checkpoint_payload(agent: DDGCIQLAgent, config: TrainConfig) -> Dict[str, Any]:
    return {
        "agent": serialization.to_state_dict(agent),
        "config": asdict(config),
    }


def save_checkpoint(checkpoint_path, agent: DDGCIQLAgent, config: TrainConfig, log_wandb: bool) -> None:
    save_pickle(checkpoint_path, make_checkpoint_payload(agent=agent, config=config))
    if log_wandb and wandb.run is not None:
        try:
            wandb.save(str(checkpoint_path), policy="now")
        except Exception as exc:
            print(f"Warning: local checkpoint saved, but W&B upload failed: {exc}")


def restore_agent(agent: DDGCIQLAgent, state: Any) -> DDGCIQLAgent:
    """Restore all Q/V, actor, optimizer and delayed-filter state; reject incompatible shapes."""
    restored = serialization.from_state_dict(agent, state)
    for name, expected, actual in (
        ('network parameters', agent.network.params, restored.network.params),
        ('optimizer state', agent.network.opt_state, restored.network.opt_state),
        ('delayed parameters', agent.delayed_params, restored.delayed_params),
        ('filter indices', agent.filter_indices, restored.filter_indices),
    ):
        expected_leaves, expected_tree = jax.tree_util.tree_flatten(expected)
        actual_leaves, actual_tree = jax.tree_util.tree_flatten(actual)
        if expected_tree != actual_tree or any(np.shape(a) != np.shape(b) for a, b in zip(expected_leaves, actual_leaves)):
            raise ValueError(f'Incompatible DD-GC-IQL checkpoint {name}; check ensemble size and actor mode.')
    completed_updates = int(jax.device_get(restored.network.step)) - 1
    expected_indices = scheduled_filter_indices(
        agent.config['ensemble_size'], completed_updates // agent.config['delayed_update_period']
    )
    if not np.array_equal(jax.device_get(restored.filter_indices), jax.device_get(expected_indices)):
        raise ValueError('Checkpoint filter indices do not match the cross-only schedule; '
                         'check the delayed update period or start a new run.')
    return restored


def load_checkpoint(agent: DDGCIQLAgent, checkpoint_path: Union[str, Path]) -> DDGCIQLAgent:
    checkpoint = load_pickle(checkpoint_path)
    state = checkpoint["agent"] if isinstance(checkpoint, dict) and "agent" in checkpoint else checkpoint
    return restore_agent(agent, state)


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
    if TrainingCheckpointManager is None:
        raise ImportError("Training requires your existing algorithms.uk_offline.common.checkpointing module.")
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
            checkpoint_type="ddgciql_jax_training_progress",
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
    gc_env_name, alias_task_id = resolve_goal_env(config.env)
    eval_env, train_dataset, val_dataset = make_env_and_datasets(
        config.env, frame_stack=config.frame_stack, action_clip_eps=config.action_clip_eps,
        eval_singletask_env=config.eval_singletask_env,
    )
    task_infos = eval_env.unwrapped.task_infos if hasattr(eval_env.unwrapped, "task_infos") else eval_env.task_infos
    if config.eval_task_id is not None and alias_task_id is not None and config.eval_task_id != alias_task_id:
        raise ValueError("--eval_task_id conflicts with the singletask alias.")
    task_id = config.eval_task_id if config.eval_task_id is not None else alias_task_id
    task_ids = [task_id] if task_id is not None else list(range(1, len(task_infos) + 1))
    if not task_ids or any(not 1 <= t <= len(task_infos) for t in task_ids):
        raise ValueError(f"Invalid evaluation task IDs {task_ids}; env has {len(task_infos)} tasks.")
    if config.discrete != isinstance(eval_env.action_space, gymnasium.spaces.Discrete):
        raise ValueError("The discrete flag must match the environment's action space.")
    agent_config = config_to_agent_config(config)
    replay_buffer = GCDataset(train_dataset, agent_config, preprocess_frame_stack=config.preprocess_frame_stack)
    if val_dataset is not None:
        val_dataset = GCDataset(val_dataset, agent_config, preprocess_frame_stack=config.preprocess_frame_stack)
    print("---------------------------------------")
    print(f"Training {ALGORITHM_NAME}-JAX, Env: {config.env}, Seed: {config.seed}")
    print(f"Goal-conditioned dataset: {gc_env_name}; evaluation task IDs: {task_ids}")
    print(f"Evaluation protocol: {'single-task' if config.eval_singletask_env else 'official goal-conditioned'}")
    print(f"DD-GC-IQL: N={agent_config['ensemble_size']}, delayed_period={agent_config['delayed_update_period']}, "
          "filter=cross")
    if config.actor_loss == "both":
        print(f"Dual actors: AWR alpha={agent_config['awr_alpha']}, DDPG+BC alpha={agent_config['ddpgbc_alpha']}")
    print("---------------------------------------")
    set_seed(config.seed)
    example_batch = replay_buffer.sample(1)
    if config.discrete:
        example_batch["actions"] = np.full_like(example_batch["actions"], eval_env.action_space.n - 1)
    agent = DDGCIQLAgent.create(config.seed, example_batch["observations"], example_batch["actions"], agent_config)
    agent = tree_to_device(agent, jax_device)

    # Explicit load_model initializes a new run; automatic resume restores progress and timestep below.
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
        # complete() also saves this as recoverable progress before final I/O.
        return _progress_state()

    def _load_progress_state(payload):
        nonlocal agent, training_timestep
        raw_agent = payload["agent"] if isinstance(payload, dict) and "agent" in payload else payload
        agent = restore_agent(agent, raw_agent)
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
    # The legacy best checkpoint follows the primary actor. Track AWR separately
    # from the persisted eval log, so resuming does not reset its best score.
    best_awr_metric_mean = max((actor_eval_metric(log, "awr") for log in eval_logs), default=-np.inf) if config.actor_loss == "both" else -np.inf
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

    step_committed = True
    try:
        for i in trange(start_timestep + 1, int(config.max_timesteps) + 1, desc=f"{ALGORITHM_NAME} Training"):
            step_committed = False
            batch = replay_buffer.sample(int(config.batch_size))
            agent, update_info = agent.update(tree_to_device(batch, jax_device))
            training_timestep = int(i)
            last_update_info = {k: float(jax.device_get(v)) for k, v in update_info.items()}

            if i % int(config.log_every) == 0:
                train_metrics = {f"training/{k}": v for k, v in last_update_info.items()}
                if val_dataset is not None:
                    val_batch = val_dataset.sample(int(config.batch_size))
                    _, val_info = agent.total_loss(tree_to_device(val_batch, jax_device), grad_params=None)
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
                eval_log = {"timestep": int(i), **evaluate_tasks(agent, eval_env, config, task_ids)}

                upsert_eval_log(eval_logs, eval_log)
                print(
                    f"Evaluation over {len(task_ids)} task(s) × {config.n_episodes} episodes: "
                    f"reward={eval_log['eval/reward_mean']:.3f} ± {eval_log['eval/reward_std']:.3f}, "
                    f"d4rl_normalized={eval_log['eval/d4rl_normalized_score_mean']:.3f}, "
                    f"success_rate={eval_log['eval/success_rate']:.3f} ± {eval_log['eval/success_std']:.3f}"
                )
                if config.actor_loss == "both":
                    print(
                        f"DDPG+BC success_rate={eval_log['eval/ddpgbc/success_rate']:.3f} | "
                        f"AWR success_rate={eval_log['eval/awr/success_rate']:.3f} "
                        f"({config.n_episodes} episodes per task per actor)"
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
                    if config.actor_loss == "both":
                        awr_metric = actor_eval_metric(eval_log, "awr")
                        if np.isfinite(awr_metric) and awr_metric > best_awr_metric_mean:
                            best_awr_metric_mean = awr_metric
                            save_checkpoint(
                                os.path.join(config.checkpoints_path, "best_checkpoint_awr.pkl"),
                                agent=agent,
                                config=config,
                                log_wandb=config.log_wandb,
                            )

            step_committed = True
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
            if step_committed and evaluation_complete:
                checkpoint_manager.save_progress(
                    timestep=interrupted_timestep,
                    trainer_state=_progress_state(),
                    eval_logs=eval_logs,
                    status="interrupted",
                )
                print(f"Saved interrupted checkpoint at timestep {interrupted_timestep}.")
            else:
                print(
                    "A training/evaluation step was interrupted before it was committed; "
                    "retaining the previous safe checkpoint so evaluation cannot be skipped."
                )
        raise
    finally:
        try:
            eval_env.close()
        except Exception as exc:
            print(f"Warning: environment close failed: {exc}")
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


# Original OGBench source license:
# The MIT License (MIT)
#
# Copyright (c) 2024 OGBench Authors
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
