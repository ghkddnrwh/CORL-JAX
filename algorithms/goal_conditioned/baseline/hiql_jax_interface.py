# HIQL from OGBench commit 6eda27402c69681cfe584cc9f3a3fe2a24ec9163.
# Official HIQL + user-style FQL/IQL experiment interface; offline training only.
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


ALGORITHM_NAME = "HIQL"
ALGORITHM_FULL_NAME = "OGBench Hierarchical Implicit Q-Learning with user-style experiment plumbing"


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
    hyperparams_path: Optional[str] = "hyperparams/goal_conditioned/hiql_jax.yml"
    use_hyperparams: bool = True
    dataset_name: Optional[str] = None

    # OGBench dataset / environment options.
    batch_size: int = 1024
    normalize_states: bool = False  # Kept for interface compatibility; OGBench HIQL does not use it.
    normalize_reward: bool = False  # Kept for interface compatibility; OGBench HIQL does not use it.
    action_clip_eps: Optional[float] = None  # Official HIQL does not clip dataset actions.
    frame_stack: Optional[int] = None
    p_aug: Optional[float] = 0.0

    # Official OGBench HIQL parameters.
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
    expectile: float = 0.7
    low_alpha: float = 3.0   # Low-level AWR inverse temperature.
    high_alpha: float = 3.0  # High-level AWR inverse temperature.
    subgoal_steps: int = 25
    rep_dim: int = 10
    low_actor_rep_grad: bool = False  # True in official visual experiments.
    const_std: bool = True  # Unit std; False learns a state-independent log_std.
    encoder: Optional[str] = None
    discrete: bool = False

    # Official HGCDataset hierarchical goal sampling and reward relabeling.
    dataset_class: str = "HGCDataset"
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
    group: str = "HIQL-JAX"
    name: str = "HIQL-JAX"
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


def refresh_algorithm_names(config: TrainConfig) -> None:
    config.project = "ORL-SMOOTH"
    config.group = f"{ALGORITHM_NAME}-JAX"
    config.name = f"{ALGORITHM_NAME}-JAX-{config.env}"


def validate_config(config: TrainConfig) -> None:
    if config.mode != "train":
        raise NotImplementedError("HIQL supports mode='train' only; actor_refit is not part of the official HIQL implementation.")
    assert config.batch_size > 0
    assert config.eval_freq > 0
    assert config.n_episodes > 0
    assert config.max_timesteps >= 0
    assert config.log_every > 0
    assert config.checkpoint_freq > 0
    assert 0.0 <= config.discount <= 1.0
    assert 0.0 <= config.tau <= 1.0
    assert 0.0 < config.expectile < 1.0
    assert isinstance(config.subgoal_steps, int) and config.subgoal_steps > 0
    assert isinstance(config.rep_dim, int) and config.rep_dim > 0
    assert all(np.isfinite(x) and x >= 0 for x in (config.low_alpha, config.high_alpha))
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
    assert config.dataset_class == "HGCDataset", "HIQL uses HGCDataset."
    for prefix in ("value", "actor"):
        probs = [getattr(config, f"{prefix}_p_{suffix}") for suffix in ("curgoal", "trajgoal", "randomgoal")]
        assert all(np.isfinite(p) and 0 <= p <= 1 for p in probs) and np.isclose(sum(probs), 1.0)
    if config.value_geom_sample or config.actor_geom_sample:
        assert config.discount < 1.0, "Geometric goal sampling requires discount < 1."
    assert config.actor_p_curgoal == 0.0, "HGCDataset samples high-level goals from future/random states only."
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
            "Warning: official HIQL uses one shared Adam optimizer. "
            f"Using lr={config.lr}; critic_learning_rate={config.critic_learning_rate} is ignored."
        )
    if config.normalize_states or config.normalize_reward:
        print("Warning: normalization is not used in official HIQL; normalize_states and normalize_reward are ignored.")
    if config.action_clip_eps is not None:
        print("Warning: action_clip_eps changes official HIQL training data; default is None.")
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
        print(f"Ignored unknown hyperparameter keys for HIQL: {', '.join(skipped_unknown)}")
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


@dataclasses.dataclass
class HGCDataset(GCDataset):
    """Dataset class for hierarchical goal-conditioned RL.

    This class extends GCDataset to support high-level actor goals and prediction targets. It reads the following
    additional key from the config:
    - subgoal_steps: Subgoal steps (i.e., the number of steps to reach the low-level goal).
    """

    def sample(self, batch_size, idxs=None, evaluation=False):
        """Sample a batch of transitions with goals.

        This method samples a batch of transitions with goals from the dataset. The goals are stored in the keys
        'value_goals', 'low_actor_goals', 'high_actor_goals', and 'high_actor_targets'. It also computes the 'rewards'
        and 'masks' based on the indices of the goals.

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

        # Sample value goals.
        value_goal_idxs = self.sample_goals(
            idxs,
            self.config['value_p_curgoal'],
            self.config['value_p_trajgoal'],
            self.config['value_p_randomgoal'],
            self.config['value_geom_sample'],
        )
        batch['value_goals'] = self.get_observations(value_goal_idxs)

        successes = (idxs == value_goal_idxs).astype(float)
        batch['masks'] = 1.0 - successes
        batch['rewards'] = successes - (1.0 if self.config['gc_negative'] else 0.0)

        # Set low-level actor goals.
        final_state_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        low_goal_idxs = np.minimum(idxs + self.config['subgoal_steps'], final_state_idxs)
        batch['low_actor_goals'] = self.get_observations(low_goal_idxs)

        # Sample high-level actor goals and set prediction targets.
        # High-level future goals.
        if self.config['actor_geom_sample']:
            # Geometric sampling.
            offsets = np.random.geometric(p=1 - self.config['discount'], size=batch_size)  # in [1, inf)
            high_traj_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
        else:
            # Uniform sampling.
            distances = np.random.rand(batch_size)  # in [0, 1)
            high_traj_goal_idxs = np.round(
                (np.minimum(idxs + 1, final_state_idxs) * distances + final_state_idxs * (1 - distances))
            ).astype(int)
        high_traj_target_idxs = np.minimum(idxs + self.config['subgoal_steps'], high_traj_goal_idxs)

        # High-level random goals.
        high_random_goal_idxs = self.dataset.get_random_idxs(batch_size)
        high_random_target_idxs = np.minimum(idxs + self.config['subgoal_steps'], final_state_idxs)

        # Pick between high-level future goals and random goals.
        pick_random = np.random.rand(batch_size) < self.config['actor_p_randomgoal']
        high_goal_idxs = np.where(pick_random, high_random_goal_idxs, high_traj_goal_idxs)
        high_target_idxs = np.where(pick_random, high_random_target_idxs, high_traj_target_idxs)

        batch['high_actor_goals'] = self.get_observations(high_goal_idxs)
        batch['high_actor_targets'] = self.get_observations(high_target_idxs)

        if self.config['p_aug'] is not None and not evaluation:
            if np.random.rand() < self.config['p_aug']:
                self.augment(
                    batch,
                    [
                        'observations',
                        'next_observations',
                        'value_goals',
                        'low_actor_goals',
                        'high_actor_goals',
                        'high_actor_targets',
                    ],
                )

        return batch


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
        raise ValueError("Oracle goal representations are not supported by the official HIQL/HGCDataset path.")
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
            raise ValueError("HIQL requires the official compact dataset with valids.")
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


def evaluate(agent, env, task_id, num_eval_episodes=50, eval_temperature=0.0, eval_gaussian=None):
    """Official evaluation policy/goal protocol, with user-style episode statistics."""
    actor_fn = supply_rng(agent.sample_actions, rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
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


def evaluate_tasks(agent, env, config, task_ids):
    """Mean of task successes (equal episodes per task), plus existing eval log keys."""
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
                                      config.eval_temperature, config.eval_gaussian)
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


# -----------------------------------------------------------------------------
# Official OGBench HIQL networks, encoder, TrainState and agent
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


class HIQLTrainState(flax.struct.PyTreeNode):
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


class LengthNormalize(nn.Module):
    """Length normalization layer.

    It normalizes the input along the last dimension to have a length of sqrt(dim).
    """

    @nn.compact
    def __call__(self, x):
        return x / jnp.linalg.norm(x, axis=-1, keepdims=True) * jnp.sqrt(x.shape[-1])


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
class HIQLAgent(flax.struct.PyTreeNode):
    """Hierarchical implicit Q-learning (HIQL) agent."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)

    def value_loss(self, batch, grad_params):
        """Compute the IVL value loss.

        This value loss is similar to the original IQL value loss, but involves additional tricks to stabilize training.
        For example, when computing the expectile loss, we separate the advantage part (which is used to compute the
        weight) and the difference part (which is used to compute the loss), where we use the target value function to
        compute the former and the current value function to compute the latter. This is similar to how double DQN
        mitigates overestimation bias.
        """
        (next_v1_t, next_v2_t) = self.network.select('target_value')(batch['next_observations'], batch['value_goals'])
        next_v_t = jnp.minimum(next_v1_t, next_v2_t)
        q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v_t

        (v1_t, v2_t) = self.network.select('target_value')(batch['observations'], batch['value_goals'])
        v_t = (v1_t + v2_t) / 2
        adv = q - v_t

        q1 = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v1_t
        q2 = batch['rewards'] + self.config['discount'] * batch['masks'] * next_v2_t
        (v1, v2) = self.network.select('value')(batch['observations'], batch['value_goals'], params=grad_params)
        v = (v1 + v2) / 2

        value_loss1 = self.expectile_loss(adv, q1 - v1, self.config['expectile']).mean()
        value_loss2 = self.expectile_loss(adv, q2 - v2, self.config['expectile']).mean()
        value_loss = value_loss1 + value_loss2

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
        }

    def low_actor_loss(self, batch, grad_params):
        """Compute the low-level actor loss."""
        v1, v2 = self.network.select('value')(batch['observations'], batch['low_actor_goals'])
        nv1, nv2 = self.network.select('value')(batch['next_observations'], batch['low_actor_goals'])
        v = (v1 + v2) / 2
        nv = (nv1 + nv2) / 2
        adv = nv - v

        exp_a = jnp.exp(adv * self.config['low_alpha'])
        exp_a = jnp.minimum(exp_a, 100.0)

        # Compute the goal representations of the subgoals.
        goal_reps = self.network.select('goal_rep')(
            jnp.concatenate([batch['observations'], batch['low_actor_goals']], axis=-1),
            params=grad_params,
        )
        if not self.config['low_actor_rep_grad']:
            # Stop gradients through the goal representations.
            goal_reps = jax.lax.stop_gradient(goal_reps)
        dist = self.network.select('low_actor')(batch['observations'], goal_reps, goal_encoded=True, params=grad_params)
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

    def high_actor_loss(self, batch, grad_params):
        """Compute the high-level actor loss."""
        v1, v2 = self.network.select('value')(batch['observations'], batch['high_actor_goals'])
        nv1, nv2 = self.network.select('value')(batch['high_actor_targets'], batch['high_actor_goals'])
        v = (v1 + v2) / 2
        nv = (nv1 + nv2) / 2
        adv = nv - v

        exp_a = jnp.exp(adv * self.config['high_alpha'])
        exp_a = jnp.minimum(exp_a, 100.0)

        dist = self.network.select('high_actor')(batch['observations'], batch['high_actor_goals'], params=grad_params)
        target = self.network.select('goal_rep')(
            jnp.concatenate([batch['observations'], batch['high_actor_targets']], axis=-1)
        )
        log_prob = dist.log_prob(target)

        actor_loss = -(exp_a * log_prob).mean()

        return actor_loss, {
            'actor_loss': actor_loss,
            'adv': adv.mean(),
            'bc_log_prob': log_prob.mean(),
            'mse': jnp.mean((dist.mode() - target) ** 2),
            'std': jnp.mean(dist.scale_diag),
        }

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}

        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v

        low_actor_loss, low_actor_info = self.low_actor_loss(batch, grad_params)
        for k, v in low_actor_info.items():
            info[f'low_actor/{k}'] = v

        high_actor_loss, high_actor_info = self.high_actor_loss(batch, grad_params)
        for k, v in high_actor_info.items():
            info[f'high_actor/{k}'] = v

        loss = value_loss + low_actor_loss + high_actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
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
        new_network = self.target_update(new_network, 'value')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor.

        It first queries the high-level actor to obtain subgoal representations, and then queries the low-level actor
        to obtain raw actions.
        """
        high_seed, low_seed = jax.random.split(seed)

        high_dist = self.network.select('high_actor')(observations, goals, temperature=temperature)
        goal_reps = high_dist.sample(seed=high_seed)
        goal_reps = goal_reps / jnp.linalg.norm(goal_reps, axis=-1, keepdims=True) * jnp.sqrt(goal_reps.shape[-1])

        low_dist = self.network.select('low_actor')(observations, goal_reps, goal_encoded=True, temperature=temperature)
        actions = low_dist.sample(seed=low_seed)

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
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_goals = ex_observations
        if config['discrete']:
            action_dim = int(np.asarray(ex_actions).max()) + 1
        else:
            action_dim = ex_actions.shape[-1]

        # Define (state-dependent) subgoal representation phi([s; g]) that outputs a length-normalized vector.
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            goal_rep_seq = [encoder_module()]
        else:
            goal_rep_seq = []
        goal_rep_seq.append(
            MLP(
                hidden_dims=(*config['value_hidden_dims'], config['rep_dim']),
                activate_final=False,
                layer_norm=config['layer_norm'],
            )
        )
        goal_rep_seq.append(LengthNormalize())
        goal_rep_def = nn.Sequential(goal_rep_seq)

        # Define the encoders that handle the inputs to the value and actor networks.
        # The subgoal representation phi([s; g]) is trained by the parameterized value function V(s, phi([s; g])).
        # The high-level actor predicts the subgoal representation phi([s; w]) for subgoal w given s and g.
        # The low-level actor predicts actions given the current state s and the subgoal representation phi([s; w]).
        if config['encoder'] is not None:
            # Pixel-based environments require visual encoders for state inputs, in addition to the pre-defined shared
            # encoder for subgoal representations.

            # Value: V(encoder^V(s), phi([s; g]))
            value_encoder_def = GCEncoder(state_encoder=encoder_module(), concat_encoder=goal_rep_def)
            target_value_encoder_def = GCEncoder(state_encoder=encoder_module(), concat_encoder=goal_rep_def)
            # Low-level actor: pi^l(. | encoder^l(s), phi([s; w]))
            low_actor_encoder_def = GCEncoder(state_encoder=encoder_module(), concat_encoder=goal_rep_def)
            # High-level actor: pi^h(. | encoder^h([s; g]))
            high_actor_encoder_def = GCEncoder(concat_encoder=encoder_module())
        else:
            # State-based environments only use the pre-defined shared encoder for subgoal representations.

            # Value: V(s, phi([s; g]))
            value_encoder_def = GCEncoder(state_encoder=Identity(), concat_encoder=goal_rep_def)
            target_value_encoder_def = GCEncoder(state_encoder=Identity(), concat_encoder=goal_rep_def)
            # Low-level actor: pi^l(. | s, phi([s; w]))
            low_actor_encoder_def = GCEncoder(state_encoder=Identity(), concat_encoder=goal_rep_def)
            # High-level actor: pi^h(. | s, g) (i.e., no encoder)
            high_actor_encoder_def = None

        # Define value and actor networks.
        value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            ensemble=True,
            gc_encoder=value_encoder_def,
        )
        target_value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            ensemble=True,
            gc_encoder=target_value_encoder_def,
        )

        if config['discrete']:
            low_actor_def = GCDiscreteActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                gc_encoder=low_actor_encoder_def,
            )
        else:
            low_actor_def = GCActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                state_dependent_std=False,
                const_std=config['const_std'],
                gc_encoder=low_actor_encoder_def,
            )

        high_actor_def = GCActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=config['rep_dim'],
            state_dependent_std=False,
            const_std=config['const_std'],
            gc_encoder=high_actor_encoder_def,
        )

        network_info = dict(
            goal_rep=(goal_rep_def, (jnp.concatenate([ex_observations, ex_goals], axis=-1))),
            value=(value_def, (ex_observations, ex_goals)),
            target_value=(target_value_def, (ex_observations, ex_goals)),
            low_actor=(low_actor_def, (ex_observations, ex_goals)),
            high_actor=(high_actor_def, (ex_observations, ex_goals)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        # Keep goal_rep as a shared module, exactly as in official HIQL.
        # Copy only the target value subtree; Adam's initial moments are all zero.
        params = unfreeze(network_params)
        params['modules_target_value'] = params['modules_value']
        network = HIQLTrainState.create(network_def, freeze(params), tx=network_tx)

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


# -----------------------------------------------------------------------------
# Checkpointing
# -----------------------------------------------------------------------------


def config_to_agent_config(config: TrainConfig) -> Dict[str, Any]:
    validate_config(config)
    return dict(
        agent_name="hiql",
        lr=float(config.lr if config.lr is not None else config.actor_learning_rate),
        batch_size=int(config.batch_size),
        actor_hidden_dims=tuple(config.actor_hidden_dims or (config.hidden_dim,) * config.actor_n_hiddens),
        value_hidden_dims=tuple(config.value_hidden_dims or (config.hidden_dim,) * config.critic_n_hiddens),
        layer_norm=bool(config.layer_norm if config.layer_norm is not None else config.critic_ln),
        discount=float(config.discount),
        tau=float(config.tau),
        expectile=float(config.expectile),
        low_alpha=float(config.low_alpha),
        high_alpha=float(config.high_alpha),
        subgoal_steps=int(config.subgoal_steps),
        rep_dim=int(config.rep_dim),
        low_actor_rep_grad=bool(config.low_actor_rep_grad),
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


def make_checkpoint_payload(agent: HIQLAgent, config: TrainConfig) -> Dict[str, Any]:
    return {
        "agent": serialization.to_state_dict(agent),
        "config": asdict(config),
    }


def save_checkpoint(checkpoint_path, agent: HIQLAgent, config: TrainConfig, log_wandb: bool) -> None:
    save_pickle(checkpoint_path, make_checkpoint_payload(agent=agent, config=config))
    if log_wandb and wandb.run is not None:
        try:
            wandb.save(str(checkpoint_path), policy="now")
        except Exception as exc:
            print(f"Warning: local checkpoint saved, but W&B upload failed: {exc}")


def load_checkpoint(agent: HIQLAgent, checkpoint_path: Union[str, Path]) -> HIQLAgent:
    checkpoint = load_pickle(checkpoint_path)
    state = checkpoint["agent"] if isinstance(checkpoint, dict) and "agent" in checkpoint else checkpoint
    restored = serialization.from_state_dict(agent, state)
    expected, expected_tree = jax.tree_util.tree_flatten(agent.network.params)
    actual, actual_tree = jax.tree_util.tree_flatten(restored.network.params)
    if expected_tree != actual_tree or any(np.shape(a) != np.shape(b) for a, b in zip(expected, actual)):
        raise ValueError("Checkpoint parameter shapes do not match the configured HIQL networks.")
    return restored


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
            checkpoint_type="hiql_jax_training_progress",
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
    replay_buffer = HGCDataset(train_dataset, agent_config, preprocess_frame_stack=config.preprocess_frame_stack)
    if val_dataset is not None:
        val_dataset = HGCDataset(val_dataset, agent_config, preprocess_frame_stack=config.preprocess_frame_stack)
    print("---------------------------------------")
    print(f"Training {ALGORITHM_NAME}-JAX, Env: {config.env}, Seed: {config.seed}")
    print(f"Goal-conditioned dataset: {gc_env_name}; evaluation task IDs: {task_ids}")
    print(f"Evaluation protocol: {'single-task' if config.eval_singletask_env else 'official goal-conditioned'}")
    print("---------------------------------------")
    set_seed(config.seed)
    example_batch = replay_buffer.sample(1)
    if config.discrete:
        example_batch["actions"] = np.full_like(example_batch["actions"], eval_env.action_space.n - 1)
    agent = HIQLAgent.create(config.seed, example_batch["observations"], example_batch["actions"], agent_config)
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
