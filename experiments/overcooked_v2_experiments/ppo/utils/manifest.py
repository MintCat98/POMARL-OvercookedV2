"""Record what identifies a training run next to its checkpoints.

A run directory holds one policy per training key. The manifest names the key behind
each `run_<i>`, the code revisions, the size of the model and its input, and the number
of environment steps that the trainer really takes.
"""

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from overcooked_v2_experiments.ppo.models.model import (
    get_actor_critic,
    initialize_carry,
)

MANIFEST_NAME = "run_manifest.json"
METRICS_NAME = "training_metrics.npz"


def training_keys(seed: int, num_runs: int) -> List[List[int]]:
    """The JAX key of each run, split from the seed in the same way as run.single_run.

    The keys depend on both arguments: splitting the same seed into more runs gives
    different keys, so extending an experiment needs a new seed and not a larger count.
    """
    keys = jax.random.split(jax.random.PRNGKey(seed), num_runs)
    return np.asarray(keys).tolist()


def _git_revision(directory: Path) -> Optional[Dict[str, Any]]:
    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(directory), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    try:
        return {
            "root": _git("rev-parse", "--show-toplevel"),
            "commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return None


def model_summary(config: Dict) -> Dict[str, Any]:
    """Input shape, action count and parameter counts of the configured model."""
    env_config = config["env"]
    env = jaxmarl.make(env_config["ENV_NAME"], **env_config["ENV_KWARGS"])
    obs_shape = tuple(int(size) for size in env.observation_space().shape)

    network = get_actor_critic(config)
    # The networks take a time and a batch axis in front.
    init_x = (jnp.zeros((1, 1, *obs_shape)), jnp.zeros((1, 1)))
    hstate = initialize_carry(config, 1)
    params = network.init(jax.random.PRNGKey(0), hstate, init_x)
    _, captured = network.apply(params, hstate, init_x, capture_intermediates=True)

    def _count(tree: Any) -> int:
        return int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(tree)))

    # The encoder is the first module, CNN_0 or CNNSimple_0.
    encoder = next(name for name in params["params"] if name.startswith("CNN"))
    encoder_out = captured["intermediates"][encoder]["__call__"][0]

    return {
        "model_type": config["model"]["TYPE"],
        "observation_shape": list(obs_shape),
        "num_actions": int(env.action_space().n),
        "encoder": encoder,
        # Without the time and batch axes.
        "encoder_output_size": int(encoder_out.shape[-1]),
        "num_parameters": _count(params),
        "num_parameters_by_module": {
            name: _count(module) for name, module in params["params"].items()
        },
    }


def write_run_manifest(config: Dict, run_base_dir: Path) -> Path:
    """Write the manifest and the resolved config of a run that is about to start."""
    run_base_dir = Path(run_base_dir)
    model = config["model"]
    seed, num_runs = config["SEED"], config["NUM_SEEDS"]

    steps_per_update = int(model["NUM_STEPS"]) * int(model["NUM_ENVS"])
    # The trainer only takes whole rollouts, see make_train.
    num_updates = int(model["TOTAL_TIMESTEPS"] // model["NUM_STEPS"] // model["NUM_ENVS"])

    manifest = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "started_at_unix": time.time(),
        "seed": seed,
        "num_runs": num_runs,
        # run_<i> in this directory was trained from key i.
        "training_keys": {
            f"run_{idx}": key for idx, key in enumerate(training_keys(seed, num_runs))
        },
        "num_updates": num_updates,
        "env_steps": num_updates * steps_per_update,
        "requested_env_steps": int(model["TOTAL_TIMESTEPS"]),
        "model": model_summary(config),
        "revisions": {
            "experiments": _git_revision(Path(__file__).resolve().parent),
            "working_directory": _git_revision(Path.cwd()),
        },
        "devices": [str(device) for device in jax.devices()],
        "config": config,
    }

    path = run_base_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return path


def finish_run_manifest(run_base_dir: Path) -> None:
    """Add the wall-clock duration once training and checkpointing data are back."""
    path = Path(run_base_dir) / MANIFEST_NAME
    manifest = json.loads(path.read_text())
    manifest["elapsed_seconds"] = round(time.time() - manifest["started_at_unix"], 1)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def save_training_metrics(metrics: Dict, run_base_dir: Path) -> Path:
    """Store the per-update training metrics, so that learning curves do not depend on
    the experiment tracker.

    Every array has the axes (run, update). Nested metrics get a "/" in their name.
    """
    flat = {}

    def _flatten(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for name, child in value.items():
                _flatten(f"{prefix}/{name}" if prefix else name, child)
        else:
            flat[prefix] = np.asarray(value)

    _flatten("", metrics)

    path = Path(run_base_dir) / METRICS_NAME
    np.savez_compressed(path, **flat)
    return path
