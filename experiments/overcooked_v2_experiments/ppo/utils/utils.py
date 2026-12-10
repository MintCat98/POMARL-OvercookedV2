from datetime import datetime
from pathlib import Path
import os
import jax
import jax.numpy as jnp


def fov_tag(env_kwargs) -> str:
    """Short label of the observation and action setup, for run and directory names.

    Gives "avs-2" or "avs-full" for the square view, "cone-inf" or "cone-3" for a fov
    with unlimited or limited depth, and appends "-turn" when turn actions are on,
    "-mem-inf" or "-mem-10" for last-seen memory, "-stack-4" for a frame stack, "-cd"
    for the timer countdown, "-act" when the partner's action is observed and
    "-constmem" when the full view carries the constant memory channels.
    """

    def _is_unlimited(value) -> bool:
        return value is None or str(value).strip().lower() in ("inf", "infinity", ".inf")

    fov = env_kwargs.get("fov", None)
    if fov is not None:
        distance = env_kwargs.get("fov_distance", None)
        depth = "inf" if _is_unlimited(distance) else int(distance)
        tag = f"{getattr(fov, 'value', fov)}-{depth}"
    else:
        agent_view_size = env_kwargs.get("agent_view_size", None)
        tag = f"avs-{agent_view_size}" if agent_view_size is not None else "avs-full"

    if env_kwargs.get("turn_actions", False):
        tag += "-turn"

    memory = env_kwargs.get("memory", None)
    if memory is not None:
        horizon = env_kwargs.get("memory_horizon", None)
        steps = "inf" if _is_unlimited(horizon) else int(horizon)
        kind = "stack" if getattr(memory, "value", memory) == "frame_stack" else "mem"
        tag += f"-{kind}-{steps}"

    if env_kwargs.get("memory_countdown", False):
        tag += "-cd"
    if env_kwargs.get("observe_partner_action", False):
        tag += "-act"
    if env_kwargs.get("constant_memory_channels", False):
        tag += "-constmem"

    return tag


def get_run_base_dir(run_id: str, config) -> str:
    optional_prefix = config.get("OPTIONAL_PREFIX", "")

    layout_name = config["env"]["ENV_KWARGS"]["layout"]

    results_dir = "runs"
    if optional_prefix != "":
        results_dir = os.path.join(results_dir, optional_prefix)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    avs_str = fov_tag(config["env"]["ENV_KWARGS"])

    if "FCP" in config:
        dir = Path(config["FCP"])
        f = dir.name
        run_dir = os.path.join(results_dir, f"FCP_{f}_{run_id}_{timestamp}")
    else:
        run_dir = os.path.join(
            results_dir, f"{timestamp}_{run_id}_{layout_name}_{avs_str}"
        )
    os.makedirs(run_dir, exist_ok=True)

    print("run_dir", run_dir)

    return Path(run_dir)


def combine_first_two_tree_dim(tree):
    return jax.tree_util.tree_map(lambda x: jnp.reshape(x, (-1,) + x.shape[2:]), tree)


def get_num_devices():
    num_devices = 1

    try:
        devices = jax.devices("gpu")
        if devices:
            num_devices = len(devices)
            print(f"GPU is available! Using {num_devices} GPUs.")
        else:
            print("No GPU found, falling back to CPU.")
    except RuntimeError as e:
        print("Warning: Falling back to CPU.")

    return num_devices
