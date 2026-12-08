"""Observation memory for agents with a limited field of view.

Two memories give an agent access to what it saw up to `memory_horizon` steps ago:

- last seen: one remembered grid per agent that holds, for every cell, what the agent saw
  there most recently, together with the age of that information in steps.
- frame stack: the agent's raw observations of the last `memory_horizon` steps.

Both keep one entry per observing agent on the leading axis and work on batches of
agents, so the environment calls them without vmap.
"""

import math
from enum import Enum
from typing import Dict, Optional, Tuple, Union

import chex
import jax.numpy as jnp

# Age of a cell the agent has never seen or has forgotten.
UNKNOWN_AGE = -1


class MemoryType(str, Enum):
    LAST_SEEN = "last_seen"
    FRAME_STACK = "frame_stack"


def normalize_memory_horizon(
    horizon: Optional[Union[int, float, str]],
) -> Optional[int]:
    """Turn a configured horizon into a number of steps, or None for no forgetting.

    None, math.inf and "inf" mean that nothing is forgotten. A horizon of 0 keeps
    nothing beyond the current step.
    """
    if horizon is None:
        return None
    if isinstance(horizon, str):
        if horizon.strip().lower() in ("inf", "infinity", ".inf"):
            return None
        raise ValueError(f"Invalid memory_horizon: {horizon!r}")
    if isinstance(horizon, bool):
        raise ValueError(f"Invalid memory_horizon: {horizon!r}")
    if isinstance(horizon, float):
        if math.isinf(horizon) and horizon > 0:
            return None
        # A config system may hand over 10.0 for 10.
        if not horizon.is_integer():
            raise ValueError(f"memory_horizon must be a whole number, got {horizon!r}")
        horizon = int(horizon)
    if not isinstance(horizon, int):
        raise ValueError(f"Invalid memory_horizon: {horizon!r}")
    if horizon < 0:
        raise ValueError(f"memory_horizon must not be negative, got {horizon!r}")

    return horizon


def empty_last_seen(
    visible: chex.Array, others: chex.Array, dynamic: chex.Array
) -> Dict[str, chex.Array]:
    """A memory in which every cell is unknown, shaped like the given observation parts."""
    return {
        "age": jnp.full(visible.shape, UNKNOWN_AGE, dtype=jnp.int32),
        "others": jnp.zeros_like(others),
        "dynamic": jnp.zeros_like(dynamic),
    }


def update_last_seen(
    memory: Dict[str, chex.Array],
    visible: chex.Array,
    others: chex.Array,
    dynamic: chex.Array,
    horizon: Optional[int],
    countdown: Optional[Tuple[int, int]] = None,
) -> Dict[str, chex.Array]:
    """Advance the last-seen memory by one step.

    Cells in sight take their current content at age 0. Cells out of sight keep what
    was seen there and grow one step older, until they pass the horizon and are
    forgotten.

    Args:
        memory: the memory of the previous step, see empty_last_seen.
        visible: boolean array of shape (num_agents, height, width), the cells in sight.
        others: current layers of the other agent, shape (num_agents, height, width, A),
            whose first channel marks its position.
        dynamic: current layers of everything else that changes during an episode,
            shape (num_agents, height, width, D).
        horizon: steps after which unseen information is forgotten, None for never.
        countdown: two channels of the dynamic layers, a timer and a flag. If given,
            a remembered timer keeps running down by one per step while its cell is
            out of sight, and the flag is set in the step it reaches zero. This lets
            an agent that knows how long a process takes follow it without watching.
    """
    age = memory["age"]
    age = jnp.where(visible, 0, jnp.where(age >= 0, age + 1, UNKNOWN_AGE))
    if horizon is not None:
        age = jnp.where(age > horizon, UNKNOWN_AGE, age)

    in_sight = visible[..., None]
    known = (age >= 0)[..., None]

    remembered_dynamic = memory["dynamic"]
    if countdown is not None:
        timer_channel, flag_channel = countdown
        timer = remembered_dynamic[..., timer_channel]
        flag = remembered_dynamic[..., flag_channel]
        remembered_dynamic = (
            remembered_dynamic.at[..., timer_channel]
            .set(jnp.maximum(timer - 1, 0))
            .at[..., flag_channel]
            .set(jnp.where(timer == 1, 1, flag))
        )

    new_dynamic = jnp.where(
        in_sight, dynamic, jnp.where(known, remembered_dynamic, 0)
    )

    # An agent is in one place only: once it is seen again, the trace it left where it
    # was seen before is dropped. A trace also goes when its cell is seen empty, which
    # the overwrite of the cells in sight already covers.
    other_in_sight = jnp.any(visible & (others[..., 0] > 0), axis=(-2, -1))
    keep_trace = known & ~other_in_sight[:, None, None, None]
    new_others = jnp.where(in_sight, others, jnp.where(keep_trace, memory["others"], 0))

    return {"age": age, "others": new_others, "dynamic": new_dynamic}


def age_feature(age: chex.Array, scale: int) -> chex.Array:
    """Age of remembered information as a value in [0, 1], 0 for unknown cells.

    The scale is logarithmic so that recent ages, where a few steps matter, stay easy
    to tell apart: log(1 + age) / log(1 + scale). With a finite horizon as scale, 1
    marks information that is about to be forgotten.
    """
    if scale <= 0:
        return jnp.zeros(age.shape, dtype=jnp.float32)

    feature = jnp.log1p(jnp.maximum(age, 0).astype(jnp.float32)) / math.log1p(scale)
    return jnp.where(age >= 0, jnp.minimum(feature, 1.0), 0.0)


def trace_age(memory: Dict[str, chex.Array]) -> chex.Array:
    """Age of what each agent remembers about the other agent, shape (num_agents,).

    0 while the other agent is in sight and UNKNOWN_AGE without a remembered trace.
    """
    has_trace = memory["others"][..., 0] > 0
    age = jnp.max(jnp.where(has_trace, memory["age"], UNKNOWN_AGE), axis=(-2, -1))
    return age.astype(jnp.int32)


def empty_frames(frame: chex.Array, horizon: int) -> chex.Array:
    """A frame stack without any frame yet, shape (num_agents, horizon + 1, ...)."""
    return jnp.zeros((frame.shape[0], horizon + 1, *frame.shape[1:]), dtype=frame.dtype)


def push_frame(frames: chex.Array, frame: chex.Array) -> chex.Array:
    """Put the current frame first and drop the oldest one.

    Args:
        frames: shape (num_agents, horizon + 1, height, width, P), newest first.
        frame: shape (num_agents, height, width, P).
    """
    return jnp.concatenate([frame[:, None], frames[:, :-1]], axis=1)


def past_frames_as_channels(frames: chex.Array) -> chex.Array:
    """The frames before the current one, laid out along the channel axis.

    Returns shape (num_agents, height, width, horizon * P), most recent frame first.
    """
    past = frames[:, 1:]
    num_agents, horizon, height, width, channels = past.shape
    return past.transpose(0, 2, 3, 1, 4).reshape(
        num_agents, height, width, horizon * channels
    )
