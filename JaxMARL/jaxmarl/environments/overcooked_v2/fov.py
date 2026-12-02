"""Heading-dependent cone field of view with wall occlusion.

The static objects of a layout never change during an episode, so visibility depends
only on where an agent stands and which way it faces. Everything here is therefore
computed once per layout with numpy, and the environment only indexes the result.
"""

import math
from fractions import Fraction
from typing import Iterable, Optional, Union

import numpy as np

from jaxmarl.environments.overcooked_v2.common import DIR_TO_VEC, StaticObject

# Static objects that block sight. Counters (WALL), pots, piles, goals and indicators
# are waist-high in the kitchen and can be seen across.
DEFAULT_OPAQUE_OBJECTS = (StaticObject.OPAQUE_WALL,)


def normalize_fov_distance(
    distance: Optional[Union[int, float, str]], height: int, width: int
) -> int:
    """Turn a configured viewing distance into a forward depth in cells.

    None, math.inf and "inf" mean that sight reaches the end of the grid.
    """
    unlimited = max(height, width)

    if distance is None:
        return unlimited
    if isinstance(distance, str):
        if distance.strip().lower() in ("inf", "infinity", ".inf"):
            return unlimited
        raise ValueError(f"Invalid fov_distance: {distance!r}")
    if isinstance(distance, bool):
        raise ValueError(f"Invalid fov_distance: {distance!r}")
    if isinstance(distance, float):
        if math.isinf(distance) and distance > 0:
            return unlimited
        # A config system may hand over 3.0 for 3.
        if not distance.is_integer():
            raise ValueError(f"fov_distance must be a whole number, got {distance!r}")
        distance = int(distance)
    if not isinstance(distance, (int, np.integer)):
        raise ValueError(f"Invalid fov_distance: {distance!r}")
    if distance < 1:
        raise ValueError(f"fov_distance must be at least 1, got {distance!r}")

    return min(int(distance), unlimited)


def cone_mask(height: int, width: int, max_depth: int) -> np.ndarray:
    """Cells inside the forward cone, ignoring occlusion.

    The cone holds the agent's own cell and, at forward depth k = 1..max_depth, the
    2k + 1 cells centred on the heading, so its rows are 3, 5, 7, ... cells wide.

    Returns a boolean array of shape (height, width, 4, height, width), indexed by
    source y, source x, direction, target y, target x.
    """
    ys, xs = np.mgrid[0:height, 0:width]
    # Offsets from source to target, shape (H, W, H, W).
    rel_x = xs[None, None, :, :] - xs[:, :, None, None]
    rel_y = ys[None, None, :, :] - ys[:, :, None, None]

    mask = np.zeros((height, width, 4, height, width), dtype=bool)
    for direction, (dx, dy) in enumerate(np.asarray(DIR_TO_VEC).tolist()):
        forward = rel_x * dx + rel_y * dy
        lateral = rel_x * -dy + rel_y * dx
        own_cell = (forward == 0) & (lateral == 0)
        in_cone = (forward >= 1) & (forward <= max_depth) & (np.abs(lateral) <= forward)
        mask[:, :, direction] = own_cell | in_cone

    return mask


def _crosses_interior(x0: int, y0: int, x1: int, y1: int, cx: int, cy: int) -> bool:
    """Whether the segment between two cell centres passes through the open interior
    of cell (cx, cy). Exact, using coordinates doubled so that centres are odd integers
    and cell borders are even ones."""
    start = (2 * x0 + 1, 2 * y0 + 1)
    delta = (2 * (x1 - x0), 2 * (y1 - y0))
    lows = (2 * cx, 2 * cy)

    # Intersect the open parameter intervals in which each coordinate is strictly
    # inside the cell with the open segment (0, 1).
    t_low, t_high = Fraction(0), Fraction(1)
    for p, d, low in zip(start, delta, lows):
        high = low + 2
        if d == 0:
            if not low < p < high:
                return False
            continue
        t_a, t_b = Fraction(low - p, d), Fraction(high - p, d)
        t_low = max(t_low, min(t_a, t_b))
        t_high = min(t_high, max(t_a, t_b))

    return t_low < t_high


def _blocked_at_corner(x0: int, y0: int, x1: int, y1: int, opaque: np.ndarray) -> bool:
    """Whether the segment passes exactly through a grid corner whose two flanking
    cells are both opaque.

    At such a corner the segment moves between two diagonal neighbours and only
    touches the other two cells, so the interior test does not see them. A single
    flanking wall leaves the diagonal open, two close it.
    """
    span_x, span_y = abs(x1 - x0), abs(y1 - y0)
    if span_x == 0 or span_y == 0:
        # An axis-aligned segment runs through cell centres and never meets a corner.
        return False
    step_x = 1 if x1 > x0 else -1
    step_y = 1 if y1 > y0 else -1

    for i in range(span_x):
        # The segment crosses the vertical border after cell column i at
        # t = (2i + 1) / (2 span_x). It is at a corner if y sits on a border too.
        numerator = (2 * i + 1) * span_y
        if numerator % span_x != 0:
            continue
        odd = numerator // span_x
        if odd % 2 == 0:
            continue
        j = (odd - 1) // 2
        flank_a = opaque[y0 + step_y * j, x0 + step_x * (i + 1)]
        flank_b = opaque[y0 + step_y * (j + 1), x0 + step_x * i]
        if flank_a and flank_b:
            return True

    return False


def line_of_sight(opaque: np.ndarray) -> np.ndarray:
    """Pairs of cells with a clear straight line between their centres.

    A line is blocked when it passes through the interior of an opaque cell other
    than its two end cells, so an opaque cell is itself visible and hides what lies
    behind it. The relation is symmetric.

    Args:
        opaque: boolean array of shape (height, width).

    Returns a boolean array of shape (height, width, height, width), indexed by
    source y, source x, target y, target x.
    """
    opaque = np.asarray(opaque, dtype=bool)
    height, width = opaque.shape
    los = np.ones((height, width, height, width), dtype=bool)

    blockers = [(int(x), int(y)) for y, x in np.argwhere(opaque)]
    if not blockers:
        return los

    for y0 in range(height):
        for x0 in range(width):
            for y1 in range(height):
                for x1 in range(width):
                    if (y1, x1) < (y0, x0):
                        # Filled in by symmetry below.
                        continue
                    ends = ((x0, y0), (x1, y1))
                    blocked = any(
                        cell not in ends
                        and min(x0, x1) <= cell[0] <= max(x0, x1)
                        and min(y0, y1) <= cell[1] <= max(y0, y1)
                        and _crosses_interior(x0, y0, x1, y1, *cell)
                        for cell in blockers
                    ) or _blocked_at_corner(x0, y0, x1, y1, opaque)
                    los[y0, x0, y1, x1] = not blocked
                    los[y1, x1, y0, x0] = not blocked

    return los


def compute_fov_table(
    static_objects: np.ndarray,
    max_depth: int,
    opaque_objects: Iterable[int] = DEFAULT_OPAQUE_OBJECTS,
) -> np.ndarray:
    """Visibility of every cell from every cell and heading of a layout.

    Args:
        static_objects: integer array of shape (height, width) with StaticObject values.
        max_depth: forward depth of the cone in cells, see normalize_fov_distance.
        opaque_objects: StaticObject values that block sight.

    Returns a boolean array of shape (height, width, 4, height, width), indexed by
    source y, source x, direction, target y, target x.
    """
    static_objects = np.asarray(static_objects)
    height, width = static_objects.shape
    opaque = np.isin(static_objects, [int(obj) for obj in opaque_objects])

    return cone_mask(height, width, max_depth) & line_of_sight(opaque)[:, :, None]
