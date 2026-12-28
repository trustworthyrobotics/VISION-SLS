"""Checks of a planning problem, so that a mistake is named before the solver runs."""

from typing import Any

import numpy as np

from vision_sls.solver.ocp import Obstacles


def finite(name: str, value: Any, shape: tuple[int, ...]) -> None:
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite, got {array}")


def check_problem(m: Any, N: int, Q: np.ndarray, R: np.ndarray, Qf: np.ndarray) -> None:
    """Horizon, time step and weights."""
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError(f"the horizon N must be a positive integer, got {N!r}")
    if not (np.isfinite(m.dt) and m.dt > 0):
        raise ValueError(f"the time step dt of the model must be positive, got {m.dt}")
    for name, weight, size in (("Q", Q, m.nx), ("R", R, m.nu), ("Qf", Qf, m.nx)):
        finite(name, weight, (size, size))


def check_obstacles(obstacles: Obstacles) -> None:
    for i, (center, radius) in enumerate(obstacles):
        finite(f"the center of obstacle {i}", center, (2,))
        if not (np.isfinite(radius) and radius > 0):
            raise ValueError(f"the radius of obstacle {i} must be positive, got {radius}")


def check_task(x0: np.ndarray, xG: np.ndarray, nx: int, N: int) -> None:
    """Start, and one goal or one goal for each time step."""
    finite("the start x0", x0, (nx,))
    shape = np.shape(xG)
    if shape not in ((nx,), (N + 1, nx)):
        raise ValueError(f"the goal xG must have shape {(nx,)}, or {(N + 1, nx)} for one goal per step, got {shape}")
    finite("the goal xG", xG, shape)
