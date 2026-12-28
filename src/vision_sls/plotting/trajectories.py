"""States or inputs over time, and their tubes. The colour of a state is the same in all of these plots."""

from typing import Any

import numpy as np
from matplotlib import pyplot as plt


def _axes(ax: Any) -> Any:
    return plt.subplots(figsize=(10, 10))[1] if ax is None else ax


def _colors(count: int) -> np.ndarray:
    return plt.get_cmap("viridis")(np.linspace(0, 1, count + 2))[1:-1]  # without the darkest and the lightest one


def plot_trajectory(values: np.ndarray, dt: float, ax: Any = None) -> Any:
    """:param values: states or inputs [n, steps]
    :param dt: time step, in s
    :return: the axes
    """
    ax = _axes(ax)
    time = np.arange(values.shape[1]) * dt
    for row, color in zip(values, _colors(len(values)), strict=True):
        ax.plot(time, row, color=color)
    return ax


def plot_tube(center: np.ndarray, size: np.ndarray, dt: float, ax: Any = None) -> Any:
    """:param center: nominal states or inputs [n, steps]
    :param size: of the tube to each side, [n, steps]; the backoffs of a plan are [steps, n], so transpose them
    :param dt: time step, in s
    :return: the axes
    """
    if center.shape != size.shape:
        raise ValueError(f"the trajectory has shape {center.shape} and its tube {size.shape}: they must be the same")
    ax = _axes(ax)
    time = np.arange(center.shape[1]) * dt
    for middle, width, color in zip(center, size, _colors(len(center)), strict=True):
        ax.fill_between(time, middle - width, middle + width, color=color, alpha=0.5, label="Bounds")
    return ax


def plot_rollouts_in_tube(center: np.ndarray, size: np.ndarray, rollouts: np.ndarray, dt: float) -> Any:
    """One plot per state, with its tube and all rollouts.

    :param center: nominal states [nx, N + 1]
    :param size: of the tube to each side, [nx, N + 1]
    :param rollouts: [runs, nx, N + 1]
    :return: the figure
    """
    figure, axes = plt.subplots(len(center), sharex=True, squeeze=False, figsize=(10, 2 * len(center)))
    time = np.arange(center.shape[1]) * dt
    for i, ax in enumerate(axes[:, 0]):
        ax.errorbar(time, center[i], yerr=size[i], color="black", linewidth=1, capsize=2, label="nominal and tube")
        ax.plot(time, rollouts[:, i].T, color="red", linewidth=1)
        ax.set_ylabel(f"state {i}")
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("time [s]")
    return figure


def tube_excess(center: np.ndarray, size: np.ndarray, rollouts: np.ndarray) -> float:
    """How far the rollouts [runs, n, steps] leave the tube at most; zero or less if none does."""
    return float((np.abs(rollouts - center) - size).max())
