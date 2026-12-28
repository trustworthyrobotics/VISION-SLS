"""Stored plans and their rollouts, as the figures of the paper show them."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.patches import Circle, Rectangle

SHOWN_ROLLOUTS = 10  # in each figure of the paper


@dataclass(frozen=True)
class DrawnPlan:
    states: np.ndarray  # [nx, N + 1]
    tube: np.ndarray  # size to each side, [nx, N + 1]
    tube_cost: float

    @classmethod
    def load(cls, path: str | Path) -> "DrawnPlan":
        """:param path: of a plan, data/<name>.npz, with its record next to it"""
        path = Path(path)
        with np.load(path) as stored:
            states, tube = stored["nominal_traj"], stored["backoff_x"].T
        return cls(states, tube, json.loads(path.with_suffix(".json").read_text())["cost_tube"])

    @property
    def cost_label(self) -> str:
        """The cost of the tube, with three digits."""
        return f"{float(f'{self.tube_cost:.3g}'):.0f}"


@dataclass(frozen=True)
class DrawnRollouts:
    closed_loop: np.ndarray  # [runs, nx, N + 1]
    open_loop: np.ndarray

    @classmethod
    def load(cls, path: str | Path, count: int = SHOWN_ROLLOUTS) -> "DrawnRollouts":
        """The first ones of data/<name>.npz."""
        with np.load(path) as stored:
            return cls(stored["rollout_states"][:count], stored["rollout_states_open"][:count])


def draw_circles(ax: Any, circles: Iterable[tuple[Any, float]], **style: Any) -> None:
    """:param circles: (centre, radius) each, such as obstacles"""
    for center, radius in circles:
        ax.add_patch(Circle(center, radius, **style))


def draw_boxes(ax: Any, centers: np.ndarray, sizes: np.ndarray, **style: Any) -> None:
    """The tube of a position, as one rectangle per step.

    :param centers: [2, steps]
    :param sizes: to each side, [2, steps]
    """
    for center, size in zip(centers.T, sizes.T, strict=True):
        ax.add_patch(Rectangle(tuple(center - size), *(2 * size), **style))


def draw_paths(ax: Any, rollouts: np.ndarray, **style: Any) -> Any:
    """The first two states of each rollout [runs, nx, steps]. Returns an entry for the legend."""
    lines = [ax.plot(rollout[0], rollout[1], **style)[0] for rollout in rollouts]
    return lines[0]


def draw_state(ax: Any, plan: DrawnPlan, state: int, closed_loop: np.ndarray, open_loop: np.ndarray | None = None,
               colors: tuple[str, str] = ("red", "blue"), linewidth: float = 1.0) -> None:
    """One state over time: rollouts, tube and plan.

    :param closed_loop, open_loop: rollouts [runs, nx, N + 1]
    :param colors: of the closed and of the open loop
    """
    steps = np.arange(plan.states.shape[1])
    for name, rollouts, color in zip(("closed", "open"), (closed_loop, open_loop), colors, strict=True):
        for run, rollout in enumerate(() if rollouts is None else rollouts):
            ax.plot(steps, rollout[state], color=color, linestyle="--", linewidth=linewidth, alpha=0.9,
                    label=f"{name}-loop rollout" if run == 0 else None)
    nominal, size = plan.states[state], plan.tube[state]
    ax.fill_between(steps, nominal - size, nominal + size, color="tab:green", alpha=0.25, edgecolor="none", label="reachable set")
    ax.plot(steps, nominal, color="green", linewidth=1.2, label="optimal trajectory")
    light_grid(ax)


def light_grid(ax: Any) -> None:
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.4)
