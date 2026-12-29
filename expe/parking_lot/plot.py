"""Fig. 4: the 4D car and its baselines, from the plans and rollouts in data."""

from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from vision_sls.experiments.scenarios import SCENARIOS
from vision_sls.plotting.figures import letter, parser_for, save, use_paper_style
from vision_sls.plotting.plans import (
    DrawnPlan,
    DrawnRollouts,
    draw_boxes,
    draw_circles,
    draw_paths,
    draw_state,
    light_grid,
)

STATES = ("Position $p_x$ [m]", "Position $p_y$ [m]", r"Heading $\theta$ [rad]", "Speed $v$ [m/s]")
TUBES = tuple(f"Tube width of {name}" for name in ("$p_x$ [m]", "$p_y$ [m]", r"$\theta$ [rad]", "$v$ [m/s]"))
VIEW = np.array([[-3.5, 0.75], [-2.0, 2.0]])  # what the camera sees, in m


def draw_on_image(ax: Any, image: np.ndarray, plan: DrawnPlan, obstacles: Any) -> None:
    """(a): the first camera image, with the plan."""
    size = np.array(image.shape[1::-1])
    low, high = VIEW.T
    scale = (size / (high - low)).min()  # pixels per m, for sizes

    def pixels(positions: np.ndarray) -> np.ndarray:
        x, y = (np.asarray(positions) - low).T / (high - low)[:, None]
        return np.array([x * size[0], (1 - y) * size[1]])  # an image starts at its top

    path = pixels(plan.states[:2].T)
    ax.imshow(image)
    draw_circles(ax, [(pixels([center])[:, 0], scale * radius) for center, radius in obstacles], color="red", alpha=0.3, linewidth=2)
    ax.plot(*path, color="green", linewidth=1, alpha=0.9, zorder=10)
    draw_boxes(ax, path, scale * plan.tube[:2], color="tab:green", alpha=0.5, linewidth=2)
    ax.set_xlim(0, size[0])
    ax.axis("off")


def draw_plans(ax: Any, model: Any, obstacles: Any, plans: dict[str, DrawnPlan], rollouts: dict[str, DrawnRollouts]) -> None:
    """(b): the plans and rollouts on the map of the uncertainty."""
    colorbar = ax.figure.colorbar(model.plot_disturbance_map(ax), ax=ax, shrink=0.95, aspect=30, pad=0.02)
    colorbar.set_label("Uncertainty $F^r(x)$", rotation=270, labelpad=16, fontsize=18)
    draw_circles(ax, obstacles, color="tab:red", alpha=0.8)
    lines, runs = {}, {}
    for variant, color, tube_color in (("CE", "blue", "tab:blue"), ("ours", "green", "tab:green"), ("nonrobust", "y", None)):
        plan = plans[variant]
        if tube_color:
            draw_boxes(ax, plan.states[:2], plan.tube[:2], color=tube_color, alpha=0.5, linewidth=2)
        (lines[variant],) = ax.plot(*plan.states[:2], color=color, linewidth=1)
        if variant in rollouts:
            runs[variant] = draw_paths(ax, rollouts[variant].closed_loop, color=color, linestyle="--", linewidth=1)
    ax.legend(
        [lines["ours"], runs["ours"], Patch(color="tab:green", alpha=0.5), lines["CE"], Patch(color="tab:blue", alpha=0.5),
         lines["nonrobust"], runs["nonrobust"], Patch(color="tab:red", alpha=0.8)],
        ["Optimal trajectory", "Optimal rollouts", f"Optimal tubes\n(cost={plans['ours'].cost_label})", "CE trajectory",
         f"CE tubes\n(cost={plans['CE'].cost_label})", "Non-robust trajectory", "Non-robust rollouts", "Obstacle"],
        loc="lower right", framealpha=0.9, handlelength=1.6, handletextpad=0.6, labelspacing=0.2, borderaxespad=0.4)
    ax.set(xlim=(-2.7, 0.5), ylim=(-2, 2), xlabel=STATES[0], ylabel=STATES[1], aspect="equal")
    ax.grid(True, alpha=0.4)


def draw_tube_widths(ax: Any, state: int, plans: dict[str, DrawnPlan]) -> None:
    """(d): the tube of one state over time."""
    for variant, color, name in (("ours", "tab:green", "optimal"), ("CE", "tab:blue", "CE")):
        ax.plot(plans[variant].tube[state], color=color, label=name)
    ax.set_ylabel(TUBES[state])
    light_grid(ax)


def main() -> None:
    args = parser_for(__doc__).parse_args()
    use_paper_style(font_size=15, axes_labelsize=20, legend_fontsize=20)
    scenario = SCENARIOS["parking-lot"](0)
    data = args.results / "data"
    plans = {variant: DrawnPlan.load(data / f"unicycle_of_perception_{name}.npz")
             for variant, name in (("ours", "0"), ("CE", "CE_0"), ("nonrobust", "nonrobust_0"))}
    rollouts = {"ours": DrawnRollouts.load(data / "rollout_0.npz"), "nonrobust": DrawnRollouts.load(data / "rollout_nonrobust_0.npz")}

    fig = plt.figure(figsize=(34, 10), constrained_layout=True)
    grid = fig.add_gridspec(4, 4, width_ratios=(1.2, 1, 1, 1))
    ax_image, ax_map = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[:, 1])
    ax_states = [fig.add_subplot(grid[i // 2, 2 + i % 2]) for i in range(4)]
    ax_tubes = [fig.add_subplot(grid[2 + i // 2, 2 + i % 2]) for i in range(4)]

    draw_on_image(ax_image, plt.imread(args.results / "video_frames/frame_000.png"), plans["ours"], scenario.obstacles)
    draw_plans(ax_map, scenario.model, scenario.obstacles, plans, rollouts)
    for state, (ax, ax_tube) in enumerate(zip(ax_states, ax_tubes, strict=True)):
        draw_state(ax, plans["ours"], state, rollouts["ours"].closed_loop, rollouts["ours"].open_loop)
        ax.set_ylabel(STATES[state])
        draw_tube_widths(ax_tube, state, plans)
    for ax in (ax_states[0], ax_tubes[0]):
        ax.legend(labelspacing=0.2)
    for ax in ax_tubes[2:]:
        ax.set_xlabel("Time step $k$")

    letter(ax_image, "a", 0.02, 0.1, "white")
    letter(ax_map, "b", 0.01, 0.08)
    letter(ax_states[1], "c", 0.9, 0.95)
    letter(ax_tubes[3], "d", 0.89, 0.3)
    save(fig, args.results / "imgs/parking_lot_full.png", args.pdf, bbox_inches="tight")


if __name__ == "__main__":
    main()
