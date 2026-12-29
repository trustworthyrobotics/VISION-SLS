"""Fig. 5: the quadrotor and its baselines, from the plans and rollouts in data."""

from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from vision_sls.experiments.scenarios import SCENARIOS
from vision_sls.plotting.figures import letter, parser_for, save, use_paper_style
from vision_sls.plotting.plans import DrawnPlan, DrawnRollouts, draw_boxes, draw_circles
from vision_sls.plotting.scene3d import draw_boxes_3d, draw_cylinders

COLORS = {"ours": "tab:green", "CE": "tab:blue", "nonrobust": "tab:orange"}
TUBES = ("CE", "ours")  # the plans that are drawn with their tube
NEAR = (2, 4)  # the obstacles near the plans
FLOOR = 1.0  # height, in m
SIZE = np.array([627, 460])  # of the figure, in pt
STEPS = {0: (12, -3), 10: (8, -3), 16: (7, -3), 24: (-12, 0), 28: (-46, 3), 34: (-46, 3)}  # shown: where their label is, in pt


def draw_scene(ax: Any, plans: dict[str, DrawnPlan], rollouts: dict[str, DrawnRollouts], obstacles: Any) -> None:
    """(a)"""
    lowest = np.min([(plans[variant].states - plans[variant].tube).min(axis=1) for variant in TUBES], axis=0)
    highest = np.max([(plans[variant].states + plans[variant].tube).max(axis=1) for variant in TUBES], axis=0)
    x, z = ((lowest[i], highest[i]) for i in (0, 2))
    draw_cylinders(ax, obstacles, z, FLOOR)
    for variant, plan in plans.items():
        if variant in TUBES:
            draw_boxes_3d(ax, plan.states[:3], plan.tube[:3], COLORS[variant])
        for rollout in rollouts[variant].closed_loop if variant in rollouts else ():
            ax.plot(*rollout[:3], color=COLORS[variant], linestyle="--", linewidth=1)
        ax.plot(*plan.states[:3], color=COLORS[variant], linewidth=1.5)
    ax.scatter(*plans["ours"].states[:3, list(STEPS)], color="black", s=30, depthshade=False)
    ax.view_init(elev=38, azim=-120, roll=3)
    ax.set(xlim=x, ylim=(2, 3.5), zlim=z)
    ax.set_box_aspect((1.5, 1, 0.7))
    ax.set_xlabel("$p_x$ [m]", labelpad=8)
    ax.set_ylabel("$p_y$ [m]", labelpad=8)
    ax.set_zlabel("$p_z$ [m]", labelpad=0)


def draw_from_above(ax: Any, plans: dict[str, DrawnPlan], rollouts: dict[str, DrawnRollouts], obstacles: Any) -> None:
    """(b): y to the left and x upwards."""
    draw_circles(ax, [(center[::-1], radius) for center, radius in obstacles], fill=False, edgecolor="red", linewidth=1.6, alpha=0.9)
    for variant, plan in plans.items():
        if variant in TUBES:
            draw_boxes(ax, plan.states[1::-1], plan.tube[1::-1], facecolor=COLORS[variant], edgecolor="none", alpha=0.33)
        for rollout in rollouts[variant].closed_loop if variant in rollouts else ():
            ax.plot(rollout[1], rollout[0], color=COLORS[variant], linestyle="--", linewidth=1)
        ax.plot(plan.states[1], plan.states[0], color=COLORS[variant], linewidth=1.5)
    for step, offset in STEPS.items():
        position = plans["ours"].states[1::-1, step]
        ax.plot(*position, "ko", markersize=5.5, clip_on=False, zorder=5)
        far = abs(offset[0]) > 20
        ax.annotate(f"$t={step}$", position, offset, textcoords="offset points", ha="left" if offset[0] > 0 else "right",
                    fontsize=13, zorder=6, arrowprops={"arrowstyle": "-|>", "color": "black"} if far else None)
    ax.set(xlim=(3.25, 2.15), ylim=(-1.525, 0.9), xlabel="$p_y$ [m]", ylabel="$p_x$ [m]", facecolor="0.95", axisbelow=True)
    ax.set_xticks(np.arange(2.2, 3.3, 0.2))
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.yaxis.labelpad = 0
    ax.tick_params(pad=2)
    ax.spines[["left", "top"]].set_visible(False)
    ax.grid(True)


def main() -> None:
    args = parser_for(__doc__).parse_args()
    use_paper_style(font_size=12, axes_labelsize=14, legend_fontsize=15)
    obstacles = [SCENARIOS["quadrotor"](0).obstacles[i] for i in NEAR]
    data = args.results / "data"
    plans = {variant: DrawnPlan.load(data / f"quad10d_perception_{name}.npz")
             for variant, name in (("CE", "CE_0"), ("ours", "0"), ("nonrobust", "nonrobust_0"))}
    rollouts = {"ours": DrawnRollouts.load(data / "rollout_0.npz"), "nonrobust": DrawnRollouts.load(data / "rollout_nonrobust_0.npz")}

    fig = plt.figure(figsize=SIZE / 72)

    def add_axes(left: float, bottom: float, width: float, height: float, **options: Any) -> Any:
        """:param left, bottom, width, height: in pt"""
        return fig.add_axes((left / SIZE[0], bottom / SIZE[1], width / SIZE[0], height / SIZE[1]), **options)

    ax_scene = add_axes(35.7, 101, 391, 391, projection="3d")
    ax_above = add_axes(457, 165, 121, 286)
    draw_scene(ax_scene, plans, rollouts, obstacles)
    draw_from_above(ax_above, plans, rollouts, obstacles)

    def line(color: str, **style: Any) -> Line2D:
        return Line2D([], [], color=color, **style)

    dashed = {"linestyle": "--", "linewidth": 1}
    fig.legend(
        [line("tab:green"), Patch(color="tab:green", alpha=0.25), line("tab:green", **dashed), line("tab:blue"),
         Patch(color="tab:blue", alpha=0.25), line("tab:orange"), line("tab:orange", **dashed), line("red")],
        ["Optimal trajectory", f"Optimal tubes (cost={plans['ours'].cost_label})", "Optimal rollouts", "CE trajectory",
         f"CE tubes (cost={plans['CE'].cost_label})", "Non-robust trajectory", "Non-robust rollouts", "Obstacle"],
        loc="upper left", bbox_to_anchor=(0, 1), ncol=2, labelspacing=0.15, borderaxespad=0.3)

    for i, step in enumerate(STEPS):  # (c)
        ax = add_axes(1 + 105 * i, 1.5, 100, 100)
        ax.imshow(plt.imread(args.results / f"video_frames/frame_{step:03d}.png"))
        ax.text(0.5, 0.97, f"$t={step}$", transform=ax.transAxes, fontsize=25, color="white", ha="center", va="top")
        ax.axis("off")
    page = add_axes(0, 0, *SIZE)
    page.axis("off")
    for name, x, y, color in (("a", 0.008, 0.32, "black"), ("b", 0.632, 0.32, "black"), ("c", 0.001, 0.095, "white")):
        letter(page, name, x, y, color, size=33)
    save(fig, args.results / "imgs/quad_perception.png", args.pdf)


if __name__ == "__main__":
    main()
