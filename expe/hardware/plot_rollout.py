"""Fig. 1 (c): the plan of the TurtleBot and its three runs. With the images of the
robot in obs_imgs_DINO_1_6, in the folder of the results, (e) too."""

from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import pyplot as plt

from vision_sls.experiments.scenarios import SCENARIOS
from vision_sls.plotting.figures import letter, parser_for, save, use_paper_style
from vision_sls.plotting.plans import DrawnPlan, draw_boxes, draw_circles, draw_paths

RUNS = ("1_6", "1_10", "1_11")
HERE = Path(__file__).resolve().parent
IMAGES = "obs_imgs_DINO_1_6"  # not in the repository
LABELS = {0: (-0.13, -0.33), 11: (0.22, -0.46), 23: (0.78, -0.4), 35: (1.6, -0.1), 47: (1.45, 1.44), 59: (1.82, 1.64)}


def draw_runs(ax: Any, plan: DrawnPlan, runs: list[np.ndarray], obstacles: Any) -> None:
    draw_circles(ax, obstacles, color="tab:red", alpha=0.8)
    draw_boxes(ax, plan.states[:2], plan.tube[:2], color="tab:green", alpha=0.3, linewidth=2)
    (nominal,) = ax.plot(*plan.states[:2], color="green", linewidth=2.5)
    rollout = [draw_paths(ax, run[None], color="blue", linestyle="--", linewidth=2.5) for run in runs][0]
    for step, position in LABELS.items():
        ax.plot(*plan.states[:2, step], "ko", markersize=7)
        ax.annotate(f"$t={step}$", plan.states[:2, step], position, fontsize=16, arrowprops={"arrowstyle": "-|>", "color": "black"})
    ax.annotate("reachable\ntube", (1.73, 0.97), (0.98, 1.68), fontsize=24, ha="center", arrowprops={"arrowstyle": "-|>", "color": "black"})
    ax.legend([ax.patches[0], nominal, rollout], ["Obstacle", "Nominal", "Rollouts"], loc="upper right", labelspacing=0.2, borderaxespad=0.2)
    ax.set(xlim=(-0.15, 3.24), ylim=(-0.93, 2.5), xlabel="$p_x$ [m]", ylabel="$p_y$ [m]", aspect="equal")
    ax.grid(True)


def main() -> None:
    args = parser_for(__doc__).parse_args()
    use_paper_style(font_size=14, axes_labelsize=20, legend_fontsize=15)
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_runs(ax, DrawnPlan.load(args.results / "data/turtlebot_CE_0.npz"),
              [np.load(HERE / f"visited_poses_DINO_{run}.npz")["visited_poses"] for run in RUNS], SCENARIOS["turtlebot"](0).obstacles)
    letter(ax, "c", 0.82, 0.13)
    save(fig, args.results / "imgs/turtlebot_rollout.png", args.pdf, bbox_inches="tight")

    images = args.results / IMAGES
    if images.exists():
        fig, axes = plt.subplots(1, len(LABELS), figsize=(12, 2), gridspec_kw={"wspace": 0.02})
        for ax, step in zip(axes, LABELS, strict=True):
            ax.imshow(plt.imread(images / f"frame_{step:03d}.png"))
            ax.text(0.5, 0.04, f"$t={step}$", transform=ax.transAxes, fontsize=25, color="white", ha="center")
            ax.axis("off")
        letter(axes[0], "e", 0.02, 0.98, "white", size=33)
        save(fig, args.results / "imgs/turtlebot_images.png", args.pdf, bbox_inches="tight")


if __name__ == "__main__":
    main()
