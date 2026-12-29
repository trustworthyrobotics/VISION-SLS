"""Fig. 3: the light-dark domain, and the solve time and tube cost for longer horizons."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch, Rectangle

from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.plotting.figures import letter, parser_for, save, use_paper_style
from vision_sls.plotting.plans import DrawnPlan, DrawnRollouts, draw_boxes, draw_paths

# horizon: seconds and tube cost, as measured for the paper
OURS = {20: (1.129, 659.612), 30: (4.325, 795.324), 40: (6.036, 930.345), 50: (7.219, 1065.365), 60: (9.309, 1200.385)}
MOSEK = {20: (51.966, 659.602), 30: (129.04, 795.317), 40: (247.346, 930.337), 50: (429.482, 1065.355), 60: (726.721, 1200.375)}


def load_scaling(path: Path) -> tuple[dict, dict]:
    """From data/scaling.json of measure_scaling.py, the horizons that both solvers have solved."""
    measured = json.loads(path.read_text())
    horizons = sorted(set(measured["riccati"]) & set(measured["mosek"]), key=int)
    ours, mosek = ({int(N): (measured[solver][N]["seconds"], measured[solver][N]["tube_cost"]) for N in horizons}
                   for solver in ("riccati", "mosek"))
    return ours, mosek


def draw_scaling(ax_time: Any, ax_cost: Any, ours: dict, mosek: dict) -> None:
    horizons = list(ours)
    reference = np.array([cost for _, cost in mosek.values()])
    for results, name, color, style in ((ours, "Double\nRiccati (ours)", "green", "-"), (mosek, "MOSEK", "blue", "--")):
        seconds, costs = np.array(list(results.values())).T
        ax_time.semilogy(horizons, seconds, color=color)
        ax_cost.plot(horizons, (costs - reference.min()) / reference.max(), color=color, linestyle=style, label=name)
    ax_time.set(xlabel="Horizon", ylabel="Log Runtime (s)")
    ax_cost.set(xlabel="Horizon", ylabel="Normalized\nTube Cost")
    ax_cost.legend(loc="lower right", handlelength=1.1, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.3)


def draw_plans(ax: Any, ax_colorbar: Any, ours: DrawnPlan, ce: DrawnPlan, rollouts: DrawnRollouts) -> None:
    model = LightDark_OF()
    colorbar = ax.figure.colorbar(model.plot_disturbance_map(ax), cax=ax_colorbar)
    colorbar.set_label("Uncertainty $F(x)$", rotation=270, labelpad=16, fontsize=14)
    for plan, color in ((ce, "tab:blue"), (ours, "tab:green")):
        draw_boxes(ax, plan.states[:2], plan.tube[:2], color=color, alpha=0.5, zorder=1)
    (line_ce,) = ax.plot(*ce.states[:2], color="blue", linewidth=1)
    (line_ours,) = ax.plot(*ours.states[:2], color="green", linewidth=1)
    line_rollout = draw_paths(ax, rollouts.closed_loop, color="green", linestyle="--", linewidth=0.25)
    ax.add_patch(Rectangle(tuple(model.x_f_min[:2]), *(model.x_f_max - model.x_f_min)[:2], fill=False, edgecolor="black"))
    ax.legend(
        [line_ours, line_rollout, line_ce, Patch(color="tab:green", alpha=0.5), Patch(color="tab:blue", alpha=0.5),
         Patch(fill=False, edgecolor="black")],
        ["Optimal reference", "Closed-loop rollouts", "CE reference", f"Optimal tube (Cost = {ours.cost_label})",
         f"CE: post-hoc tube (Cost = {ce.cost_label})", "Terminal constraint"],
        loc="upper right", framealpha=0.9, handlelength=1.6, handletextpad=0.6, labelspacing=0.2, borderaxespad=0.2)
    ax.set(xlim=(-2, 4), ylim=(-0.5, 2.5), xlabel="Position $p_x$ [m]", ylabel="Position $p_y$ [m]", aspect="equal")
    ax.grid(True, alpha=0.4)


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--measured", type=Path, metavar="FILE",
                        help="data/scaling.json of measure_scaling.py, instead of the values of the paper")
    args = parser.parse_args()
    use_paper_style(axes_labelsize=13)

    fig = plt.figure(figsize=(7.4, 5))
    ax_time, ax_cost = fig.add_axes((0.07, 0.79, 0.4, 0.2)), fig.add_axes((0.57, 0.79, 0.4, 0.2))
    ax_plan, ax_colorbar = fig.add_axes((0.09, 0.1, 0.8, 0.6)), fig.add_axes((0.91, 0.125, 0.012, 0.55))
    draw_scaling(ax_time, ax_cost, *(load_scaling(args.measured) if args.measured else (OURS, MOSEK)))
    data = args.results / "data"
    draw_plans(ax_plan, ax_colorbar, DrawnPlan.load(data / "light-dark.npz"), DrawnPlan.load(data / "light-dark_CE_0.npz"),
               DrawnRollouts.load(data / "rollout.npz"))
    letter(ax_time, "a", 0.02, 0.95, size=18)
    letter(ax_cost, "b", 0.02, 0.95, size=18)
    letter(ax_plan, "c", 0.02, 0.96, "white", size=18)
    save(fig, args.results / "imgs/light_dark.png", args.pdf, bbox_inches="tight")


if __name__ == "__main__":
    main()
