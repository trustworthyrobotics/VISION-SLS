"""Fig. 1 (b) and the figures of the appendix with all states: the humanoid, from data/G1_robust.npz and data/G1_rollout.npz."""

from collections.abc import Sequence
from typing import Any

from matplotlib import pyplot as plt

from vision_sls.plotting.figures import letter, parser_for, save, use_paper_style
from vision_sls.plotting.plans import DrawnPlan, DrawnRollouts, draw_state

LEG = ("hip pitch", "hip roll", "hip yaw", "knee", "ankle pitch", "ankle roll")
ARM = ("shoulder pitch", "shoulder roll", "shoulder yaw", "elbow", "wrist")
JOINTS = (*(f"Left {joint}" for joint in LEG), *(f"Right {joint}" for joint in LEG), "Waist yaw",
          *(f"Left {joint}" for joint in ARM), *(f"Right {joint}" for joint in ARM))
STATES = ("Position $p_x$ [m]", "Position $p_y$ [m]", "Position $p_z$ [m]",
          "Quaternion $q_x$", "Quaternion $q_y$", "Quaternion $q_z$", "Quaternion $q_w$", *JOINTS,
          "Velocity $v_x$ [m/s]", "Velocity $v_y$ [m/s]", "Velocity $v_z$ [m/s]",
          "Velocity $w_x$ [rad/s]", "Velocity $w_y$ [rad/s]", "Velocity $w_z$ [rad/s]", *(f"{joint} vel" for joint in JOINTS))
SHOWN = (0, 2, 3, 5)  # in Fig. 1 (b)


def figure(plan: DrawnPlan, rollouts: DrawnRollouts, states: Sequence[int], columns: int, open_loop: bool) -> Any:
    rows = -(-len(states) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 2.8 * rows), constrained_layout=True)
    for ax in axes.flat[len(states):]:
        ax.axis("off")
    for ax, state in zip(axes.flat, states, strict=False):
        draw_state(ax, plan, state, rollouts.closed_loop, rollouts.open_loop if open_loop else None, colors=("blue", "red"))
        ax.set_ylabel(STATES[state])
    for ax in axes[-1, :len(states) - (rows - 1) * columns]:
        ax.set_xlabel("Time step $k$")
    axes[0, 0].legend(loc="lower left", labelspacing=0.2, borderaxespad=0.2)
    return fig


def main() -> None:
    args = parser_for(__doc__).parse_args()
    use_paper_style(axes_labelsize=20, legend_fontsize=15)
    data = args.results / "data"
    plan, rollouts = DrawnPlan.load(data / "G1_robust.npz"), DrawnRollouts.load(data / "G1_rollout.npz")
    fig = figure(plan, rollouts, SHOWN, columns=2, open_loop=True)
    letter(fig.axes[1], "b", 0.85, 0.97, size=33)
    save(fig, args.results / "imgs/G1_rollout.png", args.pdf)
    for open_loop, name in ((False, "CL"), (True, "OL_CL")):
        save(figure(plan, rollouts, range(len(STATES)), 5, open_loop), args.results / f"imgs/G1_rollout_all_{name}.png", args.pdf)


if __name__ == "__main__":
    main()
