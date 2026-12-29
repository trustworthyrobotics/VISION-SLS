"""Figure of the appendix: the states of the quadrotor over time, from the plan and rollouts in data."""

from matplotlib import pyplot as plt

from vision_sls.plotting.figures import parser_for, save, use_paper_style
from vision_sls.plotting.plans import DrawnPlan, DrawnRollouts, draw_state

STATES = ("Position $p_x$ [m]", "Position $p_y$ [m]", "Position $p_z$ [m]",
          "Velocity $v_x$ [m/s]", "Velocity $v_y$ [m/s]", "Velocity $v_z$ [m/s]",
          r"Tilt $\theta_x$ [rad]", r"Tilt $\theta_y$ [rad]", r"Tilt rate $\omega_x$ [rad/s]", r"Tilt rate $\omega_y$ [rad/s]")


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--index", type=int, default=0, help="start and goal")
    args = parser.parse_args()
    use_paper_style(font_size=14, axes_labelsize=18, legend_fontsize=15)
    plan = DrawnPlan.load(args.results / f"data/quad10d_perception_{args.index}.npz")
    rollouts = DrawnRollouts.load(args.results / f"data/rollout_{args.index}.npz")

    fig, axes = plt.subplots(5, 2, figsize=(11, 12.5), constrained_layout=True)
    for state, ax in enumerate(axes.flat):
        draw_state(ax, plan, state, rollouts.closed_loop, rollouts.open_loop, linewidth=0.5)
        ax.set_ylabel(STATES[state])
    for ax in axes[-1]:
        ax.set_xlabel("Time step $k$")
    axes[0, 1].legend(loc="upper right")
    save(fig, args.results / "imgs/rollout_quad10d.png", args.pdf)


if __name__ == "__main__":
    main()
