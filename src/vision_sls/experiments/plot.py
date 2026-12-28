"""Figure of a plan."""

from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.patches import Circle

from vision_sls.plotting.figures import add_time


def plot_plan(m, solution, obstacles, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 10))
    if hasattr(m, "plot_disturbance_map"):
        fig.colorbar(m.plot_disturbance_map(ax), ax=ax)
    for center, radius in obstacles:
        ax.add_patch(Circle(center, radius))
    for states, tubes in ((solution.primal_x, solution.backoff_x), (solution.initial_x, solution.initial_backoff_x)):
        for state, tube in zip(states.T, tubes, strict=True):
            m.plot_tube_as_rectangle(tube, state, ax=ax)
    m.plot_nominal_trajectory(solution.primal_x, ax=ax)
    ax.plot(*solution.initial_x[:2], "b-", linewidth=1, label="Initial trajectory")
    ax.legend()
    ax.set(title=title, xlabel="x", ylabel="y")
    ax.grid(True)
    ax.set_aspect("equal", adjustable="datalim")
    add_time(fig)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
