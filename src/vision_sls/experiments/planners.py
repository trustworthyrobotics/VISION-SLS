"""The planners, in PLANNERS: each controller names the one whose plan it gets, see components.CONTROLLERS."""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from vision_sls.contracts import ANY_ROBOT, RobotNeeds, coordinates
from vision_sls.control.cbf import NominalPlanner
from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.record import describe_array, describe_solver
from vision_sls.experiments.scenarios import Scenario

PLAN_ENTRIES = {"nominal_traj": "primal_x", "nominal_input": "primal_u", "initial_traj": "initial_x",
                "initial_backoff_x": "initial_backoff_x", "Phi_xx": "Phi_xx_mat", "Phi_ux": "Phi_ux_mat",
                "Phi_xy": "Phi_xy_mat", "Phi_uy": "Phi_uy_mat", "backoff": "backoff", "backoff_x": "backoff_x",
                "backoff_f": "backoff_f", "initial_input": "initial_u"}


@dataclass(frozen=True)
class Planned:
    """What a planner found. Without a usable plan, arrays is None."""

    status: str
    arrays: Mapping[str, np.ndarray] | None  # of data/<name>.npz, with at least those of Plan.from_mapping
    seconds: float
    reason: str | None = None
    record: Mapping[str, Any] = field(default_factory=dict)  # what else to store about it
    warning: str | None = None
    draw: Callable[[str, Path], None] | None = None  # its figure, from a title and a file


class ExperimentPlanner(Protocol):
    """Makes the plan of an experiment, once, before any rollout."""

    def settings(self) -> dict[str, Any]:
        """All that the plan depends on, besides the problem of the scenario. Must not solve anything."""
        ...

    def solve(self) -> Planned: ...


class SLSPlanner:
    """Our method: the trajectory together with its feedback and tube."""

    def __init__(self, scenario: Scenario, config: ExperimentConfig):
        self.scenario, self.config = scenario, config

    def settings(self) -> dict[str, Any]:
        return describe_solver(self.scenario.solver_config(self.config))

    def solve(self) -> Planned:
        scenario, solver = self.scenario, self.scenario.make_solver(self.config)
        start = time.perf_counter()
        solution = solver.solve(scenario.x0, scenario.xG, scenario.obstacles)
        seconds = time.perf_counter() - start

        needs_convergence = scenario.needs_convergence and not solver.config.accept_unconverged
        usable = solution.converged or (solution.success and not needs_convergence)
        record = {"iterations": None if solution.iterations is None else solution.iterations + 1, "cost": solution.cost,
                  "cost_nominal": solution.cost_nominal, "cost_tube": solution.cost_tube, "feasible": solution.feasible,
                  "dynamics_error": solution.dynamics_error, "max_constraint_violation": solution.max_constraint_violation,
                  "tube_converged": solution.tube_converged}
        warning = None if solution.feasible or not usable else (
            f"is not feasible: dynamics error {solution.dynamics_error:.1e}, constraint violation "
            f"{solution.max_constraint_violation:.1e}")

        def draw(title: str, path: Path) -> None:
            from vision_sls.experiments.plot import plot_plan

            plot_plan(scenario.model, solution, scenario.obstacles, title, path)

        arrays = {key: np.array(solution[entry]) for key, entry in PLAN_ENTRIES.items()} if usable else None
        return Planned(solution.status.value, arrays, seconds, solution.reason, record, warning, draw if scenario.plot else None)


def nominal_planner(scenario: Scenario) -> NominalPlanner:
    assert scenario.cbf_planner is not None and scenario.xG is not None  # see available in PLANNERS
    return NominalPlanner(scenario.model, scenario.N, scenario.xG, scenario.obstacles, **scenario.cbf_planner)


class IPOPTPlanner:
    """A nominal trajectory around the obstacles, without feedback or margins."""

    def __init__(self, scenario: Scenario, config: ExperimentConfig):
        self.scenario = scenario

    def settings(self) -> dict[str, Any]:
        weights = {name: describe_array(value) for name, value in (self.scenario.cbf_planner or {}).items()}
        return {"planner": "nominal", **weights}

    def solve(self) -> Planned:
        start = time.perf_counter()
        solution = nominal_planner(self.scenario).solve(self.scenario.x0)
        seconds = time.perf_counter() - start
        if solution is None:
            return Planned("infeasible", None, seconds, "IPOPT finds no nominal trajectory")
        return Planned("converged", without_feedback(self.scenario, *solution), seconds)


class StraightPlanner:
    """At constant speed from the start to the goal, for a model whose first inputs are its velocity."""

    def __init__(self, scenario: Scenario, config: ExperimentConfig):
        self.scenario = scenario

    def settings(self) -> dict[str, Any]:
        return {"planner": "straight"}

    def solve(self) -> Planned:
        scenario = self.scenario
        assert scenario.xG is not None
        share = np.linspace(0, 1, scenario.N + 1)
        states = scenario.x0[:, None] + (scenario.xG - scenario.x0)[:, None] * share
        velocity = (scenario.xG - scenario.x0)[: scenario.model.nu] / (scenario.N * scenario.model.dt)
        return Planned("converged", without_feedback(scenario, states, np.tile(velocity[:, None], scenario.N)), 0.0)


def without_feedback(scenario: Scenario, x: np.ndarray, u: np.ndarray) -> Mapping[str, np.ndarray]:
    """The entries of a stored plan, whose feedback is zero."""
    states, inputs, measurements = ((scenario.N + 1) * size for size in (scenario.model.nx, scenario.model.nu, scenario.model.ny))
    return {"nominal_traj": x, "nominal_input": u, "Phi_xx": np.eye(states), "Phi_ux": np.zeros((inputs, states)),
            "Phi_xy": np.zeros((states, measurements)), "Phi_uy": np.zeros((inputs, measurements))}


def always(scenario: Scenario) -> bool:
    return True


def has_cbf_planner(scenario: Scenario) -> bool:
    return scenario.cbf_planner is not None


def has_one_goal(scenario: Scenario) -> bool:
    return scenario.xG is not None and scenario.xG.ndim == 1  # not one for each step


@dataclass(frozen=True)
class PlannerEntry:
    make: Callable[[Scenario, ExperimentConfig], ExperimentPlanner]
    needs: RobotNeeds = ANY_ROBOT
    available: Callable[[Scenario], bool] = always  # whether a scenario has what the planner needs


PLANNERS: dict[str, PlannerEntry] = {
    "sls": PlannerEntry(SLSPlanner),  # ours
    "nominal": PlannerEntry(IPOPTPlanner, available=has_cbf_planner),
    # a robot whose inputs are the velocity of its position: for another one, the plan would be wrong without an error
    "straight": PlannerEntry(StraightPlanner, RobotNeeds(coordinates(None, x="m", y="m"), coordinates(None, vx="m/s", vy="m/s")),
                             available=has_one_goal),
}
