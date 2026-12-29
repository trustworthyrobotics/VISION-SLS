"""The components of an experiment and how they meet.

    plan = planner.solve(x0, goal, obstacles)                  # vision_sls.solver: mathematics only
    policy.reset(env_ids)                                      # vision_sls.control: a batch of environments
    observations = simulator.observe(states)                   # vision_sls.simulation: states, or camera images
    measurements = perception.measure(observations, noise)     # vision_sls.perception
    actions = policy.act({"measurement": ..., "state": ...})   # only what the policy declares it observes
    states = simulator.step(states, actions, disturbances)
    rates = evaluator.metrics(states)                          # vision_sls.evaluation

From the policy on, everything has one row per environment: states are [num_envs, nx], and so on.

Each one sees only these interfaces: the solver knows no simulator, network or figure, and a new simulator, network
or policy is one more class that follows them, with an entry in vision_sls.experiments.components.

Policies are Protocols, not base classes: a policy from another library (a PPO or diffusion policy, a network trained
by imitation) fits as it is, without inheriting from anything here.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, get_args, runtime_checkable

import numpy as np

from vision_sls.contracts import Array, one_of

# what the components exchange; the evaluator and the perceptions check it. num_envs: environments of the batch
STATES = Array(("num_envs", "nx"))
INPUTS = Array(("num_envs", "nu"))
IMAGE = Array((None, None, 3), "uint8")  # height, width, RGB from 0 to 255
SCAN = Array((None,), "float")  # rays [m]


@dataclass(frozen=True)
class Plan:
    """A nominal trajectory and the system responses of its feedback, as the planner stores them."""

    nominal_x: np.ndarray  # [nx, N + 1]
    nominal_u: np.ndarray  # [nu, N]
    # Block matrices, lower block triangular: block (k, j) is how the noise of step j moves the state or input of step k
    Phi_xx: np.ndarray  # [(N + 1) nx, (N + 1) nx], state from process noise
    Phi_ux: np.ndarray  # [(N + 1) nu, (N + 1) nx], input from process noise
    Phi_xy: np.ndarray  # [(N + 1) nx, (N + 1) ny], state from measurement noise
    Phi_uy: np.ndarray  # [(N + 1) nu, (N + 1) ny], input from measurement noise

    def __post_init__(self) -> None:
        Array((None, None)).check("the plan has nominal_u", self.nominal_u)
        Array((None, None)).check("the plan has Phi_xy", self.Phi_xy)
        steps, nx, nu = self.horizon + 1, len(self.nominal_x), len(self.nominal_u)
        states, inputs, measurements = steps * nx, steps * nu, steps * self.ny
        for name, shape in {"nominal_x": (nx, steps), "Phi_xx": (states, states), "Phi_ux": (inputs, states),
                            "Phi_xy": (states, measurements), "Phi_uy": (inputs, measurements)}.items():
            Array(shape).check(f"the plan has {name}", getattr(self, name))

    @property
    def ny(self) -> int:
        return self.Phi_xy.shape[1] // (self.horizon + 1)

    @property
    def horizon(self) -> int:
        return self.nominal_u.shape[1]

    @classmethod
    def from_mapping(cls, stored: Mapping[str, np.ndarray]) -> "Plan":
        """From the entries of a stored plan, data/<name>.npz."""
        return cls(stored["nominal_traj"], stored["nominal_input"], stored["Phi_xx"], stored["Phi_ux"],
                   stored["Phi_xy"], stored["Phi_uy"])

    @classmethod
    def load(cls, path: str | Path) -> "Plan":
        with np.load(path) as stored:
            return cls.from_mapping(stored)


@runtime_checkable
class Planner(Protocol):
    """Solves the planning problem: trajectory, feedback and its constraint tightening."""

    def solve(self, x0: np.ndarray, xG: np.ndarray | None, obstacles: Any) -> Any: ...


# Names that are compared between components. mypy finds a misspelled one before running, one_of when it is used
Observed = Literal["measurement", "state", "image"]  # what a policy can observe, see Information
Measured = Literal["output", "state"]  # what a measurement is, see Information
Sensed = Literal["state", "image", "scan"]  # what a simulator gives, and a perception takes: STATES, IMAGE or SCAN
OBSERVATIONS: tuple[str, ...] = get_args(Observed)
MEASURES: tuple[str, ...] = get_args(Measured)
SENSED: tuple[str, ...] = get_args(Sensed)


@dataclass(frozen=True)
class Information:
    """What a policy is given, so that comparisons between policies can account for it.

    observes: per step, a subset of Observed. "measurement": y_t, of the state before, as the planner assumes,
        through the perception. "state": the true state x_t. "image": what the camera sees, as the measurement does.
    knows: beforehand, such as "plan", "model" (equations, constraints), "noise bound". "renderer": it may render the
        image of any state, so the simulator has to have a camera.
    measures: what it takes the measurement for: "output", the C x of the planner's model, or "state", the state itself.
    """

    observes: frozenset[Observed] = frozenset()
    knows: frozenset[str] = frozenset()
    measures: Measured = "output"

    def __post_init__(self) -> None:
        unknown = set[str](self.observes) - set(OBSERVATIONS)
        if unknown:
            raise ValueError(f"cannot observe {sorted(unknown)}, choose from {', '.join(OBSERVATIONS)}")
        one_of("measures", self.measures, MEASURES)

    def to_dict(self) -> dict[str, list[str]]:
        return {"observes": sorted(self.observes), "knows": sorted(self.knows)}


Observations = dict[str, Any]  # name in Observed -> [num_envs, ...] array, or tensor for a torch policy


@runtime_checkable
class Policy(Protocol):
    """Computes the inputs of a batch of environments, which advance together, one step per call to act.

    A policy written for torch sets an attribute device: it then gets torch tensors on that device, and may return one.
    """

    information: Information

    def reset(self, env_ids: np.ndarray) -> None:
        """Start new runs in these environments, out of range(num_envs)."""

    def act(self, observations: Observations) -> Any:
        """Inputs of all environments, [num_envs, nu], from what they observe at this step."""
        ...


@runtime_checkable
class Simulator(Protocol):
    """The robots and their surroundings, one row per environment. Without state of its own: several runs can share one."""

    def initial_state(self, x0: np.ndarray, deviation: np.ndarray | None) -> np.ndarray:
        """Where a run starts: the planned start, moved by a deviation of the initial state."""
        ...

    def step(self, states: np.ndarray, inputs: np.ndarray, disturbances: np.ndarray) -> np.ndarray:
        """The next states [num_envs, nx], under inputs [num_envs, nu] and process disturbances [num_envs, nw]."""
        ...

    def observe(self, states: np.ndarray) -> Any:
        """What the sensor gets at each state [num_envs, nx]: the states themselves, or a list of camera images (IMAGE)
        or LiDAR scans (SCAN)."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class Perception(Protocol):
    """From what the sensor gets to measurements, in the coordinates of the planner: y = C x + noise."""

    def measure(self, observations: Any, noise: np.ndarray) -> np.ndarray:
        """Measurements [num_envs, ny], from what Simulator.observe returns.

        :param noise: [num_envs, nv], drawn for this step; a perception that has its own may ignore it

        A trained one may have an attribute C, the matrix that it was trained for: it has to be that of the planner's model.
        """
        ...
