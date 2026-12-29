"""The learned CBF baseline: a nominal plan, filtered by a barrier function that a network reads off camera images.

A variant of Tong, Dawson and Fan, "Enforcing safety for vision-based controllers via control barrier functions and
neural radiance fields" (2023), after its code (https://github.com/oscart01/nerf_cbf_controller, Apache-2.0) and that of our
earlier comparison (https://github.com/nexuszhan/VISION-SLS, branch benchmark): a renderer shows what the camera would
see after an input, and a network trained on images takes the place of the NeRF's depth.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from vision_sls.contracts import RobotNeeds, coordinates
from vision_sls.interfaces import Information, Observations, Plan
from vision_sls.solver.nlp import NLP

Distance = Callable[[np.ndarray], np.ndarray]  # from states [n, nx] to the distance to the nearest obstacle [n], in m


class NominalPlanner:
    """The nominal trajectory from a state to the goal, without margins: from IPOPT."""

    def __init__(self, model: Any, N: int, goal: np.ndarray, obstacles: Any, Q: np.ndarray, R: np.ndarray, Qf: np.ndarray,
                 guess: np.ndarray):
        """:param guess: the state at which IPOPT starts, for all steps. It decides on which side to pass an obstacle"""
        self.goal = np.asarray(goal, dtype=float)
        self.nlp = NLP(N, Q, R, model, Qf, obstacles, init_guess=np.concatenate([np.tile(guess, N + 1), np.zeros(N * model.nu)]))

    def solve(self, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """States [nx, N + 1] and inputs [nu, N], or None if IPOPT finds none."""
        solution = self.nlp.solve(x0, self.goal)
        return (solution["primal_x"], solution["primal_u"]) if solution["success"] else None


class LearnedCBFPolicy:
    """Follows the nominal inputs while they are safe. Else it samples other inputs, takes the safe one that is closest,
    and plans again from the next state.

    With h(x) = margin - distance(x), an input is safe if h(next x) <= decay * h(x). It is for the 4D car (states: see
    Unicycle), and computes one environment after the other, except for the images.

    It observes the true state, and the renderer shows it any state that it asks for: SLSPolicy has neither.
    """

    information = Information(observes=frozenset({"state"}), knows=frozenset({"plan", "model", "obstacles", "renderer"}))
    needs = RobotNeeds(coordinates(None, x="m", y="m", heading="rad") + coordinates("body", speed="m/s"),
                       coordinates("body", yaw_rate="rad/s", acceleration="m/s^2"))

    def __init__(self, plan: Plan, model: Any, planner: NominalPlanner, distance: Distance, num_envs: int,
                 margin: float = 0.1, decay: float = 0.5, samples: int = 10, attempts: int = 10):
        """
        :param plan: its nominal inputs are the first to follow
        :param planner: for new plans
        :param samples: inputs drawn at once
        :param attempts: draws without a safe input before giving up. The original gives up after 0.5 s instead, so that
            its results depend on the computer
        """
        self.plan, self.planner, self.distance = plan, planner, distance
        self.margin, self.decay, self.samples, self.attempts = margin, decay, samples, attempts
        nx, nu = model.nx, model.nu
        self.lowest, self.highest = -model.g[2 * nx + nu :], model.g[nx : nx + nu]
        self.dynamics, self.nw, self.dt = model.batched_step(), model.nw, model.dt
        self.inputs: list[np.ndarray | None] = [None] * num_envs  # to follow, [steps, nu]
        self.step = np.zeros(num_envs, dtype=int)  # of these inputs
        self.outdated = np.zeros(num_envs, dtype=bool)  # after an input that they do not have
        self.arrived = np.zeros(num_envs, dtype=bool)
        self.random = [np.random.default_rng(env) for env in range(num_envs)]

    def reset(self, env_ids: np.ndarray) -> None:
        for env in env_ids:
            self.inputs[env], self.random[env] = self.plan.nominal_u.T, np.random.default_rng(env)
        self.step[env_ids], self.outdated[env_ids], self.arrived[env_ids] = 0, False, False

    def act(self, observations: Observations) -> np.ndarray:
        states = np.asarray(observations["state"], dtype=float)
        self.arrived |= at_goal(states, self.planner.goal)
        # the original stops the run at the goal
        actions = np.column_stack([np.zeros(len(states)), -states[:, 3] / self.dt])
        moving = np.flatnonzero(~self.arrived)
        if moving.size:
            for env in moving:
                actions[env] = self.intended(env, states[env])
            limits = self.decay * self.barrier(states[moving])
            safe = self.barrier(self.predict(states[moving], actions[moving])) <= limits
            for env, limit in zip(moving[~safe], limits[~safe], strict=True):
                actions[env] = self.closest_safe(states[env], actions[env], limit, self.random[env])
                self.outdated[env] = True
            self.step[moving] += 1
        return np.clip(actions, self.lowest, self.highest)

    def intended(self, env: int, state: np.ndarray) -> np.ndarray:
        """The next input of the plan, or steer to the goal without one."""
        if self.outdated[env]:
            found = self.planner.solve(state)
            # from its first input: if that one is skipped, the car often gets stuck
            self.inputs[env], self.step[env], self.outdated[env] = None if found is None else found[1].T, 0, False
        inputs = self.inputs[env]
        if inputs is None or self.step[env] >= len(inputs):
            return steer(state, self.planner.goal)
        return inputs[self.step[env]]

    def predict(self, states: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        return self.dynamics(states, inputs, np.zeros((len(states), self.nw)))

    def barrier(self, states: np.ndarray) -> np.ndarray:
        return self.margin - self.distance(states)

    def closest_safe(self, state: np.ndarray, intended: np.ndarray, limit: float, random: np.random.Generator) -> np.ndarray:
        """Of the first draw with safe inputs, the one closest to the intended input. Zero if there is none."""
        for _ in range(self.attempts):
            inputs = np.clip(random.normal(size=(self.samples, len(intended))), self.lowest, self.highest)
            safe = inputs[self.barrier(self.predict(np.tile(state, (self.samples, 1)), inputs)) <= limit]
            if len(safe):
                return safe[np.argmin(np.linalg.norm(safe - intended, axis=1))]
        return np.zeros_like(intended)


def at_goal(states: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Within 0.15 m of the goal and slower than 0.75 m/s, where the original stops a run. States: [n, nx]."""
    return (np.linalg.norm(states[:, :2] - goal[:2], axis=1) <= 0.15) & (np.abs(states[:, 3]) <= 0.75)


def steer(state: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Turn towards the goal and drive at a speed that grows with the distance."""
    dx, dy = goal[:2] - state[:2]
    error = np.arctan2(dy, dx) - state[2]
    return np.array([3.0 * np.arctan2(np.sin(error), np.cos(error)), 2.0 * (1.5 * np.hypot(dx, dy) - state[3])])
