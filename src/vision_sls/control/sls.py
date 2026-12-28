"""Policies that follow a plan: output feedback from its system responses, or its nominal inputs."""

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.linalg import solve, solve_triangular

from vision_sls.interfaces import Information, Observations, Plan


def measured_step(t: int) -> int:
    """The state measured at time step t. As in the planner, the measurement sees the state before, and the first
    one sees the initial state."""
    return max(t - 1, 0)


def feedback_gain(Phi_xx: np.ndarray, Phi_ux: np.ndarray, Phi_xy: np.ndarray, Phi_uy: np.ndarray) -> np.ndarray:
    """K = Phi_uy - Phi_ux Phi_xx^-1 Phi_xy, from the block matrices of a plan, without computing the inverse.

    Phi_xx is lower triangular with ones on the diagonal: the noise of a step moves the state of that step by itself, and
    no earlier one. So it is never singular, and forward substitution is enough. The SDP gives this structure only up to
    its tolerance: then it takes a general solve.
    """
    if np.array_equal(np.triu(Phi_xx), np.eye(len(Phi_xx))):
        states = solve_triangular(Phi_xx, Phi_xy, lower=True, unit_diagonal=True)
    else:
        states = solve(Phi_xx, Phi_xy)
    return Phi_uy - Phi_ux @ states


class SLSPolicy:
    """u_t = nominal u_t + K_t (measurements so far - their nominal values), with K = Phi_uy - Phi_ux Phi_xx^-1 Phi_xy.

    Every later input depends on each measurement, so a missing or invalid one raises an error instead of an input.
    All environments at the same time step are computed at once. TorchSLSPolicy does the same on a GPU.
    """

    information = Information(observes=frozenset({"measurement"}), knows=frozenset({"plan", "model"}))

    def __init__(self, plan: Plan, C: np.ndarray, num_envs: int):
        """:param C: measurement matrix of the planner's model, gives the nominal measurements"""
        self.plan, self.C = plan, np.asarray(C)
        self.gain = feedback_gain(plan.Phi_xx, plan.Phi_ux, plan.Phi_xy, plan.Phi_uy)
        N, ny = plan.horizon, self.C.shape[0]
        self.nominal = plan.nominal_u.T  # [N, nu]
        self.expected = (self.C @ plan.nominal_x[:, [measured_step(t) for t in range(N)]]).T  # [N, ny]
        self.innovation = np.zeros((num_envs, N * ny))  # measurements - expected, step after step
        self.t = np.zeros(num_envs, dtype=int)

    def reset(self, env_ids: np.ndarray) -> None:
        self.innovation[env_ids] = 0.0
        self.t[env_ids] = 0

    def act(self, observations: Observations) -> np.ndarray:
        measurements = np.asarray(observations["measurement"], dtype=float)
        self.check(measurements, np.isfinite)
        return self.feedback(measurements, np.zeros((len(self.t), self.nominal.shape[1])))

    def check(self, measurements: Any, isfinite: Callable[[Any], Any]) -> None:
        shape = (len(self.t), self.C.shape[0])
        if tuple(measurements.shape) != shape:
            raise ValueError(f"the measurements must have shape {shape}, got {tuple(measurements.shape)}")
        finite = isfinite(measurements).all(1)
        if not finite.all():
            env = finite.tolist().index(False)
            raise ValueError(f"the measurement of environment {env} at step {self.t[env]} is not finite: {measurements[env]}")

    def feedback(self, measurements: Any, inputs: Any) -> Any:
        """Fill in the inputs, [num_envs, nu]. The same code for numpy arrays and torch tensors."""
        nu, ny = inputs.shape[1], measurements.shape[1]
        steps = np.unique(self.t)  # one, unless some environments were reset
        for t in steps:
            envs = slice(None) if len(steps) == 1 else np.flatnonzero(self.t == t)
            self.innovation[envs, t * ny : (t + 1) * ny] = measurements[envs] - self.expected[t]
            gain = self.gain[t * nu : (t + 1) * nu, : (t + 1) * ny]
            inputs[envs] = self.nominal[t] + self.innovation[envs, : (t + 1) * ny] @ gain.T
        self.t += 1
        return inputs


class OpenLoopPolicy:
    """The nominal inputs, whatever is measured."""

    information = Information(knows=frozenset({"plan"}))

    def __init__(self, plan: Plan, num_envs: int):
        self.plan = plan
        self.t = np.zeros(num_envs, dtype=int)

    def reset(self, env_ids: np.ndarray) -> None:
        self.t[env_ids] = 0

    def act(self, observations: Observations) -> np.ndarray:
        inputs = self.plan.nominal_u[:, self.t].T
        self.t += 1
        return inputs
