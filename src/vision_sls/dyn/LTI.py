from typing import Any

import numpy as np
from scipy.linalg import solve_discrete_are

from vision_sls.dyn.model import Model, Vector


class LTI(Model):
    """x_{k+1} = A x_k + B u_k. E scales the noise of a step directly, not of a time derivative."""

    def __init__(self) -> None:
        super().__init__()
        self.A: Any = None
        self.B: Any = None
        self.E: Any = None
        self.Kf: np.ndarray | None = None

    def ddyn(self, x: Vector, u: Vector, k: int) -> Vector:  # type: ignore[override]  # k: the step, not used
        return self.A @ x + self.B @ u

    def assign_dimensions(self) -> None:
        self.nx = self.A.shape[0]
        self.nu = self.B.shape[1]
        self.nw = self.E.shape[1]

        self.ni = self.G.shape[0]
        self.ni_f = self.Gf.shape[0]

    def build_G_constraints(self, Hx: np.ndarray, hx: np.ndarray, Hu: np.ndarray, hu: np.ndarray) -> None:
        self.G = np.block([
            [Hx, np.zeros((Hx.shape[0], Hu.shape[1]))],
            [np.zeros((Hu.shape[0], Hx.shape[1])), Hu]
        ])

        self.g = np.concatenate([hx, hu])

    def build_controller(self, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Sets and returns the gain Kf of the infinite-horizon LQR, u = -Kf x."""
        P = solve_discrete_are(self.A, self.B, Q, R)
        self.Kf = np.linalg.solve(R + self.B.T @ P @ self.B, self.B.T @ P @ self.A)
        return self.Kf
