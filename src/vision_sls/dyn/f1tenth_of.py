from typing import Any

import casadi as ca
import numpy as np

from vision_sls.contracts import coordinates
from vision_sls.dyn.model import Model, Vector


class F1Tenth_OF(Model):
    """The F1/10 car in a hallway, measured as y = C x + F v through a LiDAR and a network. Integrated with Euler steps.

    State [3]: position across and along the hallway x, y [m]; heading [rad], counterclockwise from the x axis.
    Input [2]: velocity along x and y [m/s]. The heading moves with its noise only, and does not change the position.
    Frame: the center of the hallway, which is 1.5 m wide and leads along y.

    The measurement [3] is the output of the network, in rad. C is that of the original network, learned with it: its rows
    are the heading, up to the sign.
    """

    states = coordinates("hallway", x="m", y="m", heading="rad")
    inputs = coordinates("hallway", vx="m/s", vy="m/s")

    def __init__(self) -> None:
        self.nx = self.ny = self.nw = self.nv = 3
        self.nu = 2
        self.dt = 0.1
        self.discretization_method = "euler"

        self.G = np.vstack([np.eye(self.nx + self.nu), -np.eye(self.nx + self.nu)])
        self.ni = 2 * (self.nx + self.nu)
        x_max, x_min = np.array([0.75, 15.0, np.pi]), np.array([-0.75, -5.5, -0.1])  # x: the walls
        u_max = np.ones(self.nu)
        self.g = np.concatenate([x_max, u_max, -x_min, u_max])
        self.Gf = np.vstack([np.eye(self.nx), -np.eye(self.nx)])
        self.ni_f = 2 * self.nx
        self.gf = np.concatenate([x_max, -x_min])

        self.E_init = np.diag([0.5, 1e-3, 1e-3])
        self.E = 1e-2 * np.eye(self.nx)
        self.C = np.array([[-2.9168e-07, 5.5596e-07, 1.0],
                           [3.7727e-06, -1.6479e-06, 1.0],
                           [-3.4374e-05, 1.0705e-07, -1.0]])
        self.F = 0.5 * np.eye(self.ny)

    def ode(self, x: Vector, u: Vector, w: Vector) -> Vector:
        return ca.vertcat(u[0], u[1], 0.0) + self.E @ w

    def measurement(self, x: Vector, v: Vector) -> Vector:
        return self.C @ x + self.F @ v

    def plot_nominal_trajectory(self, X: np.ndarray, ax: Any) -> Any:
        ax.plot(X[0], X[1], "g-", linewidth=2.5)
        return ax

    @staticmethod
    def plot_tube_as_rectangle(backoff: np.ndarray, center: np.ndarray, ax: Any) -> Any:
        from matplotlib.patches import Rectangle

        ax.add_patch(Rectangle((center[0] - backoff[0], center[1] - backoff[1]), 2 * backoff[0], 2 * backoff[1],
                               facecolor="lightgreen", edgecolor="green", linewidth=2, alpha=0.3))
        return ax
