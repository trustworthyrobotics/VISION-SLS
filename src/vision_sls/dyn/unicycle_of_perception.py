from typing import Any

import numpy as np

from vision_sls.dyn.model import Vector
from vision_sls.dyn.unicycle import Unicycle


class Unicycle_OF(Unicycle):
    """Unicycle measured by a learned perception: y = C x + e(x) v, with the learned noise bound e.

    The measurement [3] is the output of the network, a mix of position [m] and heading [rad] without a unit of its own.
    """

    def __init__(self, noise_bound: Any = None):
        Unicycle.__init__(self)
        self.ny = 3
        self.nv = 3

        self.C = np.array([[0.97613788,  0.13243951, -0.17208897,  0.],
                            [-0.21648932,  0.66782951, -0.7121349,   0.],
                            [0.02088745,  0.73288924,  0.68002731,  0.]])
        if noise_bound is None:
            from vision_sls.perception.bounds import UnicycleNoiseBound

            noise_bound = UnicycleNoiseBound()
        self.noise_bound = noise_bound

    def measurement(self, x: Vector, v: Vector) -> Vector:
        e = self.get_disturbance(x, 1.) * np.eye(self.nv)
        measurement = self.C @ x + e @ v

        return measurement

    def get_disturbance(self, x: Vector, scale: float = 1.0) -> Vector:
        return self.noise_bound(x, scale)

    def plot_disturbance_map(self, ax: Any) -> Any:
        x_min, x_max = -0.5-3, 3.5-3
        y_min, y_max = -2.0, 2.0
        # Dense grid in x; replicate along y
        nx, ny = 300, 300
        x = np.linspace(x_min, x_max, nx)
        y = np.linspace(y_min, y_max, ny)
        X, Y = np.meshgrid(x, y)
        return ax.contourf(X, Y, self.get_disturbance(np.stack([X, Y])), levels=10, cmap="Greys")
