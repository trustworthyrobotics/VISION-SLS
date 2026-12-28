from typing import Any

import casadi as ca
import numpy as np

from vision_sls.dyn.model import Vector
from vision_sls.dyn.quad_10d import Quad10d


class Quad10d_OF(Quad10d):
    """Quadrotor measured by a learned perception: y = C x + diag(e(x)) v, with the learned noise bound e.

    The measurement [5] is the output of the network, a mix of position [m] and tilt angles [rad] without a unit of its
    own.
    """

    def __init__(self, noise_bound: Any = None):
        Quad10d.__init__(self)
        self.ny = 5
        self.nv = 5

        self.C = np.array([[0.33892232, -0.78248858, 0.15168084, 0., 0., 0., -0.27302152, -0.41868305, 0., 0.],
                            [-0.47416508, -0.61890107, -0.22137581, 0., 0., 0., 0.23519689, 0.53647381, 0., 0.],
                            [0.78267038, -0.04408706, -0.32603681, 0., 0., 0., 0.42114031, 0.31909937, 0., 0.],
                            [0.06873424, -0.04491888, 0.89008391, 0., 0., 0., 0.4032591, 0.19593541, 0., 0.],
                            [0.21079303, 0.04344413, 0.17757122, 0., 0., 0., -0.72400945, 0.63083881, 0., 0.]])
        self.F = 0.05 * np.eye(self.ny)
        if noise_bound is None:
            from vision_sls.perception.bounds import QuadrotorNoiseBound

            noise_bound = QuadrotorNoiseBound()
        self.noise_bound = noise_bound

    def measurement(self, x: Vector, v: Vector) -> Vector:
        e = self.get_disturbance(x, 1.)
        if isinstance(x, ca.MX):
            measurement = self.C @ x + ca.diag(e) @ v
        else:
            measurement = self.C @ x + np.diag(e) @ v

        return measurement

    def get_disturbance(self, x: Vector, scale: float = 1.0) -> Vector:
        return self.noise_bound(x, scale)
