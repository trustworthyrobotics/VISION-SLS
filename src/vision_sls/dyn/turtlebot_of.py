from typing import Any

import numpy as np

from vision_sls.dyn.model import Vector
from vision_sls.dyn.turtlebot import Turtlebot


class Turtlebot_OF(Turtlebot):
    """TurtleBot of the hardware experiment, measured as y = C x + F v with a constant noise level F.

    The measurement [3] is the output of the network, a mix of position [m] and heading [rad] without a unit of its own.

    The bound fitted for its perception (vision_sls.perception.bounds.TurtlebotNoiseBound) is not used by the plan.
    """

    def __init__(self, noise_bound: Any = None):
        Turtlebot.__init__(self)
        self.ny = 3
        self.nv = 3

        self.C = np.array([[-0.1844,  0.0084, -0.9828, 0., 0.],
                           [-0.4349,  0.4429,  0.7840, 0., 0.],
                           [ 0.6103, -0.1929, -0.7683, 0., 0.]])
        self.F = 0.05 * np.eye(self.ny)
        self.noise_bound = noise_bound

    def measurement(self, x: Vector, v: Vector) -> Vector:
        measurement = self.C @ x + self.F @ v

        return measurement

    def get_disturbance(self, x: Vector, scale: float = 1.0) -> Vector:
        """The learned noise bound at x, which the plan does not use."""
        if self.noise_bound is None:
            from vision_sls.perception.bounds import TurtlebotNoiseBound

            self.noise_bound = TurtlebotNoiseBound()
        return self.noise_bound(x, scale)
