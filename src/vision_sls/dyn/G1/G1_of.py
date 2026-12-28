import numpy as np

from vision_sls.dyn.G1.G1 import G1
from vision_sls.dyn.model import Vector


class G1OF(G1):
    """G1 that measures its configuration q [30]: pose of the pelvis and joint angles, in the units of the state."""

    def __init__(self, process_noise: float = 5e-2, measurement_noise: float = 1e-3) -> None:
        G1.__init__(self, process_noise=process_noise)
        self.ny = 30
        self.nv = 30

        self.C = np.eye(self.nx)[:self.ny]
        self.F = measurement_noise * np.eye(self.ny)

    def measurement(self, x: Vector, v: Vector) -> Vector:
        measurement = self.C @ x + self.F @ v

        return measurement
