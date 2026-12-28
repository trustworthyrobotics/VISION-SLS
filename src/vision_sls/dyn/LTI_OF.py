from typing import Any

from vision_sls.dyn.LTI import LTI
from vision_sls.dyn.model import Vector


class LTI_OF(LTI):
    """LTI with measurements y_{k+1} = C x_k + F v_{k+1}."""

    def __init__(self) -> None:
        self.C: Any = None  # measurement matrix y = Cx
        self.F: Any = None  # measurement noise y = Cx + Fw
        super().__init__()

    def measurement(self, x: Vector) -> Vector:  # type: ignore[override]  # linear: without noise
        return self.C @ x

    def assign_dimensions(self) -> None:
        super().assign_dimensions()
        self.ny = self.C.shape[0]
        self.nv = self.F.shape[1]
