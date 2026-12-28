from typing import Any

import numpy as np

from vision_sls.dyn.LTV import LTV
from vision_sls.dyn.model import Vector


class LTV_OF(LTV):
    """LTV with measurements y_{k+1} = C_k x_k + F_{k+1} v_{k+1}; F_0 is for the first measurement."""

    def __init__(self, m: Any, N: int):
        super().__init__(m, N)
        ny = m.ny
        nv = m.nv
        self.nv = nv
        self.ny = ny
        self.C_list = [np.zeros((self.ny, self.nx)) for _ in range(N)]
        self.F_list = [np.zeros((self.ny, self.nv)) for _ in range(N + 1)]

    def update_model(  # type: ignore[override]  # and the measurements
            self, new_list_A: list, new_list_B: list, new_list_E: list, new_list_g: list, new_list_C: list,
            new_list_F: list) -> None:
        super().update_model(new_list_A, new_list_B, new_list_E, new_list_g)
        self.C_list = new_list_C
        self.F_list = new_list_F

    def measurement(self, x: Vector, k: int) -> Vector:  # type: ignore[override]  # linear: without noise
        return self.C_list[k] @ x

    def assign_dimensions(self) -> None:
        super().assign_dimensions()
        self.ny = self.C_list[0].shape[0]
        self.nv = self.F_list[0].shape[1]
