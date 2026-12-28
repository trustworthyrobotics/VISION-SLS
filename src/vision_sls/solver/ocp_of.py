from typing import Any

import numpy as np

from vision_sls.dyn.LTI_OF import LTI_OF
from vision_sls.dyn.LTV_OF import LTV_OF
from vision_sls.solver.ocp import OCP


class OCP_OF(OCP):
    def __init__(self, N: int, Q: np.ndarray, R: np.ndarray, m: Any, Qf: np.ndarray, Q_reg: np.ndarray | None = None,
                 R_reg: np.ndarray | None = None, Q_reg_f: np.ndarray | None = None):
        super().__init__(N, Q, R, m, Qf, Q_reg, R_reg, Q_reg_f)
        self.C_list = None
        self.F_list = None

    def initialize_list_dynamics(self) -> None:
        """
        Initialize the linear dynamics.
        :return:
        """
        # initialize A, B, E
        super().initialize_list_dynamics()
        m = self.m

        if isinstance(m, LTI_OF):
            self.C_list = [m.C for _ in range(self.N)]
            self.F_list = [m.F for _ in range(self.N + 1)]

        elif isinstance(m, LTV_OF):
            self.C_list = m.C_list
            self.F_list = m.F_list
        else:
            raise ValueError('Model type not supported')

    @staticmethod
    def kalman_step(A: np.ndarray, C: np.ndarray, Q: np.ndarray, R: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One step of a Kalman filter, for comparison with the estimation in our controller.

        :param S: covariance of the state before the step; Q and R those of the process and sensor noise
        :return: gain L and covariance of the state after the measurement
        """
        S_pred = A @ S @ A.T + Q
        L = np.linalg.solve(C @ S_pred @ C.T + R, C @ S_pred).T
        return L, S_pred - L @ C @ S_pred


