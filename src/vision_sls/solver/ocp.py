from collections.abc import Sequence
from typing import Any

import numpy as np

from vision_sls.dyn.LTI import LTI
from vision_sls.dyn.LTV import LTV

Obstacles = Sequence[tuple[np.ndarray, float]]  # center [2] and radius of each circle, in the units of the position


class OCP:
    def __init__(self, N: int, Q: np.ndarray, R: np.ndarray, m: Any, Qf: np.ndarray, Q_reg: np.ndarray | None = None,
                 R_reg: np.ndarray | None = None, Q_reg_f: np.ndarray | None = None):
        self.N = N
        self.Q = Q
        self.R = R
        self.m = m
        self.xf = np.zeros((m.nx, 1))
        self.Qf = Qf
        if Q_reg is not None:
            self.Q_reg = Q_reg
        else:
            self.Q_reg = np.eye(Q.shape[0])
        if R_reg is not None:
            self.R_reg = R_reg
        else:
            self.R_reg = np.eye(R.shape[0])
        if Q_reg_f is not None:
            self.Q_reg_f = Q_reg_f
        else:
            self.Q_reg_f = np.eye(Qf.shape[0])

        self.CONV_EPS = 1e-6

        # of the linear dynamics, from initialize_list_dynamics
        self.A_list: Any = None
        self.B_list: Any = None
        self.C_list: Any = None
        self.c_offset_list: Any = None

        self.E_list: Any = None
        self.F_list: Any = None

        self.g_list: Any = None

    def initialize_list_dynamics(self) -> None:
        """
        Initialize the linear dynamics. Assume time-invariant cost and constraints
        :return:
        """
        m = self.m
        # check if m is an instance of LTI, where LTI is a class
        if isinstance(m, LTI):
            self.A_list = [m.A for _ in range(self.N)]
            self.B_list = [m.B for _ in range(self.N)]
            self.E_list = [m.E for _ in range(self.N)]
            self.E_list.insert(0, m.E)
            self.g_list = [m.g for _ in range(self.N)]
            self.g_list.append(m.gf)
            self.c_offset_list = [np.zeros((m.nx, 1)) for _ in range(self.N)]

        elif isinstance(m, LTV):
            self.A_list = m.A_list
            self.B_list = m.B_list
            self.E_list = m.E_list
            self.g_list = m.g_list
            #todo: add here c_offset_list if needed
        else:
            raise ValueError('Model type not supported')

    #todo: not consistent: A, B should only be for linear dynamics

    @staticmethod
    def riccati_step(A: np.ndarray, B: np.ndarray, Cx: np.ndarray, Cu: np.ndarray,
                     Sk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = B.T @ Sk
        y = A.T @ Sk
        K = -np.linalg.solve(Cu + x @ B, x @ A)
        S = Cx + y @ A + y @ B @ K
        return K, S

    @staticmethod
    def riccati_step_cholesky(A: np.ndarray, B: np.ndarray, Cx: np.ndarray, Cu: np.ndarray,
                              Sk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = B.T @ Sk
        y = A.T @ Sk
        L = np.linalg.cholesky(Cu + x @ B)
        M = np.linalg.solve(L, x @ A)
        K = -np.linalg.solve(L.T, M)
        S = Cx + y @ A + y @ B @ K
        return K, S
