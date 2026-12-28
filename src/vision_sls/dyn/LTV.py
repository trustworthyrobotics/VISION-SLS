from typing import Any

import numpy as np

from vision_sls.dyn.model import Model, Vector


class LTV(Model):
    """x_{k+1} = A_k x_k + B_k u_k: a nonlinear model linearised along a trajectory, in deviations from it.

    A, B have N entries; E and the bounds g have N + 1, E_0 for the initial state and g_N for the terminal constraints.
    """

    def __init__(self, m: Any, N: int):
        # m is a nonlinear model
        self.N = N
        self.nx = m.nx
        self.nu = m.nu
        self.nw = m.nw
        self.G = m.G
        self.ni = m.ni
        self.Gf = m.Gf
        self.gf = m.gf
        self.ni_f = m.ni_f
        self.A_list = [np.zeros((self.nx, self.nx)) for _ in range(N)]
        self.B_list = [np.zeros((self.nx, self.nu)) for _ in range(N)]
        self.E_list = [np.zeros((self.nx, self.nw)) for _ in range(N + 1)]
        self.g_list = [np.zeros(self.ni) for _ in range(N)]
        self.g_list.append(np.zeros(self.ni_f))

    def ddyn(self, x: Vector, u: Vector, k: int) -> Vector:  # type: ignore[override]  # k: the step
        return self.A_list[k] @ x + self.B_list[k] @ u

    def update_model(self, new_list_A: list, new_list_B: list, new_list_E: list, new_list_g: list) -> None:
        """
        Initialize the LTV dynamics.
        :return:
        """
        self.A_list = new_list_A
        self.B_list = new_list_B
        self.E_list = new_list_E
        self.g_list = new_list_g

    def update_constraints(self, G: Any, g: Any, Gf: Any, gf: Any) -> None:
        self.G = G
        if not isinstance(g, list):
            self.g_list = [g for _ in range(self.N)]
        else:
            self.g_list = g
        self.g_list.append(gf)
        self.Gf = Gf
        self.gf = gf

        self.assign_dimensions()

    def assign_dimensions(self) -> None:
        self.nx = self.A_list[0].shape[0]
        self.nu = self.B_list[0].shape[1]
        self.nw = self.E_list[0].shape[1]

        self.ni = self.G.shape[0]
        self.ni_f = self.Gf.shape[0]
