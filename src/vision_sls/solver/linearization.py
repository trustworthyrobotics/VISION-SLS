"""Linearisation of a nonlinear model along a trajectory."""

from typing import Any

import casadi as ca
import numpy as np


class Linearizer:
    """Jacobians of x+ = ddyn(x, u, w) and y = measurement(x, v) at zero noise.

    :param delayed_process_noise: E_j, the noise that enters x_j, comes from the step before, as x_j does: from x_{j-1}
        and u_{j-1}. Otherwise from x_j and u_j, as in the paper.
    """

    def __init__(self, m: Any, *, delayed_process_noise: bool = True):
        self.m, self.delayed_process_noise = m, delayed_process_noise
        x, u, w, v, xp = (ca.MX.sym(name, n) for name, n in
                          (("x", m.nx), ("u", m.nu), ("w", m.nw), ("v", m.nv), ("xp", m.nx)))
        ddyn, meas = m.ddyn(x, u, w, m.dt), m.measurement(x, v)

        def noise_free(name: str, inputs: list, expression: Any) -> ca.Function:
            zeros = [ca.DM.zeros(m.nw, 1), ca.DM.zeros(m.nv, 1)]
            return ca.Function(name, inputs, ca.substitute([expression], [w, v], zeros))

        self.A_fun = noise_free("A_fun", [x, u], ca.jacobian(ddyn, x))
        self.B_fun = noise_free("B_fun", [x, u], ca.jacobian(ddyn, u))
        self.E_fun = noise_free("E_fun", [x, u], ca.jacobian(ddyn, w))
        self.C_fun = noise_free("C_fun", [x], ca.jacobian(meas, x))
        self.F_fun = noise_free("F_fun", [x], ca.jacobian(meas, v))
        self.offset_fun = noise_free("offset_fun", [x, u, xp], ddyn - xp)

    def along(self, x: np.ndarray, u: np.ndarray) -> dict[str, list]:
        """Lists of matrices along the states x [nx, N + 1] and inputs u [nu, N]."""
        m, N = self.m, u.shape[1]
        u_end = np.column_stack([u, np.zeros(m.nu)])  # no input at the last step
        E_steps = [max(k - 1, 0) if self.delayed_process_noise else k for k in range(N + 1)]
        E = [np.array(self.E_fun(x[:, k], u_end[:, k])) for k in E_steps]
        F = [np.array(self.F_fun(x[:, max(k - 1, 0)])) for k in range(N + 1)]
        E[0], F[0] = getattr(m, "E_init", E[0]), getattr(m, "F_init", F[0])
        return {
            "A_list": [np.array(self.A_fun(x[:, k], u[:, k])) for k in range(N)],
            "B_list": [np.array(self.B_fun(x[:, k], u[:, k])) for k in range(N)],
            "C_list": [np.array(self.C_fun(x[:, k])) for k in range(N)],
            "E_list": E,
            "F_list": F,
            # distance to the constraints, the last one for the terminal constraints
            "g_list": [m.g - m.G @ ca.vertcat(x[:, k], u[:, k]) for k in range(N)] + [m.gf - m.Gf @ ca.DM(x[:, N])],
            "c_offset_list": [self.offset_fun(x[:, k], u[:, k], x[:, k + 1]) for k in range(N)],
        }
