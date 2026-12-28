"""What the SCP carries from one iteration to the next."""

from dataclasses import dataclass, field
from typing import Any

import casadi as ca
import numpy as np

from vision_sls.solver.tube import SystemResponse


@dataclass
class SCPIteration:
    """The current plan, its linearisation, and the tube and duals of the last subproblem.

    It starts with the initial trajectory. The other fields are set during the first iteration: reading one before is an
    AttributeError, not a None or NaN that goes on into the solver.
    """

    # the plan
    primal_x: np.ndarray  # [nx, N + 1]
    primal_u: np.ndarray  # [nu, N]
    primal_vec: np.ndarray  # the variables of the QP: x0, u0, x1, u1, ..., xN, terminal slacks
    dual_vec: np.ndarray
    initial_x: np.ndarray  # trajectory that the SCP started from
    initial_u: np.ndarray
    cost_nominal: float
    iterations: int = 0  # index of the current one

    # linearisation around the plan before the last step, one matrix per time step, see Linearizer.along
    A_list: list[np.ndarray] = field(init=False)
    B_list: list[np.ndarray] = field(init=False)
    C_list: list[np.ndarray] = field(init=False)
    E_list: list[np.ndarray] = field(init=False)
    F_list: list[np.ndarray] = field(init=False)
    g_list: list[ca.DM] = field(init=False)  # distance to the constraints
    c_offset_list: list[ca.DM] = field(init=False)  # gap between a step of the dynamics and the next state

    # the last step
    delta_vec: np.ndarray = field(init=False)  # change of the states and inputs
    tube_converged: bool = field(init=False)  # fast-SLS did, so the tube is that of the plan

    # the tube, and how it tightens the constraints: of each step, and of the last one (_f)
    response: SystemResponse = field(init=False)
    backoff: np.ndarray = field(init=False)  # [N, ni]
    backoff_f: np.ndarray = field(init=False)  # [ni_f]
    backoff_x: np.ndarray = field(init=False)  # [N + 1, nx]
    backoff_u: np.ndarray = field(init=False)  # [N, nu]
    backoff_process: np.ndarray = field(init=False)  # the part of the process noise
    backoff_process_f: np.ndarray = field(init=False)
    backoff_measurement: np.ndarray = field(init=False)  # the part of the sensor noise
    backoff_measurement_f: np.ndarray = field(init=False)
    initial_backoff_x: np.ndarray = field(init=False)  # after the first iteration

    # duals of the constraints, and per noise term
    dual_mu: np.ndarray = field(init=False)
    dual_mu_f: np.ndarray = field(init=False)
    dual_eta: np.ndarray = field(init=False)
    dual_eta_f: np.ndarray = field(init=False)

    cost_tube: float = field(init=False)
    cost: float = field(init=False)

    def entries(self) -> dict[str, Any]:
        """Those that are set, by name."""
        return dict(vars(self))
