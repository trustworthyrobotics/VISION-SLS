"""Checks of a tube: how far the system responses are from the equations that define them, and from the best ones.

The tests use them; they also help when the solver or the dynamics change.
"""

import numpy as np

from vision_sls.solver.blocks import downshift, horizon_matrix, tensor_to_matrix
from vision_sls.solver.tube import LinearSystem, SystemResponse, TubeError


def _operators(system: LinearSystem, delay: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """I - Z A, Z B and C over the horizon, and the identity. With a delay, the measurements see the state of the step before."""
    steps, nx, ny = system.N + 1, system.nx, system.ny
    A, B, C = map(horizon_matrix, (system.A, system.B, system.C))
    Z, identity = downshift(steps, nx), np.eye(steps * nx)
    return identity - Z @ A, Z @ B, downshift(steps, ny) @ C if delay else C, identity


def _largest(difference: np.ndarray) -> float:
    return float(np.abs(difference).max())


def response_errors(system: LinearSystem, response: SystemResponse, delay: bool = True) -> dict[str, float]:
    """Largest violation of each of the four equations of the output-feedback responses."""
    I_ZA, ZB, C, identity = _operators(system, delay)
    xx, ux, xy, uy = map(tensor_to_matrix, (response.xx, response.ux, response.xy, response.uy))
    N, nu = system.N, system.nu
    inputs = slice(0, N * nu)  # the last input is not used
    return {"dynamics, process noise": _largest(I_ZA @ xx - ZB @ ux - identity),
            "dynamics, sensor noise": _largest(I_ZA @ xy - ZB @ uy),
            "states from measurements": _largest(xx @ I_ZA - xy @ C - identity),
            "inputs from measurements": _largest((ux @ I_ZA - uy @ C)[inputs])}


def feedback_error(system: LinearSystem, Phi_x: np.ndarray, Phi_u: np.ndarray) -> float:
    """Largest violation of the dynamics by the state-feedback responses."""
    I_ZA, ZB, _, identity = _operators(system, delay=False)
    return _largest(I_ZA @ tensor_to_matrix(Phi_x) - ZB @ tensor_to_matrix(Phi_u) - identity)


def observer_error(system: LinearSystem, Phi_x: np.ndarray, Phi_y: np.ndarray, delay: bool = True) -> float:
    """Largest violation of the equation of the observer by its responses."""
    I_ZA, _, C, identity = _operators(system, delay)
    return _largest(tensor_to_matrix(Phi_x) @ I_ZA - tensor_to_matrix(Phi_y) @ C - identity)


def optimal_observer(system: LinearSystem, delay: bool = True, solver: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The observer responses as one convex program, to compare with those of the Riccati recursion. Slow.

    :param solver: name in CVXPY, such as MOSEK; None for a free one
    :return: Phi_x [N + 1, N + 1, nx, nx] and Phi_y [N + 1, N + 1, nx, ny]
    """
    import cvxpy as cp

    steps, nx, ny = system.N + 1, system.nx, system.ny
    I_ZA, _, C, identity = _operators(system, delay)
    Phi_x, Phi_y = cp.Variable((steps * nx, steps * nx)), cp.Variable((steps * nx, steps * ny))
    later = np.triu(np.ones((steps, steps)), k=1)  # no response to noise that comes later
    constraints = [Phi_x @ I_ZA - Phi_y @ C == identity,
                   cp.multiply(np.kron(later, np.ones((nx, nx))), Phi_x) == 0,
                   cp.multiply(np.kron(later, np.ones((nx, ny))), Phi_y) == 0]
    cost = sum(cp.sum_squares(Phi_x[:, j * nx:(j + 1) * nx] @ system.E[j]) + cp.sum_squares(Phi_y[:, j * ny:(j + 1) * ny] @ system.F[j])
               for j in range(steps))
    problem = cp.Problem(cp.Minimize(cost), constraints)
    problem.solve(solver=solver)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or Phi_x.value is None or Phi_y.value is None:
        raise TubeError(f"no observer found: {problem.status}")
    return (Phi_x.value.reshape(steps, nx, steps, nx).transpose(0, 2, 1, 3),
            Phi_y.value.reshape(steps, nx, steps, ny).transpose(0, 2, 1, 3))
