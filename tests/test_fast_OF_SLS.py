"""The fast output-feedback SLS solver on linear systems, against the exact convex solution of the same problem.

The reference, oracles.cvxpy_OF_SLS, solves the output-feedback SLS problem as one convex program with Clarabel.
The fast solver alternates a QP for the plan with Riccati recursions for the tube: on linear systems, it finds the
same plan and tightening when the tightening needs one iteration, and a slightly costlier one when it needs several.
"""

import numpy as np
import pytest
from oracles.cvxpy_OF_SLS import cvxpy_OF_SLS
from scipy.linalg import block_diag
from toy_models.double_integrator_of import DoubleIntegrator_OF
from toy_models.integrator_of import Integrator_OF

from vision_sls.solver.fast_OF_SLS import fast_OF_SLS
from vision_sls.solver.results import Status

MEASURES_STATE_BEFORE = True  # the convention of vision_sls: the measurement at time k sees the state at k - 1


def integrator(E, F, x=(50, -50), u=(30, -30), x_f=(50, -50)):
    m = Integrator_OF()
    m.E, m.F = E * np.eye(m.nx), F * np.eye(m.ny)
    m.replace_constraints(*x, *u, *x_f)
    return m


def double_integrator(E, F):
    m = DoubleIntegrator_OF()
    m.E, m.F = E * np.eye(m.nx), F * np.eye(m.ny)
    m.replace_constraints(50, -50, 40, -40, 30, -30, 50, -50, 40, -40)
    return m


def solvers(m, N):
    Q, R = np.eye(m.nx), np.eye(m.nu)
    return (fast_OF_SLS(N, Q, R, m, Q, verbose=False), cvxpy_OF_SLS(N, Q, R, m, Q, MEASURES_STATE_BEFORE))


# model, horizon, start, how many QPs the fast solver solves: 2 when the first tightening is the final one, and then
# its result is the exact one
CASES = {
    "unconstrained": (lambda: integrator(1e-4, 1, (1000, -1000), (300, -300), (500, -500)), 3, (0., 0.), 2),
    "integrator, active constraints": (lambda: integrator(1, 1), 10, (-12.5, -45.833333333333336), 2),
    "double integrator, active constraints": (lambda: double_integrator(1, 1), 5, (-37.5, -25., -10., -20.), 2),
    "integrator, small noise, several iterations": (lambda: integrator(0.01, 0.01, (5, 0), (3, -3), (5, -5)), 10,
                                                    (0.25, 0.25), 4),
}


@pytest.fixture(scope="module", params=list(CASES), ids=list(CASES))
def case(request):
    make, N, x0, iterations = CASES[request.param]
    m = make()
    fast, exact = solvers(m, N)
    x0 = np.array(x0)
    return m, N, fast, fast.solve(x0), exact.solve(x0), iterations


def test_fast_solver_converges_with_the_expected_iterations(case):
    _, _, _, sol, _, iterations = case
    assert sol["status"] is Status.CONVERGED
    assert sol["iterations"] + 1 == iterations


def test_solution_has_the_dimensions_of_the_problem(case):
    m, N, _, sol, _, _ = case
    assert sol["primal_x"].shape == (m.nx, N + 1) and sol["primal_u"].shape == (m.nu, N)
    assert sol["dual_mu"].shape == (m.ni, N) and sol["dual_mu_f"].shape == (1, m.ni_f)
    assert sol["backoff"].shape == (N, m.ni) and sol["backoff_f"].shape == (m.ni_f,)
    Phi = sol["response"].matrices()
    assert Phi["Phi_xx_mat"].shape == (m.nx * (N + 1), m.nx * (N + 1))
    assert Phi["Phi_ux_mat"].shape == (m.nu * (N + 1), m.nx * (N + 1))
    assert Phi["Phi_xy_mat"].shape == (m.nx * (N + 1), m.ny * (N + 1))
    assert Phi["Phi_uy_mat"].shape == (m.nu * (N + 1), m.ny * (N + 1))


def system_level_residuals(m, N, solver, Phi):
    """The four affine constraints of output-feedback SLS; all are zero for a feasible response."""
    eye, shift = np.eye(m.nx * (N + 1)), np.kron(np.eye(N + 1, k=-1), np.eye(m.nx))
    ZA = shift @ block_diag(*solver.A_list, np.zeros((m.nx, m.nx)))
    ZB = shift @ block_diag(*solver.B_list, np.zeros((m.nx, m.nu)))
    ZC = shift @ block_diag(*solver.C_list, np.zeros((m.ny, m.nx)))  # the measurement sees the state before
    xx, ux, xy, uy = (Phi[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy"))
    return {"state, process": (eye - ZA) @ xx - ZB @ ux - eye, "state, sensor": (eye - ZA) @ xy - ZB @ uy,
            "observer, state": xx @ (eye - ZA) - xy @ ZC - eye, "observer, input": ux @ (eye - ZA) - uy @ ZC}


def test_responses_satisfy_the_system_level_constraints(case):
    m, N, fast, sol, exact, _ = case
    for name, residual in system_level_residuals(m, N, fast, sol["response"].matrices()).items():
        np.testing.assert_allclose(residual, 0, atol=1e-8, err_msg=f"fast solver: {name}")
    for name, residual in system_level_residuals(m, N, fast, exact).items():
        np.testing.assert_allclose(residual, 0, atol=1e-5, err_msg=f"reference: {name}")


def test_tightened_constraints_hold(case):
    m, _, _, sol, _, _ = case
    assert np.all(sol["backoff"] >= 0) and np.all(sol["backoff_f"] >= 0)
    z = np.vstack([sol["primal_x"][:, :-1], sol["primal_u"]])
    assert np.all((m.G @ z).T + sol["backoff"] <= np.ravel(m.g) + 1e-6)
    assert np.all(m.Gf @ sol["primal_x"][:, -1] + sol["backoff_f"] <= np.ravel(m.gf) + 1e-6)


def test_tightening_comes_from_the_active_constraints(case):
    m, _, _, sol, _, _ = case
    eta = np.nan_to_num(sol["eta"])
    assert np.all(eta >= 0)
    if np.any(sol["dual_mu"] > 1e-6):
        assert np.any(eta > 0)


def test_fast_solver_matches_the_exact_solution(case):
    _, _, _, sol, exact, iterations = case
    assert exact["success"]
    if iterations > 2:
        pytest.skip("several iterations: compared by test_exact_solution_is_a_close_lower_bound")
    np.testing.assert_allclose(sol["cost"], exact["cost"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sol["primal_x"], exact["primal_x"], atol=1e-4)
    np.testing.assert_allclose(sol["primal_u"], exact["primal_u"], atol=1e-4)
    np.testing.assert_allclose(sol["backoff"], exact["backoff"], atol=1e-4)
    np.testing.assert_allclose(sol["backoff_f"], exact["backoff_f"], atol=1e-4)


def test_exact_solution_is_a_close_lower_bound(case):
    """The fast solver is a heuristic: never cheaper than the optimum, and at most 10% costlier here."""
    _, _, _, sol, exact, _ = case
    assert exact["cost"] <= sol["cost"] + 1e-6
    assert sol["cost"] <= 1.1 * exact["cost"] + 1e-6


@pytest.mark.parametrize("x0", [(15., 100.), (0.33, 0.), (2., 0.)])
def test_both_solvers_find_the_same_starts_infeasible(x0):
    m = integrator(0.1, 0.1, (10, 0) if x0[0] < 15 else (5, -5), (3, -3), (5, -5) if x0[0] < 15 else (10, -10))
    fast, exact = solvers(m, 10)
    assert fast.solve(np.array(x0))["status"] is Status.INFEASIBLE
    assert not exact.solve(np.array(x0))["success"]


def test_solver_can_solve_again_after_a_failure():
    m = integrator(1, 1)
    fast, _ = solvers(m, 10)
    first = fast.solve(np.array([-12.5, -45.833333333333336]))
    assert fast.solve(np.array([500., 500.]))["status"] is Status.INFEASIBLE
    again = fast.solve(np.array([-12.5, -45.833333333333336]))
    np.testing.assert_allclose(again["primal_x"], first["primal_x"], atol=1e-8)
    np.testing.assert_allclose(again["backoff"], first["backoff"], atol=1e-8)
