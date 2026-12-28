"""The QP of the plan, alone: against the finite-horizon LQR, and against the same problem in cvxpy."""

import cvxpy as cp
import numpy as np
import pytest
from toy_models.integrator import Integrator

from vision_sls.dyn.LTV import LTV
from vision_sls.solver.qp import QP
from vision_sls.solver.results import Status

N = 25


def integrator(x=(5, -5), u=(3, -3), x_f=(5, -5)):
    m = Integrator()
    m.replace_constraints(*x, *u, *x_f)
    return m


def solve(m, x0, N=N, offset=None):
    qp = QP(N, 10 * np.eye(m.nx), np.eye(m.nu), m, np.eye(m.nx))
    if offset is not None:
        qp.offset_constraints(np.tile(offset, (1, N)), ())
    return qp.solve(np.asarray(x0, float))


def test_plan_starts_at_x0_and_follows_the_dynamics():
    m, x0 = integrator(), np.array([3., 0.])
    sol = solve(m, x0)
    assert sol["success"]
    x, u = sol["primal_x"], sol["primal_u"]
    assert x.shape == (m.nx, N + 1) and u.shape == (m.nu, N)
    np.testing.assert_allclose(x[:, 0], x0, atol=1e-8)
    np.testing.assert_allclose(x[:, 1:], m.A @ x[:, :-1] + m.B @ u, atol=1e-8)


def test_without_active_constraints_the_plan_is_the_lqr():
    m, x0 = integrator((100, -100), (100, -100), (100, -100)), np.array([3., 0.])
    Q, R, Qf = 10 * np.eye(m.nx), np.eye(m.nu), np.eye(m.nx)
    P, gains = Qf, []
    for _ in range(N):  # backward Riccati recursion
        K = -np.linalg.solve(R + m.B.T @ P @ m.B, m.B.T @ P @ m.A)
        P = Q + m.A.T @ P @ (m.A + m.B @ K)
        gains.insert(0, K)
    x, u = [x0], []
    for K in gains:
        u.append(K @ x[-1])
        x.append(m.A @ x[-1] + m.B @ u[-1])
    sol = solve(m, x0)
    np.testing.assert_allclose(sol["primal_u"], np.array(u).T, atol=1e-6)
    np.testing.assert_allclose(sol["primal_x"], np.array(x).T, atol=1e-6)


def test_with_active_constraints_the_plan_is_the_optimum():
    m, x0 = integrator(), np.array([4.5, 2.])
    Q, R, Qf = 10 * np.eye(m.nx), np.eye(m.nu), np.eye(m.nx)
    x, u = cp.Variable((m.nx, N + 1)), cp.Variable((m.nu, N))
    cost = sum(cp.quad_form(x[:, k], Q) + cp.quad_form(u[:, k], R) for k in range(N)) + cp.quad_form(x[:, N], Qf)
    constraints = [x[:, 0] == x0, x[:, 1:] == m.A @ x[:, :-1] + m.B @ u]
    constraints += [m.G @ cp.vstack([x[:, :-1], u]) <= np.reshape(m.g, (-1, 1)), m.Gf @ x[:, N] <= np.ravel(m.gf)]
    cp.Problem(cp.Minimize(cost), constraints).solve(solver=cp.CLARABEL)

    sol = solve(m, x0)
    assert np.max(sol["dual_mu"]) > 1e-3, "no constraint is active: the test checks nothing more than the LQR one"
    np.testing.assert_allclose(sol["primal_x"], x.value, atol=1e-5)
    np.testing.assert_allclose(sol["primal_u"], u.value, atol=1e-5)


def test_infeasible_start_is_reported():
    sol = solve(integrator(), np.array([20., 0.]))
    assert not sol["success"] and sol["status"] is Status.INFEASIBLE


@pytest.mark.parametrize("offset", [np.array([[0.], [0.1]]), np.array([[-0.2], [0.05]])])
def test_offset_is_added_to_the_dynamics(offset):
    m = integrator()
    sol = solve(m, np.array([1., 0.]), N=3, offset=offset)
    assert sol["success"]
    x, u = sol["primal_x"], sol["primal_u"]
    np.testing.assert_allclose(x[:, 1:] - m.A @ x[:, :-1] - m.B @ u, np.tile(offset, (1, 3)), atol=1e-8)


def test_bounds_follow_the_trajectory():
    """update_dynamics takes new bounds for each step, and measures the distance to the obstacles at the new positions."""
    m, rng, steps = integrator(), np.random.default_rng(0), 4
    qp = QP(steps, np.eye(m.nx), np.eye(m.nu), LTV(m, steps), np.eye(m.nx), [(np.zeros(2), 0.5)])
    center, radius, positions = np.array([1.0, 2.0]), 0.5, rng.uniform(-3, 0, (2, steps + 1))
    bounds = [rng.uniform(1, 2, m.ni) for _ in range(steps)] + [rng.uniform(1, 2, m.ni_f)]
    qp.update_dynamics([m.A] * steps, [m.B] * steps, [m.E] * (steps + 1), bounds, [(center, radius)], positions)
    upper = np.ravel(np.array(qp.ubg))
    stages, rest = upper[:steps * (m.nx + m.ni)].reshape(steps, -1), upper[steps * (m.nx + m.ni):]
    np.testing.assert_allclose(stages[:, m.nx:], bounds[:-1], atol=1e-6)
    np.testing.assert_allclose(rest[:m.ni_f], bounds[-1], atol=1e-6)
    np.testing.assert_allclose(rest[m.ni_f:], np.linalg.norm(positions[:, 1:].T - center, axis=1) - radius)
    # the matrix has the gradient of radius - distance, so that a step towards the obstacle uses this distance up
    rows = np.array(qp.A_mat)[-steps:]
    for t, row in enumerate(rows, start=1):
        start = t * (m.nx + m.nu)
        away = positions[:, t] - center
        np.testing.assert_allclose(row[start:start + 2], -away / np.linalg.norm(away), atol=1e-4)  # it divides by the distance + 1e-5
