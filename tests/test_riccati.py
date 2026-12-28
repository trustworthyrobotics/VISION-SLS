"""Check the Riccati recursions against their defining equations and an independent solver."""

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from vision_sls.solver.parallel_riccati import generate_observer_Phi, generate_state_Phi, solve_positive_definite

N, NX, NU, NY = 80, 3, 2, 2


@pytest.fixture
def system():
    rng = np.random.default_rng(0)
    A = np.eye(NX) + 0.1 * rng.standard_normal((NX, NX))
    return A, rng.standard_normal((NX, NU)), rng.standard_normal((NY, NX))


def repeat(matrix, n):
    return np.ascontiguousarray(np.broadcast_to(matrix, (n, *matrix.shape)))


def state_response(A, B, eta_scale=0.0):
    ni, ni_f = 2 * (NX + NU), 2 * NX
    G, Gf = np.vstack([np.eye(NX + NU), -np.eye(NX + NU)]), np.vstack([np.eye(NX), -np.eye(NX)])
    rng = np.random.default_rng(1)
    eta, eta_f = eta_scale * rng.random((N, N, ni)), eta_scale * rng.random((N + 1, ni_f))
    return generate_state_Phi(
        N, NX, NU, repeat(A, N), repeat(B, N), np.eye(NX), np.eye(NU), np.eye(NX), eta, eta_f, G, Gf
    )


def test_state_response_satisfies_dynamics(system):
    A, B, _ = system
    Phi_x, Phi_u, _, _ = state_response(A, B, eta_scale=10.0)
    for j in range(N):
        np.testing.assert_array_equal(Phi_x[j, j], np.eye(NX))
        for k in range(j, N):
            np.testing.assert_allclose(Phi_x[k + 1, j], A @ Phi_x[k, j] + B @ Phi_u[k, j], atol=1e-10)


def test_state_feedback_converges_to_lqr(system):
    A, B, _ = system
    _, _, K, S = state_response(A, B)
    P = solve_discrete_are(A, B, np.eye(NX), np.eye(NU))
    np.testing.assert_allclose(S[0, 0], P, rtol=1e-8)
    np.testing.assert_allclose(K[0, 0], -np.linalg.solve(np.eye(NU) + B.T @ P @ B, B.T @ P @ A), rtol=1e-8)


def test_observer_converges_to_kalman_filter(system):
    A, _, C = system
    E, F = 0.3 * np.eye(NX), 0.2 * np.eye(NY)
    *_, S = generate_observer_Phi(N, NX, NY, repeat(A, N), repeat(C, N), repeat(E, N + 1), repeat(F, N + 1))
    np.testing.assert_allclose(S[N, N], solve_discrete_are(A.T, C.T, E @ E.T, F @ F.T), rtol=1e-6)


@pytest.mark.parametrize("n", [1, 2, 4, 6])
def test_solve_positive_definite(n):
    rng = np.random.default_rng(n)
    root, rhs = rng.standard_normal((n, n)), rng.standard_normal((n, 3))
    M = root @ root.T + 0.1 * np.eye(n)
    solved, x = solve_positive_definite(M, rhs)
    assert solved
    np.testing.assert_allclose(x, np.linalg.solve(M, rhs), rtol=1e-10)

    root[-1] = root[0]  # of rank n - 1, and nothing at all for n = 1
    singular = root @ root.T if n > 1 else np.zeros((1, 1))
    assert not solve_positive_definite(singular, rhs)[0]
    assert not solve_positive_definite(-M, rhs)[0]
