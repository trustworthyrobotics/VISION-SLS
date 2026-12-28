"""The matrices over a horizon, and the checks of the system responses that use them."""

from dataclasses import replace

import numpy as np
import pytest

from vision_sls.solver.blocks import (
    block_diagonal,
    downshift,
    horizon_matrix,
    join_states_inputs,
    matrix_to_tensor,
    split_states_inputs,
    tensor_to_matrix,
    vectors_to_matrix,
)
from vision_sls.solver.checks import feedback_error, observer_error, optimal_observer, response_errors
from vision_sls.solver.parallel_riccati import generate_observer_Phi, generate_state_Phi
from vision_sls.solver.tube import LinearSystem, RiccatiTube, TubeWeights

RNG = np.random.default_rng(0)


def test_blocks_of_a_matrix():
    tensor = RNG.random((4, 4, 3, 2))
    matrix = tensor_to_matrix(tensor)
    np.testing.assert_array_equal(matrix[2 * 3:3 * 3, 1 * 2:2 * 2], tensor[2, 1])
    np.testing.assert_array_equal(matrix_to_tensor(matrix, 4, 3, 2), tensor)


def test_columns_of_a_matrix():
    tensor = RNG.random((4, 5, 3))
    matrix = vectors_to_matrix(tensor)
    np.testing.assert_array_equal(matrix[2 * 3:3 * 3, 1], tensor[2, 1])


def test_states_and_inputs_as_one_vector():
    N, nx, nu = 3, 5, 2
    states, inputs = RNG.random((nx, N + 1)), RNG.random((nu, N))
    x, u = split_states_inputs(join_states_inputs(states, inputs), N, nx, nu)
    np.testing.assert_array_equal(x, states)
    np.testing.assert_array_equal(u, inputs)
    with pytest.raises(ValueError, match="N \\+ 1"):
        join_states_inputs(states, RNG.random((nu, N + 1)))


def test_matrices_over_a_horizon():
    N, n, m = 3, 2, 4
    blocks = [RNG.random((n, m)) for _ in range(N)]
    diagonal = block_diagonal(blocks)
    assert diagonal.shape == (N * n, N * m) and np.count_nonzero(diagonal) == N * n * m
    for k, block in enumerate(blocks):
        np.testing.assert_array_equal(diagonal[k * n:(k + 1) * n, k * m:(k + 1) * m], block)
    padded = horizon_matrix(blocks)
    np.testing.assert_array_equal(padded[:N * n, :N * m], diagonal)
    assert padded.shape == ((N + 1) * n, (N + 1) * m) and not padded[N * n:].any() and not padded[:, N * m:].any()
    np.testing.assert_array_equal(downshift(N + 1, n), np.kron(np.eye(N + 1, k=-1), np.eye(n)))


@pytest.fixture(scope="module")
def tube():
    """A random system that changes over time, its duals, and its responses."""
    N, nx, nu, ny = 5, 3, 2, 2
    rng = np.random.default_rng(1)
    limits = [np.vstack([np.eye(n), -np.eye(n)]) for n in (nx + nu, nx)]
    system = LinearSystem.stack(np.eye(nx) + 0.1 * rng.normal(size=(N, nx, nx)), rng.normal(size=(N, nx, nu)),
                                rng.normal(size=(N, ny, nx)), 0.3 * np.eye(nx) + 0.05 * rng.normal(size=(N + 1, nx, nx)),
                                0.2 * np.eye(ny) + 0.05 * rng.normal(size=(N + 1, ny, ny)), *limits)
    weights = TubeWeights(np.eye(nx), np.eye(nu), np.eye(nx))
    eta, eta_f = rng.random((N, N, len(limits[0]))), rng.random((N + 1, len(limits[1])))
    return system, weights, eta, eta_f


def test_responses_satisfy_their_equations(tube):
    system, *_ = tube
    response = RiccatiTube().solve(*tube)
    assert max(response_errors(system, response).values()) < 1e-10
    wrong = replace(response, ux=response.ux + 0.1)
    errors = response_errors(system, wrong)
    assert errors["dynamics, process noise"] > 0.01 and errors["dynamics, sensor noise"] < 1e-10
    assert response_errors(system, response, delay=False)["states from measurements"] > 0.01, "the planner has a delay"


def test_state_feedback_and_observer_satisfy_their_equations(tube):
    s, w, eta, eta_f = tube
    Phi_x, Phi_u, *_ = generate_state_Phi(s.N, s.nx, s.nu, s.A, s.B, w.Q, w.R, w.Q_f, eta, eta_f, s.G, s.Gf)
    assert feedback_error(s, Phi_x, Phi_u) < 1e-10 < 0.01 < feedback_error(s, Phi_x, Phi_u + 0.1)
    Phi_xo, Phi_yo, *_ = generate_observer_Phi(s.N, s.nx, s.ny, s.A, s.C, s.E, s.F)
    assert observer_error(s, Phi_xo, Phi_yo) < 1e-10 < 0.01 < observer_error(s, Phi_xo, Phi_yo + 0.1)


def test_riccati_observer_is_the_optimal_one(tube):
    system, *_ = tube
    noisier = replace(system, F=3 * system.F)
    found = {}
    for name, s in (("system", system), ("noisier", noisier)):
        Phi_x, Phi_y = optimal_observer(s)
        expected_x, expected_y, *_ = generate_observer_Phi(s.N, s.nx, s.ny, s.A, s.C, s.E, s.F)
        np.testing.assert_allclose(Phi_x, expected_x, atol=1e-5)
        np.testing.assert_allclose(Phi_y, expected_y, atol=1e-5)
        found[name] = Phi_y
    assert np.abs(found["noisier"]).sum() < 0.9 * np.abs(found["system"]).sum(), "it trusts a noisier sensor less"
