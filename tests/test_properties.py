"""What must hold for every linear system and every measurement, on examples that Hypothesis draws and simplifies."""

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy.linalg import block_diag

from vision_sls.control import SLSPolicy, measured_step
from vision_sls.control.sls import feedback_gain
from vision_sls.interfaces import Plan
from vision_sls.solver.tube import LinearSystem, RiccatiTube, TubeWeights, tube_cost


def matrices(*shape, bound=1.0):
    return arrays(float, shape, elements=st.floats(-bound, bound, allow_subnormal=False))


@st.composite
def systems(draw):
    """A time-varying system of any size, with some noise on every state and measurement."""
    N, nx, nu, ny = (draw(st.integers(1, high)) for high in (6, 4, 3, 3))
    noise = [np.eye(n) * draw(st.floats(0.1, 1.0)) for n in (nx, ny)]
    E, F = (np.repeat(matrix[None], N + 1, axis=0) for matrix in noise)
    G, Gf = np.vstack([np.eye(nx + nu), -np.eye(nx + nu)]), np.vstack([np.eye(nx), -np.eye(nx)])
    A, B, C = draw(matrices(N, nx, nx, bound=1.5)), draw(matrices(N, nx, nu)), draw(matrices(N, ny, nx))
    return LinearSystem.stack(A, B, C, E, F, G, Gf)


def synthesize(system, parallel=True, eta=0.0):
    weights = TubeWeights(np.eye(system.nx), np.eye(system.nu), np.eye(system.nx))
    N, ni, ni_f = system.N, len(system.G), len(system.Gf)
    duals = np.full((N, N, ni), eta), np.full((N + 1, ni_f), eta)
    return weights, RiccatiTube(parallel=parallel).solve(system, weights, *duals)


@st.composite
def policies(draw):
    """The feedback of a system around some plan, a batch of environments and their measurements [num_envs, N, ny]."""
    system, count = draw(systems()), draw(st.integers(1, 3))
    _, response = synthesize(system)
    x, u = draw(matrices(system.nx, system.N + 1)), draw(matrices(system.nu, system.N))
    plan = Plan(x, u, *(response.matrices()[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy")))
    return SLSPolicy(plan, system.C[0], count), draw(matrices(count, system.N, system.ny, bound=10.0))


def play(policy, measurements):
    """Inputs [num_envs, N, nu] of a new run."""
    policy.reset(np.arange(len(measurements)))
    return np.stack([policy.act({"measurement": measurements[:, t]}) for t in range(measurements.shape[1])], axis=1)


@given(systems(), st.sampled_from([0.0, 1.0]))
def test_tube_is_causal_and_a_response_of_the_system(system, eta):
    """Noise acts on no earlier step, and the four affine constraints of output-feedback SLS hold."""
    N, nx, nu, ny = system.N, system.nx, system.nu, system.ny
    _, response = synthesize(system, eta=eta)
    for tensor in response.tensors().values():
        assert not np.any(tensor[np.triu_indices(N + 1, k=1)])

    eye, shift = np.eye(nx * (N + 1)), np.kron(np.eye(N + 1, k=-1), np.eye(nx))
    ZA, ZB = shift @ block_diag(*system.A, np.zeros((nx, nx))), shift @ block_diag(*system.B, np.zeros((nx, nu)))
    ZC = np.kron(np.eye(N + 1, k=-1), np.eye(ny)) @ block_diag(*system.C, np.zeros((ny, nx)))
    xx, ux, xy, uy = response.matrices().values()
    for residual in ((eye - ZA) @ xx - ZB @ ux - eye, (eye - ZA) @ xy - ZB @ uy,
                     xx @ (eye - ZA) - xy @ ZC - eye, ux @ (eye - ZA) - uy @ ZC):
        np.testing.assert_allclose(residual, 0, atol=1e-8 * (1 + np.abs(xx).max()))


@given(systems())
def test_parallel_and_sequential_tubes_agree(system):
    (_, parallel), (_, sequential) = synthesize(system), synthesize(system, parallel=False)
    for one, other in zip(parallel.tensors().values(), sequential.tensors().values(), strict=True):
        np.testing.assert_allclose(one, other, atol=1e-9 * (1 + np.abs(other).max()))


@given(systems(), st.floats(1.1, 3.0))
def test_more_noise_never_makes_the_tube_cheaper(system, factor):
    weights, response = synthesize(system)
    noisier = LinearSystem.stack(system.A, system.B, system.C, factor * system.E, system.F, system.G, system.Gf)
    _, adapted = synthesize(noisier)
    assert tube_cost(noisier, weights, adapted) >= tube_cost(system, weights, response) * (1 - 1e-9)
    assert tube_cost(noisier, weights, adapted) <= tube_cost(noisier, weights, response) * (1 + 1e-9)  # it is optimal


@given(systems())
def test_the_gain_gives_the_responses_of_the_inputs(system):
    """u = K y, with y the measurements of the closed loop, for each noise. Also if the plan is only accurate to 1e-12,
    as from another solver, and so not exactly triangular."""
    _, response = synthesize(system)
    xx, ux, xy, uy = response.matrices().values()
    ZC = np.kron(np.eye(system.N + 1, k=-1), np.eye(system.ny)) @ block_diag(*system.C, np.zeros((system.ny, system.nx)))
    for error in (0.0, 1e-12):
        K = feedback_gain(xx + error, ux, xy, uy)
        size = 1 + np.abs(K).max() * (1 + max(np.abs(xx).max(), np.abs(xy).max()))
        np.testing.assert_allclose(K @ ZC @ xx, ux, atol=1e-8 * size)
        np.testing.assert_allclose(K @ (np.eye(len(ZC)) + ZC @ xy), uy, atol=1e-8 * size)


@given(policies(), st.data())
def test_a_measurement_changes_no_earlier_input(case, data):
    policy, measurements = case
    t = data.draw(st.integers(0, measurements.shape[1] - 1))
    changed = measurements.copy()
    changed[:, t] += 1.0
    np.testing.assert_array_equal(play(policy, changed)[:, :t], play(policy, measurements)[:, :t])


@given(policies())
def test_expected_measurements_need_no_correction(case):
    policy, measurements = case
    x, N = policy.plan.nominal_x, policy.plan.horizon
    expected = np.stack([policy.C @ x[:, measured_step(t)] for t in range(N)])
    inputs = play(policy, np.broadcast_to(expected, measurements.shape))
    rounding = 1e-12 * (1 + np.abs(policy.gain).max())  # C x is not computed in the same way here and in the policy
    np.testing.assert_allclose(inputs, np.broadcast_to(policy.plan.nominal_u.T, inputs.shape), rtol=0, atol=rounding)


@given(policies(), st.data())
def test_environments_do_not_influence_each_other(case, data):
    policy, measurements = case
    env = data.draw(st.integers(0, len(measurements) - 1))
    changed = measurements + 1.0
    changed[env] = measurements[env]
    np.testing.assert_array_equal(play(policy, changed)[env], play(policy, measurements)[env])


@given(policies())
def test_a_reset_forgets_the_run_before(case):
    policy, measurements = case
    fresh = play(SLSPolicy(policy.plan, policy.C, len(measurements)), measurements)
    play(policy, measurements - 5.0)
    np.testing.assert_array_equal(play(policy, measurements), fresh)
