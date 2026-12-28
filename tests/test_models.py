import casadi as ca
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from vision_sls.dyn.f1tenth_of import F1Tenth_OF
from vision_sls.dyn.G1.G1 import G1
from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.dyn.quad_10d import Quad10d
from vision_sls.dyn.quad_10d_of_perception import Quad10d_OF
from vision_sls.dyn.turtlebot_of import Turtlebot_OF
from vision_sls.dyn.unicycle import Unicycle
from vision_sls.dyn.unicycle_of_perception import Unicycle_OF

OUTPUT_FEEDBACK = [LightDark_OF(), Turtlebot_OF(), Unicycle_OF(), Quad10d_OF(), F1Tenth_OF()]


@pytest.mark.parametrize("model", [Unicycle(), Quad10d()], ids=lambda m: type(m).__name__)
def test_discretisation_matches_accurate_integration(model):
    rng = np.random.default_rng(0)
    x, u, w, h = 0.2 * rng.standard_normal(model.nx), 0.2 * rng.standard_normal(model.nu), np.zeros(model.nw), 0.01

    def rhs(_, state):
        return np.asarray(model.ode(state, u, w)).ravel()

    exact = solve_ivp(rhs, (0, h), x, rtol=1e-12, atol=1e-12).y[:, -1]
    np.testing.assert_allclose(np.asarray(model.ddyn(x, u, w, h)).ravel(), exact, atol=1e-6)


@pytest.mark.parametrize("model", [LightDark_OF(), Unicycle(), Quad10d(), F1Tenth_OF()], ids=lambda m: type(m).__name__)
def test_constraint_dimensions(model):
    assert np.asarray(model.G).shape == (model.ni, model.nx + model.nu)
    assert np.asarray(model.Gf).shape == (model.ni_f, model.nx)
    assert np.asarray(model.g).size == model.ni
    assert np.asarray(model.gf).size == model.ni_f


@pytest.mark.parametrize("model", OUTPUT_FEEDBACK, ids=lambda m: type(m).__name__)
def test_noise_free_measurement_is_linear(model):
    """The planner uses C as the measurement matrix: without noise, the measurement equation must agree with it."""
    assert np.shape(model.C) == (model.ny, model.nx)
    x = np.random.default_rng(0).uniform(-1, 1, model.nx)
    y = np.ravel(np.asarray(ca.DM(model.measurement(x, np.zeros(model.nv)))))
    assert y.shape == (model.ny,)
    np.testing.assert_allclose(y, np.asarray(model.C) @ x, atol=1e-12)


@pytest.mark.parametrize("model", OUTPUT_FEEDBACK, ids=lambda m: type(m).__name__)
@pytest.mark.parametrize("count", [1, 7])
def test_a_batch_of_robots_moves_and_measures_as_each_alone(model, count):
    rng = np.random.default_rng(0)
    x, u, w, v = (rng.uniform(-1, 1, (count, n)) for n in (model.nx, model.nu, model.nw, model.nv))
    steps, measurements = model.batched_step()(x, u, w), model.batched_measurement()(x, v)
    assert steps.shape == (count, model.nx) and measurements.shape == (count, model.ny)
    for i in range(count):
        np.testing.assert_allclose(steps[i], np.ravel(model.ddyn(x[i], u[i], w[i])), rtol=0, atol=1e-14)
        np.testing.assert_allclose(measurements[i], np.ravel(ca.DM(model.measurement(x[i], v[i]))), rtol=0, atol=1e-14)


def test_a_robot_that_diverges_does_not_change_the_others():
    model = Quad10d_OF()
    x, u, w = np.full((3, model.nx), 0.1), np.zeros((3, model.nu)), np.zeros((3, model.nw))
    expected = model.batched_step()(x, u, w)
    x[1] = np.nan
    found = model.batched_step()(x, u, w)
    np.testing.assert_array_equal(found[[0, 2]], expected[[0, 2]])
    assert np.isnan(found[1]).any()


def test_car_in_a_straight_line():
    """Constant acceleration along the heading: the integrator is exact."""
    model, dt, heading, speed, acceleration = Unicycle(), 0.15, 0.3, 1.0, 0.8
    x = np.ravel(model.ddyn(np.array([1.0, 2.0, heading, speed]), np.array([0.0, acceleration]), h=dt))
    distance = speed * dt + acceleration * dt**2 / 2
    expected = [1 + distance * np.cos(heading), 2 + distance * np.sin(heading), heading, speed + acceleration * dt]
    np.testing.assert_allclose(x, expected, atol=1e-14)


def test_car_in_a_circle():
    model, dt, speed, rate = Unicycle(), 0.15, 1.0, np.pi / 4
    x = np.ravel(model.ddyn(np.array([0.0, 0.0, 0.0, speed]), np.array([rate, 0.0]), h=dt))
    radius, angle = speed / rate, rate * dt
    np.testing.assert_allclose(x, [radius * np.sin(angle), radius * (1 - np.cos(angle)), angle, speed], atol=1e-7)


def test_turtlebot_makes_euler_steps():
    """With the speed at the start of the step, as when the plan of the hardware runs was made."""
    model, dt = Turtlebot_OF(), 0.2
    x = np.ravel(model.ddyn(np.array([1.0, 2.0, 0.3, 0.4, 0.5]), np.array([0.1, 0.2]), h=dt))
    expected = [1 + dt * 0.4 * np.cos(0.3), 2 + dt * 0.4 * np.sin(0.3), 0.3 + dt * 0.5, 0.4 + dt * 0.1, 0.5 + dt * 0.2]
    np.testing.assert_allclose(x, expected, atol=1e-14)


def test_a_step_does_not_change_the_model():
    model = Unicycle()
    x, u, w, dt = np.array([0.0, 0.0, 0.3, 1.0]), np.zeros(model.nu), np.zeros(model.nw), model.dt
    short = np.ravel(model.ddyn(x, u, w, dt / 4))
    assert model.dt == dt
    np.testing.assert_array_equal(np.ravel(model.ddyn(x, u)), np.ravel(model.ddyn(x, u, w, dt)))  # dt by default
    assert short[0] < np.ravel(model.ddyn(x, u))[0]


def test_g1_rejects_a_step_it_is_not_compiled_for():
    model = object.__new__(G1)  # without its compiled library
    model.dt = G1.COMPILED_DT
    with pytest.raises(ValueError, match="compiled for steps"):
        model.ddyn(np.zeros(59), np.zeros(23), np.zeros(59), h=0.05)


@pytest.mark.parametrize("state, moves, stays", [(6, 3, 4), (7, 4, 3), (8, 6, 7), (9, 7, 6)])
def test_quadrotor_state_order(state, moves, stays):
    """theta_x and theta_y accelerate it along x and y; omega_x and omega_y turn theta_x and theta_y."""
    x = np.zeros(10)
    x[state] = 0.1
    rate = np.ravel(ca.DM(Quad10d().ode(x, np.zeros(3), np.zeros(10))))
    assert rate[moves] > 0 and rate[stays] == 0
