"""The closed loop: the tube on the linearised (LTV) system, where it is exact, the task on the nonlinear model, and failures
of the sensor and the robot."""

import numpy as np
import pytest

from vision_sls.control import SLSPolicy, measured_step
from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.evaluation import Disturbance, Evaluator
from vision_sls.experiments import ExperimentConfig
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.interfaces import Plan
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator

ROUNDING = 1e-9


class ClosedLoop:
    """A plan with its feedback, on the robot that it was made for."""

    def __init__(self, name, index):
        self.scenario = scenario = make_scenario(ExperimentConfig(name, index=index))
        self.m = scenario.model
        solver = scenario.make_solver(ExperimentConfig(name, index=index))
        self.solution = solution = solver.solve(scenario.x0, scenario.xG, scenario.obstacles)
        assert solution.converged
        self.response = solver.current_iteration.response
        self.A, self.B, self.C, self.E, self.F = (getattr(solver.current_iteration, f"{name}_list") for name in "ABCEF")
        self.plan = Plan(solution.primal_x, solution.primal_u,
                         *(solution[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy")))
        self.evaluator = Evaluator(self.m, None, scenario.obstacles, scenario.position_dims)

    def run_nonlinear(self, noise, sensor=None):
        """:param noise: per run, w [N + 1, nw] with the one of the initial state first, and v [N, nv]"""
        policy = SLSPolicy(self.plan, self.m.C, len(noise))
        starts = [self.scenario.x0 + self.E[0] @ w[0] for w, _ in noise]
        disturbances = [Disturbance(process=w[1:].T, sensor=v.T) for w, v in noise]
        return self.evaluator.simulate(self.plan.horizon, policy, starts, disturbances, ModelSimulator(self.m),
                                       sensor or ModelSensor(self.m))

    def run_linear(self, noise):
        """With the same controller, on the system that the tube was computed for, in deviations from the plan:
        dx_{t+1} = A_t dx_t + B_t du_t + E_{t+1} w_{t+1}, and y_t = C_{t-1} dx_{t-1} + F_t v_t, or C_0 dx_0 at first.

        :return: how far each run moves towards each constraint, [runs, N, ni], and at the end, [runs, ni_f]
        """
        N, x, u, count = self.plan.horizon, self.plan.nominal_x, self.plan.nominal_u, len(noise)
        w, v = (np.stack(part) for part in zip(*noise, strict=True))
        policy = SLSPolicy(self.plan, self.m.C, count)
        policy.reset(np.arange(count))
        dx, du = np.zeros((count, N + 1, self.m.nx)), np.zeros((count, N, self.m.nu))
        dx[:, 0] = w[:, 0] @ self.E[0].T
        for t in range(N):
            seen = measured_step(t)
            y = self.m.C @ x[:, seen] + dx[:, seen] @ self.C[seen].T + v[:, t] @ self.F[t].T
            du[:, t] = policy.act({"measurement": y}) - u[:, t]
            dx[:, t + 1] = dx[:, t] @ self.A[t].T + du[:, t] @ self.B[t].T + w[:, t + 1] @ self.E[t + 1].T
        return np.concatenate([dx[:, :-1], du], axis=2) @ np.asarray(self.m.G).T, dx[:, -1] @ np.asarray(self.m.Gf).T

    def random_noise(self, count):
        """Of norm 1 at each step."""
        rng, N = np.random.default_rng(0), self.plan.horizon
        return [(unit(rng.normal(size=(N + 1, self.m.nw))), unit(rng.normal(size=(N, self.m.nv)))) for _ in range(count)]

    def worst_noise(self, k, constraint):
        """Of norm 1 at each step: what moves the linear closed loop furthest towards a constraint of step k."""
        Phi, N, nx = self.response, self.plan.horizon, self.m.nx
        gx, gu = (np.asarray(self.m.Gf)[constraint], None) if k == N else np.split(np.asarray(self.m.G)[constraint], [nx])
        w, v = np.zeros((N + 1, self.m.nw)), np.zeros((N + 1, self.m.nv))
        for j in range(k + 1):
            from_w, from_v = gx @ Phi.xx[k, j], gx @ Phi.xy[k, j]
            if k < N:
                from_w, from_v = from_w + gu @ Phi.ux[k, j], from_v + gu @ Phi.uy[k, j]
            w[j], v[j] = unit(from_w @ self.E[j]), unit(from_v @ self.F[j])
        return w, v[:N]


def unit(rows):
    norm = np.linalg.norm(rows, axis=-1, keepdims=True)
    return np.divide(rows, norm, out=np.zeros_like(rows), where=norm > 1e-12)


@pytest.fixture(scope="module", params=[("light-dark", 0), ("parking-lot", 1)], ids=["light-dark", "parking-lot"])
def loop(request):
    return ClosedLoop(*request.param)


def test_no_noise_leaves_the_tube_of_the_linear_system(loop):
    moved, moved_f = loop.run_linear(loop.random_noise(500))
    assert np.max(moved - loop.solution["backoff"]) <= ROUNDING
    assert np.max(moved_f - loop.solution["backoff_f"]) <= ROUNDING


def test_the_worst_noise_reaches_the_edge_of_the_tube_of_the_linear_system(loop):
    """The tube is not larger than needed: for every constraint and step, some noise reaches its edge."""
    N, m, backoff, backoff_f = loop.plan.horizon, loop.m, loop.solution["backoff"], loop.solution["backoff_f"]
    cases = [(k, i) for k in range(N) for i in range(m.ni)] + [(N, i) for i in range(m.ni_f)]
    moved, moved_f = loop.run_linear([loop.worst_noise(k, i) for k, i in cases])
    assert np.max(moved - backoff) <= ROUNDING and np.max(moved_f - backoff_f) <= ROUNDING
    for run, (k, i) in enumerate(cases):
        reached, edge = (moved_f[run, i], backoff_f[i]) if k == N else (moved[run, k, i], backoff[k, i])
        assert reached == pytest.approx(edge, abs=ROUNDING), f"constraint {i} at step {k}"


def test_the_nonlinear_robot_fulfils_the_task_under_noise(loop):
    """Reaches the goal, without collision or violated constraint. The tube does not guarantee it: it is linear."""
    states = loop.run_nonlinear(loop.random_noise(100))
    assert loop.evaluator.metrics(states) == {"success_rate": 1.0, "violation_rate": 0.0}


class LateSensor(ModelSensor):
    """Gives each measurement some steps late, and the first one until then."""

    def __init__(self, model, steps):
        super().__init__(model)
        self.steps, self.made = steps, []

    def measure(self, observations, noise):
        self.made.append(super().measure(observations, noise))
        return self.made[max(len(self.made) - 1 - self.steps, 0)]


def test_the_controller_copes_with_measurements_one_step_late(loop):
    """On top of the delay of one step that it is made for. With two, constraints are violated: nothing tells the
    controller that a measurement is late."""
    noise = loop.random_noise(100)
    rates = [loop.evaluator.metrics(loop.run_nonlinear(noise, LateSensor(loop.m, steps))) for steps in (0, 1, 2)]
    assert rates[0] == rates[1] == {"success_rate": 1.0, "violation_rate": 0.0}
    assert rates[2]["violation_rate"] > 0.5


NO_FEEDBACK = {"nominal_x": np.zeros((2, 6)), "nominal_u": np.zeros((2, 5)), "Phi_xx": np.eye(12),
               "Phi_ux": np.zeros((12, 12)), "Phi_xy": np.zeros((12, 12)), "Phi_uy": np.kron(np.tri(6), -0.1 * np.eye(2))}


class FaultySensor(ModelSensor):
    """Gives something else than the measurement of the second environment at its second call, step 1."""

    def __init__(self, model, fault):
        super().__init__(model)
        self.fault, self.calls = fault, 0

    def measure(self, observations, noise):
        self.calls += 1
        first, second = super().measure(observations, noise)
        return [first, self.fault if self.calls == 2 else second]


@pytest.mark.parametrize("fault, message", [
    (np.array([np.nan, 0.0]), "environment 1 at step 1 is not finite"),
    (np.array([0.0, np.inf]), "environment 1 at step 1 is not finite"),
    (np.zeros(1), "1 values for environment 1 at step 1, expected 2"),
    (np.zeros(3), "3 values for environment 1 at step 1, expected 2"),
    (None, "1 values for environment 1 at step 1, expected 2"),  # a missing frame
], ids=["nan", "inf", "too short", "too long", "missing"])
def test_a_sensor_failure_is_named(fault, message):
    m, plan = LightDark_OF(), Plan(**NO_FEEDBACK)
    still = [Disturbance(np.zeros((2, 5)), np.zeros((2, 5)))] * 2
    with pytest.raises(ValueError, match=message):
        Evaluator(m, None).simulate(5, SLSPolicy(plan, m.C, 2), [np.zeros(2)] * 2, still, ModelSimulator(m),
                                    FaultySensor(m, fault))


def test_components_that_forget_an_environment_are_named():
    """numpy would otherwise repeat the only row for both."""
    m, plan, still = LightDark_OF(), Plan(**NO_FEEDBACK), [Disturbance(np.zeros((2, 5)), np.zeros((2, 5)))] * 2

    class ShortSensor(ModelSensor):
        def measure(self, observations, noise):
            return super().measure(observations, noise)[:1]

    class ShortSimulator(ModelSimulator):
        def step(self, states, inputs, disturbances):
            return super().step(states, inputs, disturbances)[:1]

    for simulator, sensor, message in ((ModelSimulator(m), ShortSensor(m), "1 measurements at step 0, expected 2"),
                                       (ShortSimulator(m), ModelSensor(m), r"states of shape \(1, 2\), expected \(2, 2\)")):
        with pytest.raises(ValueError, match=message):
            Evaluator(m, None).simulate(5, SLSPolicy(plan, m.C, 2), [np.zeros(2)] * 2, still, simulator, sensor)


def test_the_controller_rejects_an_invalid_measurement_without_a_step():
    """Also without the evaluator, such as on a robot: the same step can be tried again."""
    policy, valid = SLSPolicy(Plan(**NO_FEEDBACK), np.eye(2), 1), {"measurement": np.ones((1, 2))}
    expected = SLSPolicy(Plan(**NO_FEEDBACK), np.eye(2), 1).act(valid)
    for wrong in (np.ones((1, 1)), np.ones(2), np.ones((2, 2)), np.array([[np.nan, 1.0]])):
        with pytest.raises(ValueError, match="measurement"):
            policy.act({"measurement": wrong})
    np.testing.assert_array_equal(policy.act(valid), expected)


class DivergingSimulator(ModelSimulator):
    """A robot that starts with x > 1 leaves the finite numbers at its first step."""

    def step(self, states, inputs, disturbances):
        return np.where(states[:, :1] > 1, np.nan, super().step(states, inputs, disturbances))


def test_a_robot_that_diverges_fails_alone():
    m, plan = LightDark_OF(), Plan(**NO_FEEDBACK)
    evaluator, still = Evaluator(m, None), Disturbance(np.zeros((2, 5)), np.zeros((2, 5)))
    good, bad = np.array([0.1, 0.0]), np.array([1.5, 0.0])
    both = evaluator.simulate(5, SLSPolicy(plan, m.C, 2), [bad, good], [still] * 2, DivergingSimulator(m), ModelSensor(m))
    alone = evaluator.simulate(5, SLSPolicy(plan, m.C, 1), [good], [still], DivergingSimulator(m), ModelSensor(m))
    assert np.isnan(both[0, :, 1:]).all()
    np.testing.assert_array_equal(both[1], alone[0])
    assert evaluator.metrics(both) == {"success_rate": 0.5, "violation_rate": 0.5}
