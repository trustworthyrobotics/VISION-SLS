"""The controller of a batch, on the CPU and on a GPU, against its formula for one environment at a time."""

import csv
import runpy
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_properties import policies

from vision_sls.control import SLSPolicy, measured_step
from vision_sls.evaluation import Evaluator
from vision_sls.experiments import ExperimentConfig
from vision_sls.experiments.components import CONTROLLERS
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.interfaces import Plan, Policy
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator

torch = pytest.importorskip("torch")
from vision_sls.control.torch_sls import TorchSLSPolicy  # noqa: E402  # needs torch

GPU = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None


def one_by_one(policy, measurements, restart):
    """u_t = nominal u_t + sum over s <= t of K_ts (y_s - C x_s), for each environment by itself.

    :param restart: time at which each environment starts again, 0 for never
    """
    plan, (count, N, ny) = policy.plan, measurements.shape
    nu, gain = len(plan.nominal_u), np.asarray(policy.gain)
    inputs = np.zeros((count, N, nu))
    for env in range(count):
        for now in range(N):
            first = restart[env] if now >= restart[env] else 0
            t = now - first
            inputs[env, now] = plan.nominal_u[:, t]
            for s in range(t + 1):
                expected = policy.C @ plan.nominal_x[:, measured_step(s)]
                inputs[env, now] += gain[t * nu:(t + 1) * nu, s * ny:(s + 1) * ny] @ (measurements[env, first + s] - expected)
    return inputs


def play(policy, measurements, restart, wrap=np.asarray):
    count, N, _ = measurements.shape
    policy.reset(np.arange(count))
    inputs = []
    for now in range(N):
        again = np.flatnonzero((restart == now) & (now > 0))
        if again.size:
            policy.reset(again)
        inputs.append(np.asarray(policy.act({"measurement": wrap(measurements[:, now])})))
    return np.stack(inputs, axis=1)


@settings(deadline=None)
@given(policies(), st.data())
def test_a_batch_gets_the_inputs_of_each_environment(case, data):
    """Also if some environments start again, and so are at another time step than the others."""
    policy, measurements = case
    count, N, _ = measurements.shape
    restart = np.array(data.draw(st.lists(st.integers(0, N - 1), min_size=count, max_size=count)))
    expected = one_by_one(policy, measurements, restart)
    size = 1 + np.abs(policy.gain).max() * (1 + np.abs(measurements).max() + np.abs(policy.expected).max())
    np.testing.assert_allclose(play(policy, measurements, restart), expected, rtol=0, atol=1e-13 * size)
    for dtype, tolerance in ((torch.float64, 1e-13), (torch.float32, 1e-5)):
        batched = TorchSLSPolicy(policy.plan, policy.C, count, device="cpu", dtype=dtype)
        found = play(batched, measurements, restart, torch.as_tensor)
        assert found.dtype == (np.float64 if dtype == torch.float64 else np.float32)
        np.testing.assert_allclose(found, expected, rtol=0, atol=tolerance * size)


@pytest.fixture(scope="module")
def task():
    config = ExperimentConfig("light-dark", solver={"parallel": False})
    scenario = make_scenario(config)
    found = scenario.make_solver(config).solve(scenario.x0)
    return scenario, Plan(found.primal_x, found.primal_u, *(found[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy")))


def rollouts(task, policy, count):
    scenario, plan = task
    m = scenario.model
    return Evaluator(m, scenario.sample).run(plan, scenario.x0, ModelSimulator(m), policy, ModelSensor(m), count, seed=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param(GPU, marks=pytest.mark.skipif(GPU is None, reason="no GPU"))])
def test_rollouts_are_the_same_with_torch(task, device):
    scenario, plan = task
    policy = TorchSLSPolicy(plan, scenario.model.C, 30, device=device)
    assert isinstance(policy, Policy) and policy.information == SLSPolicy.information
    assert policy.dtype == (torch.float32 if device == "mps" else torch.float64) and policy.gain.device.type == device
    one, other = rollouts(task, SLSPolicy(plan, scenario.model.C, 30), 30), rollouts(task, policy, 30)
    np.testing.assert_allclose(other["rollout_states"], one["rollout_states"], rtol=0, atol=1e-5 if device == "mps" else 1e-12)
    np.testing.assert_array_equal(other["success"], one["success"])


def test_the_controller_can_be_chosen_by_name(task):
    scenario, plan = task
    assert isinstance(CONTROLLERS["sls-torch"].make(scenario, plan, 2, None), TorchSLSPolicy)


def test_an_invalid_measurement_is_an_error_with_torch(task):
    scenario, plan = task
    policy = TorchSLSPolicy(plan, scenario.model.C, 3, device="cpu")
    measurements = torch.zeros((3, 2), dtype=torch.float64)
    policy.act({"measurement": measurements})
    measurements[1, 0] = float("nan")
    with pytest.raises(ValueError, match="environment 1 at step 1 is not finite"):
        policy.act({"measurement": measurements})
    for wrong in (measurements[:2], measurements[:, :1], measurements[:, 0]):
        with pytest.raises(ValueError, match="must have shape"):
            policy.act({"measurement": wrong})


def test_benchmark_script(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "expe" / "numerics" / "batched_control.py"
    monkeypatch.setattr("sys.argv", [script.name, "light-dark", "--batches", "1", "20", "--output", str(tmp_path)])
    runpy.run_path(str(script), run_name="__main__")
    with (tmp_path / "data" / "batched_control.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [row.pop("environments") for row in rows] == ["1", "20"]
    assert all(float(value) > 0 for row in rows for value in row.values()) and "torch cpu float64 [ms]" in rows[0]
