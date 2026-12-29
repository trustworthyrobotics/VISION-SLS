import subprocess
import sys
from pathlib import Path

import casadi as ca
import numpy as np
import pytest

from vision_sls.dyn.unicycle_of_perception import Unicycle_OF
from vision_sls.experiments import ExperimentConfig
from vision_sls.experiments import components as registry
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.perception.bounds import QuadrotorNoiseBound, UnicycleNoiseBound
from vision_sls.perception.fit_bound import PolynomialBound, fit_bound, monomials

ROOT = Path(__file__).parents[1]


@pytest.fixture
def samples():
    """Errors that grow to one side, with outliers."""
    rng = np.random.default_rng(0)
    x = rng.uniform([0, -1.5], [3, 1.5], (600, 2))
    errors = (0.01 + 0.04 * (x[:, 0] / 3) ** 2) * rng.uniform(0, 1, 600)
    errors[::100] = 0.3
    return x, errors


def test_monomials():
    np.testing.assert_allclose(monomials(np.array([[2.0, 3.0]]), 2), [[1, 3, 9, 2, 6, 4]])


@pytest.mark.parametrize("solver, count", [("lp", 300), ("scipy", 40)])
def test_bound_covers_the_share_asked_for(samples, solver, count):
    pytest.importorskip("cvxpy")
    x, errors = samples
    bound = fit_bound(x[1:count + 1], errors[1:count + 1], degree=2, coverage=0.95, solver=solver, time_limit=20)
    assert 0.94 <= bound.coverage(x[1:count + 1], errors[1:count + 1]) <= 1
    assert bound(x).mean() < 0.06, "the outliers are left out"
    if solver == "lp":
        assert bound.coverage(x[count + 1:], errors[count + 1:]) > 0.9
        assert bound(np.array([[3.0, 0.0]])) > 2 * bound(np.array([[0.0, 0.0]])), "follows the size of the errors"


def test_floor_and_higher_degree(samples):
    x, errors = samples
    bound = fit_bound(x, errors, degree=2, coverage=0.95, floor=0.02)
    assert bound.theta_bias == 0.02 and bound(x).min() >= 0.02 and bound.coverage(x, errors) >= 0.95
    raised = bound.raised(4)
    assert raised.theta_poly.shape == (15,) and np.count_nonzero(raised.theta_poly) <= 6
    np.testing.assert_allclose(raised(x), bound(x))
    with pytest.raises(ValueError, match="degree"):
        bound.raised(1)


def test_quadrotor_reads_a_bound_fitted_on_another_computer(tmp_path):
    """Of a lower degree and with a floor per measurement, through the class of the planner: numpy and CasADi agree."""
    rng = np.random.default_rng(0)
    states = rng.uniform(-1, 1, (40, 10))
    bounds = [PolynomialBound(rng.uniform(-0.05, 0.05, 21), floor, 2, 5).raised(4) for floor in (0.0, 0.01, 0.02, 0.03, 0.04)]
    np.savez(tmp_path / "bound.npz", theta_poly=np.stack([bound.theta_poly for bound in bounds], axis=1),
             theta_bias=np.array([bound.theta_bias for bound in bounds]))
    stored = QuadrotorNoiseBound(tmp_path / "bound.npz")
    expected = np.stack([bound(states[:, [0, 1, 2, 6, 7]]) for bound in bounds], axis=1)
    assert (expected == [0.0, 0.01, 0.02, 0.03, 0.04]).any(axis=0).all(), "the floors are reached"
    np.testing.assert_allclose(np.asarray(stored(states.T)).T, expected, atol=1e-12)
    np.testing.assert_allclose(stored(states[0]), expected[0], atol=1e-12)
    x = ca.MX.sym("x", 10)
    np.testing.assert_allclose(np.ravel(ca.Function("e", [x], [stored(x, 2.0)])(states[0])), 2 * expected[0], atol=1e-12)
    assert np.ndim(QuadrotorNoiseBound().theta_bias) == 0 and QuadrotorNoiseBound().theta_bias == 0
    with pytest.raises(ValueError, match="126 coefficients"):
        QuadrotorNoiseBound(ROOT / "src/vision_sls/perception/data/unicycle_observability_bound_ppoly_097_300000_val_3_0.97_0.04.npz")


def test_unknown_solver(samples):
    with pytest.raises(ValueError, match="mosek"):
        fit_bound(*samples, solver="simplex")


def test_saved_bound_is_the_one_of_the_planner(tmp_path):
    """The bound is written and read with the same order of coefficients, for the bound of the paper and a new one."""
    stored = UnicycleNoiseBound()
    states = np.random.default_rng(0).uniform([0, -1.5, -2, 0], [3, 1.5, 2, 1], (50, 4))
    data = np.load(ROOT / "src/vision_sls/perception/data/unicycle_observability_bound_ppoly_097_300000_val_3_0.97_0.04.npz")
    bound = PolynomialBound(data["theta_poly"], float(np.ravel(data["theta_bias"])[0]), int(data["degree"]), int(data["nx"]))
    expected = np.ravel(np.asarray(stored((states - [3, 0, 0, 0]).T)))  # shifts x by 3 m
    np.testing.assert_allclose(bound(states[:, :2]), expected, rtol=1e-6)
    bound.save(tmp_path / "bound.npz")
    assert np.array_equal(np.load(tmp_path / "bound.npz")["theta_poly"], data["theta_poly"])


@pytest.mark.parametrize("script", ["parking_lot/train_error_bound.py", "hardware/train_obs_error_bound.py"])
def test_scripts_run_on_the_stored_images(script, tmp_path):
    pytest.importorskip("torch")
    path = ROOT / "expe" / script
    text = path.read_text().replace('HERE / f"checkpoints/', 'Path(OUTPUT) / f"')
    copy = tmp_path / "script.py"
    copy.write_text(f"OUTPUT = {str(tmp_path)!r}\n" + text.replace("Path(__file__)", f"Path({str(path)!r})"))
    run = subprocess.run([sys.executable, str(copy)], capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert "within the bound" in run.stdout and list(tmp_path.glob("*.npz"))


def test_local_network_needs_training_and_a_camera(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "LOCAL_NETWORKS", tmp_path)
    config = ExperimentConfig(scenario="parking-lot", perception="dino-local", simulator="pybullet")
    scenario = make_scenario(config)
    registry.resolve(scenario, config)
    with pytest.raises(FileNotFoundError, match="train_head"):
        registry.PERCEPTIONS["dino-local"].make(scenario, Unicycle_OF())
    config = ExperimentConfig(scenario="light-dark", perception="dino-local")
    with pytest.raises(ValueError):
        registry.resolve(make_scenario(config), config)
