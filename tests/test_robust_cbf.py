"""The baseline on the F1/10 car, the robust barrier function, and the random starts of the humanoid."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from vision_sls.control.robust_cbf import RobustCBFPolicy
from vision_sls.experiments import ExperimentConfig, components, main
from vision_sls.experiments.record import file_hash
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.interfaces import Policy
from vision_sls.simulation.hallway import HallwayLidar

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "expe/configs/robust-cbf.yaml"


def velocity(x, **options):
    policy = RobustCBFPolicy((-0.75, 0.75), np.array([6.0, 9.25]), np.ones(2), **options)
    assert isinstance(policy, Policy)
    policy.reset(np.arange(1))
    return policy.act({"measurement": np.array([[x, 0.0, np.pi / 2]])})[0]


def test_it_slows_down_towards_a_wall_and_stops_at_the_margin():
    np.testing.assert_allclose(velocity(0.0), [0.4, 1.0])  # the target would ask for 1 m/s
    np.testing.assert_allclose(velocity(0.4), [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(velocity(0.6), [-0.2, 1.0])  # inside the margin: back
    np.testing.assert_allclose(velocity(-0.9), [1.0, 1.0])  # beyond the left wall


def test_without_margin_it_stops_at_the_wall():
    np.testing.assert_allclose(velocity(0.6, margin=0.0), [0.15, 1.0])


def test_walls_and_speed_are_those_of_the_model():
    scenario = make_scenario(ExperimentConfig("f1tenth"))
    policy = components.CONTROLLERS["robust-cbf"].make(scenario, None, 1, None)
    assert policy.walls == (-0.75, 0.75) and policy.margin == 0.35
    np.testing.assert_array_equal(policy.max_speed, [1, 1])
    assert components.CONTROLLERS["vanilla-cbf"].make(scenario, None, 1, None).margin == 0


@pytest.mark.parametrize(("controller", "safe"), [("robust-cbf", True), ("vanilla-cbf", False)])
def test_only_the_margin_keeps_the_car_off_the_wall(controller, safe, tmp_path):
    pytest.importorskip("torch")
    assert main(["--config", str(CONFIG), "--controller", controller, "--output", str(tmp_path)]) == 0
    record, = (json.loads(file.read_text()) for file in (tmp_path / "data").glob("rollout*.json"))
    assert record["violation_rate"] == (0 if safe else 1)
    assert record["policy"] == {"observes": ["measurement"], "knows": ["model"]}
    assert record["plan_sha256"] == file_hash(tmp_path / "data/f1tenth_0_straight.npz")


def test_most_position_errors_are_far_below_the_margin():
    pytest.importorskip("torch")
    perception = make_scenario(ExperimentConfig("f1tenth")).state_network(ROOT / "expe/f1tenth")
    rng = np.random.default_rng(3)
    states = np.column_stack([rng.uniform(-0.7, 0.7, 5000), rng.uniform(-6, 9, 5000), np.full(5000, np.pi / 2)])
    error = np.abs(perception.measure(HallwayLidar().scan(states), np.zeros((5000, 3))) - states)[:, 0]
    assert np.quantile(error, 0.75) < 0.1 and np.mean(error < 0.35) > 0.99


@pytest.mark.parametrize(("choice", "message"), [
    ({"controller": "robust-cbf"}, "robust-cbf needs measurements of the state, but the perception lidar measures the output"),
    ({"perception": "lidar-state"}, "sls needs measurements of the output, but the perception lidar-state measures the state"),
    ({"scenario": "parking-lot", "controller": "robust-cbf"}, "parking-lot has no controller 'robust-cbf'"),
    ({"scenario": "light-dark", "perception": "lidar-state"}, "light-dark has no perception 'lidar-state'")])
def test_other_combinations_are_rejected(choice, message):
    config = ExperimentConfig(**{"scenario": "f1tenth", **choice})
    with pytest.raises(ValueError, match=message):
        components.resolve(make_scenario(config), config)


def test_the_nonrobust_variant_without_information_gathering():
    config = ExperimentConfig("parking-lot", "nonrobust-CE")
    options = make_scenario(config).solver_config(config)
    assert options.non_robust and options.certainty_equivalent
    config = ExperimentConfig("parking-lot", "nonrobust")
    assert not make_scenario(config).solver_config(config).certainty_equivalent


def test_random_starts_of_the_humanoid():
    spec = importlib.util.spec_from_file_location("random_starts", ROOT / "expe/humanoid/random_starts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    planned, limit = np.full(59, 0.5), np.full(59, 1.0)
    limit[6] = 0.501  # many directions leave it
    drawn = module.draw_starts(planned, np.zeros(59), limit, 15, 0.05, seed=1)
    assert drawn.shape == (15, 59) and (drawn <= limit).all()
    np.testing.assert_allclose(np.linalg.norm(drawn - planned, axis=1), 0.05)
    assert len(np.unique(drawn[:, 0])) == 15
