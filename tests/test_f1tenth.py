"""The F1/10 car, which measures its heading with a LiDAR in a hallway."""

import json
from pathlib import Path

import numpy as np
import pytest

from vision_sls.experiments import ExperimentConfig, components
from vision_sls.experiments.runner import main
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.simulation.hallway import WALLS, HallwayLidar

UP = np.pi / 2  # heading along the hallway
MIDDLE = 31.5  # of the 64 rays


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    pytest.importorskip("torch")
    output = tmp_path_factory.mktemp("f1tenth")
    assert main(["f1tenth", "--rollouts", "100", "--output", str(output)]) == 0
    return output


def interpolated(distances, angle):
    return np.interp(angle, HallwayLidar.ANGLES, distances)


def test_distances_to_the_walls():
    """The side walls are 0.75 m away from the middle, 0.75 / cos(a) at an angle a from the shortest ray."""
    distances = HallwayLidar()(np.array([0.0, 0.0, UP]))
    beside = np.abs(np.abs(HallwayLidar.ANGLES) - np.pi / 2) < 1.0
    np.testing.assert_allclose(distances[beside], 0.75 / np.sin(np.abs(HallwayLidar.ANGLES[beside])), rtol=1e-12)
    np.testing.assert_allclose(distances, distances[::-1], rtol=1e-12)
    assert distances[31] == distances[32] == HallwayLidar.RANGE  # the end is 10 m ahead


def test_rays_go_from_right_to_left():
    distances = HallwayLidar()(np.array([0.5, 0.0, UP]))  # near the right wall
    assert interpolated(distances, -UP) == pytest.approx(0.25, rel=0.01)
    assert interpolated(distances, UP) == pytest.approx(1.25, rel=0.01)


def test_turning_the_car_turns_the_rays():
    lidar, turn = HallwayLidar(), 2 * (HallwayLidar.ANGLES[1] - HallwayLidar.ANGLES[0])
    ahead, turned = lidar(np.array([0.2, 1.0, UP])), lidar(np.array([0.2, 1.0, UP + turn]))
    np.testing.assert_allclose(turned[:-2], ahead[2:], rtol=1e-9)


def test_the_next_hallway_opens_to_the_right():
    distances = HallwayLidar()(np.array([0.0, 9.25, UP]))
    assert interpolated(distances, 0.0) == pytest.approx(0.75, rel=0.01)
    assert interpolated(distances, UP) == pytest.approx(0.75, rel=0.01)
    assert interpolated(distances, -UP) == HallwayLidar.RANGE


def test_every_ray_ends_on_a_wall_or_out_of_range():
    rng = np.random.default_rng(0)
    states = np.column_stack([rng.uniform(-0.7, 0.7, 50), rng.uniform(-6, 9.9, 50), rng.uniform(UP - 1, UP + 1, 50)])
    distances = HallwayLidar().scan(states)
    angles = states[:, 2, None] + HallwayLidar.ANGLES
    ends = states[:, None, :2] + distances[:, :, None] * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    start, wall = WALLS[:, :2], WALLS[:, 2:] - WALLS[:, :2]
    nearest = start + np.clip(np.sum((ends[:, :, None] - start) * wall, -1) / np.sum(wall**2, -1), 0, 1)[..., None] * wall
    to_wall = np.linalg.norm(ends[:, :, None] - nearest, axis=-1).min(-1)
    assert (to_wall[distances < HallwayLidar.RANGE] < 1e-9).all()
    np.testing.assert_array_equal(HallwayLidar()(states[3]), distances[3])


def test_all_rollouts_are_safe(run):
    """As in the paper. The tube also covers all of them."""
    record = json.loads((run / "data/rollout_0.json").read_text())
    assert record["violation_rate"] == 0 and record["success_rate"] == 1
    assert list(record["perception"]["files"]) == ["lidar_network.pt"]
    rollouts, plan = np.load(run / "data/rollout_0.npz"), np.load(run / "data/f1tenth_0.npz")
    starts = rollouts["rollout_states"][:, :, 0]
    assert np.ptp(starts[:, 0]) > 0.8 and np.abs(starts[:, 0]).max() <= 0.5
    deviation = np.abs(rollouts["rollout_states"] - plan["nominal_traj"])
    assert (deviation <= plan["backoff_x"].T + 1e-3).all()


def test_network_stays_within_the_assumed_noise():
    """At states between those of the training."""
    pytest.importorskip("torch")
    from vision_sls.perception.lidar import LidarPerception

    m = make_scenario(ExperimentConfig("f1tenth")).model
    rng = np.random.default_rng(1)
    states = np.column_stack([rng.uniform(-0.6, 0.5, 5000), rng.uniform(-7, 8, 5000), rng.uniform(UP - 1, UP + 0.6, 5000)])
    perception = LidarPerception.load(Path(components.ROOT) / "expe/f1tenth/data/lidar_network.pt")
    error = perception.measure(HallwayLidar().scan(states), np.zeros((5000, 3))) - states @ m.C.T
    assert np.mean(np.linalg.norm(error, axis=1) <= m.F[0, 0]) >= 0.99


@pytest.mark.parametrize(("scenario", "choice"), [
    ("f1tenth", {"simulator": "pybullet"}), ("f1tenth", {"perception": "dino"}), ("f1tenth", {"simulator": "model"}),
    ("parking-lot", {"simulator": "lidar"}), ("light-dark", {"perception": "lidar"})])
def test_other_sensors_are_rejected(scenario, choice):
    config = ExperimentConfig(scenario, **choice)
    with pytest.raises(ValueError, match="has no|takes scans, but the simulator"):
        components.resolve(make_scenario(config), config)


def test_there_is_no_video():
    with pytest.raises(ValueError, match="no PyBullet scene"):
        components.camera(make_scenario(ExperimentConfig("f1tenth")))
