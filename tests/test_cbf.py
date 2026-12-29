"""The learned CBF baseline: its controller, the training of its network, and its place in the experiments."""

import copy
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from vision_sls.control.cbf import LearnedCBFPolicy, NominalPlanner
from vision_sls.evaluation import Evaluator
from vision_sls.experiments import ExperimentConfig, components, main, planners
from vision_sls.experiments import sweep as sweeps
from vision_sls.experiments.record import file_hash
from vision_sls.experiments.scenarios import make_scenario, parking_lot
from vision_sls.interfaces import Plan, Policy
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator
from vision_sls.solver.SCP_OF_SLS import SCP_OF_SLS

ROOT = Path(__file__).parents[1]


def nominal_plan(scenario):
    return Plan.from_mapping(planners.IPOPTPlanner(scenario, None).solve().arrays)


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"expe/learned_cbf/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact_distance(scenario):
    return lambda states: np.min([np.linalg.norm(states[:, :2] - center, axis=1) - radius
                                  for center, radius in scenario.obstacles], axis=0)


def make_policy(scenario, num_envs, distance, **options):
    planner = NominalPlanner(scenario.model, scenario.N, scenario.xG, scenario.obstacles, **scenario.cbf_planner)
    return LearnedCBFPolicy(nominal_plan(scenario), scenario.model, planner, distance, num_envs, **options)


@pytest.fixture(scope="module")
def scenario():
    return parking_lot(3)


def test_far_from_obstacles_it_follows_its_plan_and_stops_at_the_goal(scenario):
    policy = make_policy(scenario, 2, lambda states: np.full(len(states), 4.0))
    assert isinstance(policy, Policy)
    policy.reset(np.arange(2))
    states, step = np.tile(scenario.x0, (2, 1)), scenario.model.batched_step()
    for t in range(scenario.N):
        inputs = policy.act({"state": states})
        if not policy.arrived.any():
            np.testing.assert_allclose(inputs, np.tile(policy.plan.nominal_u[:, t], (2, 1)))
        states = step(states, inputs, np.zeros((2, 4)))
    assert policy.arrived.all()
    np.testing.assert_allclose(states[:, 3], 0, atol=1e-9)
    assert (np.linalg.norm(states[:, :2] - scenario.xG[:2], axis=1) < 0.3).all()


def test_an_unsafe_input_is_replaced_by_the_closest_safe_one(scenario):
    """The barrier only depends on the heading here, so that the yaw rate has to be positive."""
    policy = make_policy(scenario, 1, lambda states: 0.1 + 10 * (states[:, 2] - scenario.x0[2]), samples=1000)
    policy.reset(np.arange(1))
    intended = policy.plan.nominal_u[:, 0].copy()
    intended[0] = -0.5
    policy.inputs[0] = np.tile(intended, (scenario.N, 1))
    (turn, acceleration), = policy.act({"state": scenario.x0[None]})
    assert 0 <= turn < 0.3 and abs(acceleration - np.clip(intended[1], -4, 4)) < 0.6 + max(abs(intended[1]) - 3, 0)
    assert policy.outdated[0]

    # then it plans again from where it is, and applies the first input
    state = scenario.x0 + [0.05, 0, 0, 0]
    policy.distance = lambda states: np.full(len(states), 4.0)
    np.testing.assert_allclose(policy.act({"state": state[None]})[0], policy.planner.solve(state)[1][:, 0], atol=1e-6)


def test_without_a_safe_input_it_gives_up(scenario):
    asked = []

    def shrinking(states):  # always closer to an obstacle than before
        asked.append(len(states))
        return np.full(len(states), 1.0 / len(asked))

    policy = make_policy(scenario, 1, shrinking, samples=7, attempts=3)
    policy.reset(np.arange(1))
    np.testing.assert_array_equal(policy.act({"state": scenario.x0[None]}), [[0, 0]])
    assert asked == [1, 1, 7, 7, 7]


def test_rollouts_do_not_depend_on_the_others():
    scenario = parking_lot(9)
    plan = nominal_plan(scenario)

    def run(count):
        evaluator = Evaluator(scenario.model, scenario.sample, scenario.obstacles)
        return evaluator.run(plan, scenario.x0, ModelSimulator(scenario.model),
                             make_policy(scenario, count, exact_distance(scenario)), ModelSensor(scenario.model), count, 0)

    np.testing.assert_allclose(run(2)["rollout_states"][0], run(1)["rollout_states"][0], atol=1e-9)


def test_original_definitions():
    """Stops at the goal, and forgets what comes after; a collision before that is a violation."""
    scenario, outcomes = parking_lot(3), script("summarize").original_outcomes
    goal, obstacle, elsewhere = [*scenario.xG[:2], 0, 0], [*scenario.obstacles[1][0], 0, 0], [-2.0, 0.0, 0, 0]
    fast = [*scenario.xG[:2], 0, 1.5]
    runs = [[elsewhere, goal, obstacle], [elsewhere, obstacle, goal], [elsewhere, elsewhere, elsewhere],
            [elsewhere, fast, obstacle], [elsewhere, elsewhere, fast]]
    success, violation = outcomes(np.array(runs, dtype=float).transpose(0, 2, 1), scenario)
    assert success.tolist() == [True, False, False, False, True] and violation.tolist() == [False, True, False, True, False]


def test_training_on_patches_is_training_on_full_images():
    torch = pytest.importorskip("torch")
    from vision_sls.perception.distance import DistanceNetwork

    train = script("train_cbf")
    torch.manual_seed(0)
    full = DistanceNetwork().double()
    full.head[3].p = 0.0  # dropout draws at random
    fast = copy.deepcopy(full)
    size, patch, corners = 96, 24, torch.tensor([[0, 0], [72, 72], [0, 72], [50, 33], [7, 61]])
    background = torch.randint(0, 256, (1, 3, size, size)).double()
    patches = torch.randint(0, 256, (len(corners), 3, patch, patch)).double()
    images = background.repeat(len(corners), 1, 1, 1)
    for image, own, (row, column) in zip(images, patches, corners, strict=True):
        image[:, row : row + patch, column : column + patch] = own
    for training in (True, False):
        full.train(training)
        fast.train(training)
        outputs = full(images), train.forward(fast, background, patches, corners)
        torch.testing.assert_close(*outputs, rtol=0, atol=1e-12)
        for output in outputs:
            output.square().sum().backward()
    for one, other in zip(full.parameters(), fast.parameters(), strict=True):
        torch.testing.assert_close(one.grad, other.grad, rtol=0, atol=1e-12)
    for one, other in zip(full.buffers(), fast.buffers(), strict=True):
        torch.testing.assert_close(one, other, rtol=1e-12, atol=1e-12)


def test_wrong_gradients_of_a_device_are_noticed(monkeypatch):
    torch = pytest.importorskip("torch")
    train = script("train_cbf")
    data = (torch.randint(0, 256, (1, 3, 96, 96)).float(), torch.randint(0, 256, (8, 32, 32, 3), dtype=torch.uint8),
            torch.randint(0, 65, (8, 2)), None)
    assert train.same_gradients(data, 8, "cpu")
    forward, calls = train.forward, []

    def wrong_the_second_time(*args):
        calls.append(args)
        return forward(*args) * len(calls)

    monkeypatch.setattr(train, "forward", wrong_the_second_time)
    assert not train.same_gradients(data, 8, "cpu")
    if torch.backends.mps.is_available() and torch.__version__.startswith("2.0."):
        monkeypatch.setattr(train, "forward", forward)
        assert train.same_gradients(data, 8, "mps")


def test_settled_statistics_are_those_of_the_images():
    torch = pytest.importorskip("torch")
    train = script("train_cbf")
    network, draw = train.DistanceNetwork(), torch.Generator().manual_seed(0)
    data = (torch.randint(0, 256, (1, 3, 64, 64), generator=draw).float(),
            torch.randint(0, 256, (6, 32, 32, 3), dtype=torch.uint8, generator=draw),
            torch.randint(0, 33, (6, 2), generator=draw), torch.zeros(6, 1))
    train.settle(network, data, 6, "cpu")
    images = data[0].repeat(6, 1, 1, 1)
    for image, patch, (row, column) in zip(images, data[1], data[2], strict=True):
        image[:, row : row + 32, column : column + 32] = patch.permute(2, 0, 1)
    features = network.features[0](images)
    torch.testing.assert_close(network.features[1].running_mean, features.mean((0, 2, 3)), rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(network.features[1].running_var, features.var((0, 2, 3)), rtol=1e-4, atol=1e-3)
    assert network.features[1].momentum == 0.1


def test_a_patch_keeps_the_whole_image():
    pytest.importorskip("pybullet")
    data = script("generate_cbf_data")
    background = np.zeros((200, 200, 3), dtype=np.uint8)
    for corner in ((0, 0), (190, 195), (60, 100)):
        image = background.copy()
        image[corner[0] : corner[0] + 80, corner[1] : corner[1] + 70, 1] = 9
        patch, (row, column) = data.crop(image, background)
        again = background.copy()
        again[row : row + data.PATCH, column : column + data.PATCH] = patch
        np.testing.assert_array_equal(again, image)
    with pytest.raises(ValueError, match="more than a patch"):
        data.crop(background + np.uint8(1), background)


@pytest.mark.parametrize("config", [{"scenario": "light-dark"}, {"scenario": "parking-lot", "simulator": "model"}])
def test_only_for_the_parking_lot_with_images(config):
    config = ExperimentConfig(controller="cbf", **config)
    with pytest.raises(ValueError, match="cbf"):
        components.resolve(make_scenario(config), config)


@pytest.fixture
def no_window(monkeypatch):
    """A camera with black images and a network that sees no obstacle."""
    torch = pytest.importorskip("torch")
    from vision_sls.perception import distance

    monkeypatch.setattr(components, "camera", lambda scenario: lambda state: np.zeros((8, 8, 3), dtype=np.uint8))
    monkeypatch.setattr(distance.DistanceNetwork, "load", lambda file, device: lambda images: torch.ones(len(images), 1))


def test_it_runs_without_a_plan_of_ours(no_window, tmp_path, monkeypatch):
    def no_plan(*args, **kwargs):
        raise AssertionError("planned")

    monkeypatch.setattr(SCP_OF_SLS, "solve", no_plan)
    config = ["--config", str(ROOT / "expe/configs/cbf.yaml"), "--rollouts", "2"]
    for step in ([], ["--simulate-only"]):  # as for every controller
        assert main([*config, "--output", str(tmp_path), *step]) == 0
    record = json.loads((tmp_path / "data/rollout_0_cbf_model.json").read_text())
    assert record["policy"]["observes"] == ["state"]
    assert record["plan_sha256"] == file_hash(tmp_path / "data/unicycle_of_perception_0_nominal.npz")

    assert sweeps.main([*config, "--vary", "index=0,3", "--output", str(tmp_path / "sweep")]) == 0
    with (tmp_path / "sweep/sweep.csv").open() as file:
        assert len({row["plan"] for row in csv.DictReader(file)}) == 2


def test_no_trajectory_is_a_planning_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(planners.NominalPlanner, "solve", lambda self, x0: None)
    assert main(["--config", str(ROOT / "expe/configs/cbf.yaml"), "--output", str(tmp_path)]) == 1
    assert "IPOPT finds no nominal trajectory" in capsys.readouterr().err
    assert not list(tmp_path.glob("data/*.npz"))


def test_the_stored_network_loads():
    pytest.importorskip("torch")
    from vision_sls.perception.distance import DistanceNetwork

    assert not DistanceNetwork.load(components.CBF_NETWORK, "cpu").training
