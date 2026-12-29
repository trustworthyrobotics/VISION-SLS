"""From the simulated camera to the measurement, without DINOv2: a network that sees only the mean colour takes its
place. The scenes render without a window, so that their images differ from those that the networks were trained on."""

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vision_sls.control import SLSPolicy
from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.dyn.quad_10d_of_perception import Quad10d_OF
from vision_sls.dyn.unicycle_of_perception import Unicycle_OF
from vision_sls.evaluation import Disturbance, Evaluator
from vision_sls.experiments import ExperimentConfig
from vision_sls.experiments.scenarios import PARKING_OFFSET, make_scenario
from vision_sls.interfaces import Plan
from vision_sls.simulation import ModelSimulator

EXPE = Path(__file__).parents[1] / "expe"


@pytest.fixture
def dino(monkeypatch):
    """The perception module, with a backbone whose class token is the mean of each colour of the preprocessed image."""
    pytest.importorskip("torchvision")
    import torch

    from vision_sls.perception import dino, dinov2

    class MeanColour(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = torch.nn.Identity()

        def forward_features(self, images):
            assert images.shape[1:] == (3, 224, 224)
            return {"x_norm_clstoken": images.mean(dim=(2, 3))}

    monkeypatch.setattr(dinov2, "load_dino_v2_model", lambda size: MeanColour())
    return dino


def colour(images):
    """Undoes the normalisation of DINOv2: from the class token of MeanColour back to colours in [0, 1]."""
    import torch

    return images * torch.tensor([0.229, 0.224, 0.225]) + torch.tensor([0.485, 0.456, 0.406])


def test_measurement_of_an_image(dino):
    """The colours arrive in order and normalised, the bias is taken off, and the drawn noise is not used."""
    perception = dino.DinoPerception(colour, "vitl14", "cpu", bias=np.array([0.1, 0.0, 0.0]))
    image = np.full((512, 512, 3), (255, 51, 0), dtype=np.uint8)
    found = perception.measure([image, image[:, :, ::-1]], np.full((2, 3), np.nan))
    np.testing.assert_allclose(found, [[0.9, 0.2, 0.0], [-0.1, 0.2, 1.0]], atol=1e-6)
    assert perception.statistics()["avg_inference_time"] > 0


def test_an_image_in_another_range_is_an_error(dino):
    """Colours from 0 to 1 would give a measurement, but a wrong one."""
    perception = dino.DinoPerception(colour, "vitl14", "cpu")
    assert perception.C is None  # this head knows no matrix
    with pytest.raises(ValueError, match="of dtype float64, expected uint8"):
        perception.measure([np.zeros((512, 512, 3))], np.zeros((1, 3)))


def test_profiler_times_each_part_of_the_perception(dino):
    from vision_sls.experiments.profiling import Stopwatch, watch_loop

    m, watch = LightDark_OF(), Stopwatch()
    simulator, perception = ModelSimulator(m, lambda state: np.zeros((8, 8, 3), np.uint8)), dino.DinoPerception(colour, "vitl14", "cpu")
    watch_loop(watch, simulator, SimpleNamespace(act=None), perception)
    perception.measure(simulator.observe(np.zeros((2, m.nx))), np.zeros((2, 3)))
    assert {part: calls for part, (_, calls) in watch.times.items()} == {
        "rendering": 1, "trained head": 1, "DINOv2": 2, "image preprocessing": 2}


def test_the_record_names_what_the_perception_depends_on(dino, monkeypatch, tmp_path):
    monkeypatch.setattr(dino.torch.hub, "get_dir", lambda: str(tmp_path))
    head = tmp_path / "head.pt"
    perception = dino.DinoPerception(colour, "vitl14", "cpu", files=[head])
    assert perception.provenance() == {"network": "dinov2_vitl14", "device": "cpu", "files": [head]}
    weights = tmp_path / "checkpoints/dinov2_vitl14_pretrain.pth"
    weights.parent.mkdir()
    weights.touch()
    assert perception.provenance()["files"] == [head, weights]


@pytest.mark.parametrize("size", ["vitl14", "vitg14"])
def test_the_version_of_dinov2_is_fixed(monkeypatch, size):
    pytest.importorskip("torchvision")
    import torch

    from vision_sls.perception import dinov2

    asked = []
    network = torch.nn.ModuleDict({"patch_embed": torch.nn.Identity()})
    monkeypatch.setattr(torch.hub, "load", lambda *names, **options: asked.append(names) or network)
    dinov2.load_dino_v2_model(size)
    (repository, name), = asked
    assert name == f"dinov2_{size}" and re.fullmatch(r"facebookresearch/dinov2:[0-9a-f]{40}", repository)
    with pytest.raises(ValueError, match="vitg14"):
        dinov2.load_dino_v2_model("vits14")


def test_closed_loop_through_images(dino):
    """The camera paints the position of the robot as a colour, the perception reads it: the robot follows the plan."""
    m, low, size = LightDark_OF(), -2.0, 7.0  # positions from -2 to 5

    def camera(state):
        return np.full((64, 64, 3), [*np.round((state - low) / size * 255), 0], dtype=np.uint8)

    scenario, config = make_scenario(ExperimentConfig("light-dark")), ExperimentConfig("light-dark", solver={"parallel": False})
    solution = scenario.make_solver(config).solve(scenario.x0, scenario.xG)
    responses = (solution[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy"))
    plan, images = Plan(solution.primal_x, solution.primal_u, *responses), []
    N, still = plan.horizon, Disturbance(np.zeros((2, plan.horizon)), np.zeros((2, plan.horizon)))
    perception = dino.DinoPerception(lambda token: colour(token)[:, :2] * size + low, "vitl14", "cpu")
    states = Evaluator(m, None).simulate(N, SLSPolicy(plan, m.C, 1), [scenario.x0], [still], ModelSimulator(m, camera),
                                         perception, lambda env, t, image: images.append(image))
    assert len(images) == N and images[0].shape == (64, 64, 3)
    np.testing.assert_allclose(states[0], plan.nominal_x, atol=size / 255)  # one level of the colour


@pytest.mark.parametrize("name, folder, checkpoint, m", [
    ("parking_lot", "parking_lot", "unicycle_checkpoint_observability_ft_075w_3pi4_097_300000_post.pt", Unicycle_OF()),
    ("quadrotor", "quad_perception", "quad10d_checkpoint_observability_ft_2000000_snowdensev4.pt", Quad10d_OF()),
], ids=["car", "quadrotor"])
def test_planner_and_network_have_the_same_measurement_matrix(name, folder, checkpoint, m):
    torch = pytest.importorskip("torch")
    C = torch.load(EXPE / folder / "data" / checkpoint, map_location="cpu")["C"].numpy().astype(float)
    if name == "quadrotor":
        C[np.abs(C) <= 5e-2] = 0.0  # as DinoPerception.quadrotor does
    np.testing.assert_allclose(m.C, C / np.linalg.norm(C, axis=1, keepdims=True), atol=1e-6)


@pytest.fixture(scope="module")
def scenes():
    pytest.importorskip("pybullet")
    return pytest.importorskip("vision_sls.simulation.pybullet_scenes")


def check_images(camera, first, second):
    """An image depends on the state only, not on what was seen before."""
    image = camera(first)
    assert image.shape == (512, 512, 3) and image.dtype == np.uint8 and image.std() > 0
    assert np.any(camera(second) != image)
    np.testing.assert_array_equal(camera(first), image)


def test_parking_lot_camera_sees_the_car_where_it_is(scenes):
    camera = scenes.ParkingLotCamera(EXPE / "parking_lot", PARKING_OFFSET, gui=False)
    try:
        empty = camera(np.array([20.0, 0.0, 0.0, 0.0])).astype(int)
        for x, y in ((-2.7, -1.0), (-2.7, 1.0), (-0.5, -1.2)):
            rows, columns = np.nonzero(np.abs(camera(np.array([x, y, 0.0, 0.0])) - empty).max(axis=2) > 40)
            # from 2.25 m above (1.6, 0) of the scene, 90 degrees wide, with y upwards
            seen = 1.6 + (np.median(columns) - 256) / 256 * 2.25, (256 - np.median(rows)) / 256 * 2.25
            np.testing.assert_allclose(seen, (x + PARKING_OFFSET[0], y), atol=0.3)
        check_images(camera, np.array([-2.0, -1.0, 0.0, 0.0]), np.array([-2.0, -1.0, 1.0, 0.0]))
    finally:
        camera.close()


def test_quadrotor_camera_follows_position_and_tilt(scenes):
    camera = scenes.QuadrotorCamera(EXPE / "quad_perception", gui=False)
    try:
        start = np.zeros(10)
        start[:3] = 0.0, 0.0, 1.0
        for state in (0, 1, 2, 6, 7):
            moved = start.copy()
            moved[state] += 0.2
            check_images(camera, start, moved)
        faster = start.copy()
        faster[[3, 4, 5, 8, 9]] = 1.0  # speeds and rates cannot be seen
        np.testing.assert_array_equal(camera(faster), camera(start))
    finally:
        camera.close()
