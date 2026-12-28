"""The trained networks and the noise that the planners assume, on the DINOv2 features of images that are in the repository."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vision_sls.dyn.turtlebot_of import Turtlebot_OF  # noqa: E402
from vision_sls.dyn.unicycle_of_perception import Unicycle_OF  # noqa: E402
from vision_sls.experiments import components  # noqa: E402
from vision_sls.experiments.scenarios import PARKING_OFFSET  # noqa: E402
from vision_sls.perception.bounds import QuadrotorNoiseBound  # noqa: E402
from vision_sls.perception.networks import HeadSettings, MeasurementHead  # noqa: E402

EXPE = Path(__file__).parents[1] / "expe"
CAR_IMAGES = "parking_lot/data/unicycle_10000_512small_03width_background4_075w_3pi4_op097_dino_1536_states_large_val.pt"


def load(path):
    return torch.load(EXPE / path, map_location="cpu")


def test_car_network_stays_within_its_noise_bound(monkeypatch):
    """On 5000 images that the network was not trained on. The bound was fitted to hold for 97% of the images, for the
    largest component of the error."""
    pytest.importorskip("torchvision")
    from vision_sls.perception import dino, dinov2

    monkeypatch.setattr(dinov2, "load_dino_v2_model", lambda size: torch.nn.ModuleDict({"patch_embed": torch.nn.Identity()}))
    m, (poses, features) = Unicycle_OF(), load(CAR_IMAGES)
    perception = dino.DinoPerception.parking_lot(EXPE / "parking_lot", m.C, PARKING_OFFSET, device="cpu")
    with torch.no_grad():
        measured = perception.head(features).numpy() - perception.bias
    x = np.column_stack([poses.numpy(), np.zeros(len(poses))]) - PARKING_OFFSET  # in the planner's coordinates
    error, bound = np.abs(measured - x @ m.C.T).max(axis=1), np.asarray(m.get_disturbance(x.T))
    assert np.mean(error <= bound) >= 0.97
    assert np.median(bound) < 0.15  # and the bound is not loose: the car sees its position to about 10 cm


def test_replayed_errors_are_those_of_the_original_images(monkeypatch):
    """At the calibration states, also after a full turn: the images are the same."""
    monkeypatch.setitem(components.PERCEPTIONS, "replay", None)  # the script registers it; removed after the test
    replay = runpy.run_path(str(EXPE / "parking_lot/replay_errors.py"))
    C = np.asarray(Unicycle_OF().C)
    states, features = replay["calibration"]()
    expected = replay["errors"](features, states, C)
    perception = components.PERCEPTIONS["replay"](SimpleNamespace(model=SimpleNamespace(C=C)), None)
    for turn in (0.0, 2 * np.pi):
        turned = states[:100] + np.array([0.0, 0.0, turn, 0.0])
        np.testing.assert_allclose(perception.measure(turned, np.zeros((100, 3))) - turned @ C.T, expected[:100], atol=1e-6)


@pytest.mark.parametrize("checkpoint", ["turtlebot_train.pt", "turtlebot_val.pt"])
def test_turtlebot_network_stays_within_the_assumed_noise(checkpoint):
    """On the images of the hardware experiment; most of them were used for training."""
    poses, features = load("hardware/dataset/data.pt")
    network = MeasurementHead(HeadSettings(z_dim=1024, y_red_dim=3, x_dim=3)).load(EXPE / "hardware/checkpoints" / checkpoint)
    m = Turtlebot_OF()
    with torch.no_grad():
        error = network(features).numpy() - poses.numpy() @ m.C[:, :3].T
    assert np.mean(np.linalg.norm(error, axis=1) <= m.F[0, 0]) >= 0.99


def test_quadrotor_bound_is_that_of_its_network():
    fitted = load("quad_perception/data/theta_lp_large_new2_val.pt").detach().numpy()
    np.testing.assert_array_equal(QuadrotorNoiseBound().theta_poly, fitted)

