"""The correction of the perception for the images of another computer, on made-up features."""

import importlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

RENDERING = Path(__file__).parents[1] / "expe/rendering"


@pytest.fixture
def script(monkeypatch):
    for package in ("pybullet", "torchvision"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(RENDERING))
    return importlib.import_module("train_head")


@pytest.fixture
def problem():
    """A network that is right on the original features; the rendered ones are shifted and mixed."""
    torch.manual_seed(0)
    head = torch.nn.Module()
    head.net = torch.nn.Sequential(torch.nn.Linear(12, 32), torch.nn.GELU(), torch.nn.Linear(32, 2))
    head.forward = lambda x: head.net(x)
    original = torch.randn(600, 12)
    rendered = (original - 0.5) @ torch.linalg.inv(torch.eye(12) + 0.2 * torch.randn(12, 12))
    with torch.no_grad():
        return head, rendered, original, head(original)


def test_correction_is_part_of_the_first_layer(script, problem):
    head, x, _, _ = problem
    matrix, shift = torch.randn(12, 12), torch.randn(12)
    with torch.no_grad():
        expected = head(x + x @ matrix + shift)
        script.correct(head, matrix, shift)
        torch.testing.assert_close(head(x), expected, atol=1e-4, rtol=1e-4)


def test_pairs_of_images_recover_the_measurements(script, problem):
    head, rendered, original, targets = problem
    assert script.errors(head, rendered, targets).median() > 0.05
    script.align(head, rendered[:500], original[:500], targets[:500])
    assert script.errors(head, rendered[500:], targets[500:]).max() < 1e-3


def test_training_goes_on_from_the_given_network(script, problem):
    """Without original features, as for the quadrotor."""
    head, rendered, _, targets = problem
    before = script.errors(head, rendered[500:], targets[500:]).median()
    script.fine_tune(head, rendered[:500], targets[:500], epochs=60, rate=3e-3)
    assert script.errors(head, rendered[500:], targets[500:]).median() < 0.5 * before


def test_quadrotor_bound_is_fitted_to_the_errors(script, tmp_path):
    """Larger near the ground, as the errors; saved as the planner reads it."""
    from vision_sls.perception.bounds import QuadrotorNoiseBound

    rng = np.random.default_rng(0)
    states = rng.uniform([-2, 0, 0, 0, 0, 0, -0.25, -0.25, 0, 0], [2, 4, 2, 0, 0, 0, 0.25, 0.25, 0, 0], (900, 10))
    error = (0.02 + 0.1 * (2 - states[:, [2]]) ** 2 / 4) * rng.uniform(0, 1, (900, 5))
    np.savez(tmp_path / "bound.npz", **script.fit_quadrotor_bound(states[:600], error[:600], coverage=0.97, degree=2))
    bound = np.asarray(QuadrotorNoiseBound(tmp_path / "bound.npz")(states.T)).T
    assert (error[600:] <= bound[600:]).mean() > 0.94 and (bound >= np.median(error[:600], axis=0) - 1e-12).all()
    low, high = states[:, 2] < 0.3, states[:, 2] > 1.7
    assert (bound[low].mean(axis=0) > 2 * bound[high].mean(axis=0)).all()


def test_textures_for_apple():
    scenes = pytest.importorskip("vision_sls.simulation.pybullet_scenes")
    texture = np.random.default_rng(0).integers(0, 256, (6, 5, 3), dtype=np.uint8)
    drawn = scenes.as_on_nvidia(texture)
    assert drawn.shape == (6, 4, 3) and (drawn[::2] == drawn[1::2]).all() and (drawn[:, ::2] == drawn[:, 1::2]).all()
    rows = texture[[1, 2]].astype(float).mean(axis=0)  # one row higher; 5 columns become 2 of 2.5 columns
    np.testing.assert_allclose(drawn[0, 0], (rows[0] + rows[1] + rows[2] / 2) / 2.5, atol=0.5001)


def test_states_are_inside_the_scenes(script):
    from vision_sls.simulation.pybullet_scenes import FOREST

    render = importlib.import_module("render_features")
    states = render.quadrotor_states(np.random.default_rng(0), 300)
    assert states.shape == (300, 10)
    assert all((np.hypot(states[:, 0] - c[0], states[:, 1] - c[1]) > radius).all() for radius, _, c, _ in FOREST)
    sides = render.parking_edge_states(np.random.default_rng(0), 300)
    assert (np.abs(sides[:, 1]) >= 1.55).all() and (sides[:, 1] < 0).any() and (sides[:, 1] > 0).any()
    poses, features = render.original_parking_lot()
    assert poses.shape == (5000, 4) and features.shape == (5000, 1536)
