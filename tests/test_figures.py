"""The experiments of the paper from the command line to the figure, through the PyBullet scenes and the trained networks.

DINOv2 is too large to run here. For the car, the features of the closest of 5000 stored images take its place, so that the
closed loop is the real one up to that distance. For the quadrotor there are no stored images: its measurements mean
nothing, and only the files are checked.
"""

import json
import runpy
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PIL import Image

from vision_sls.experiments import main
from vision_sls.experiments.scenarios import PARKING_OFFSET
from vision_sls.plotting import figures

EXPE = Path(__file__).parents[1] / "expe"
CAR_IMAGES = "parking_lot/data/unicycle_10000_512small_03width_background4_075w_3pi4_op097_dino_1536_states_large_val.pt"
matplotlib.use("Agg")


@pytest.fixture
def backbone(monkeypatch):
    """Renders without a window, and takes the class tokens from a function of the state in place of DINOv2."""
    for package in ("torch", "torchvision"):
        pytest.importorskip(package)
    bullet = pytest.importorskip("pybullet")
    import torch

    from vision_sls.perception import dino, dinov2
    from vision_sls.simulation import pybullet_scenes

    monkeypatch.setattr(bullet, "GUI", bullet.DIRECT)
    monkeypatch.setattr(dino, "default_device", lambda: "cpu")
    states = []  # rendered, but not measured yet

    def install(camera, token):
        render = getattr(pybullet_scenes, camera).__call__

        def observe(self, x):
            states.append(x)
            return render(self, x)

        class Backbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = torch.nn.Identity()

            def forward_features(self, images):
                assert images.shape == (1, 3, 224, 224)
                return {"x_norm_clstoken": token(states.pop(0))[None]}

        monkeypatch.setattr(getattr(pybullet_scenes, camera), "__call__", observe)
        monkeypatch.setattr(dinov2, "load_dino_v2_model", lambda size: Backbone())

    return install


def command(experiment, output):
    return ["--config", str(EXPE / f"configs/revised/{experiment}.yaml"), "--variant", "CE", "--output", str(output)]


def draw(script, folder, monkeypatch, *options):
    """Run a figure script on the results in a folder, without LaTeX and at a low resolution."""
    monkeypatch.setattr(figures, "PAPER_STYLE", {"text.usetex": False, "figure.dpi": 40})
    monkeypatch.setattr("sys.argv", [script, "--results", str(folder), *map(str, options)])
    with matplotlib.rc_context():
        runpy.run_path(str(EXPE / script), run_name="__main__")
    matplotlib.pyplot.close("all")


def assert_drawn(path, height=100):
    image = np.asarray(Image.open(path).convert("L"))
    assert min(image.shape) > height and image.std() > 5


def copy_run(folder, names):
    for source, target in names.items():
        for suffix in (".npz", ".json"):
            shutil.copy(folder / "data" / f"{source}{suffix}", folder / "data" / f"{target}{suffix}")


def make_up_run(folder, plan, rollouts, nx, steps):
    """A plan and its rollouts with random numbers, for experiments that take too long or need the robot."""
    random = np.random.default_rng(0)
    states = np.cumsum(random.normal(size=(nx, steps)), axis=1) / 20
    (folder / "data").mkdir()
    np.savez(folder / "data" / f"{plan}.npz", nominal_traj=states, backoff_x=np.full((steps, nx), 0.1))
    (folder / "data" / f"{plan}.json").write_text('{"cost_tube": 1234.5}')
    if rollouts:
        runs = states + random.normal(size=(12, nx, steps)) / 50
        np.savez(folder / "data" / f"{rollouts}.npz", rollout_states=runs, rollout_states_open=runs + 0.01)


def test_light_dark_figure(tmp_path, monkeypatch):
    for variant in ("ours", "CE"):
        assert main(["light-dark", "--variant", variant, "--rollouts", "3", "--output", str(tmp_path)]) == 0
    draw("light-dark/plot.py", tmp_path, monkeypatch)
    assert_drawn(tmp_path / "imgs/light_dark.png")
    paper = (tmp_path / "imgs/light_dark.png").read_bytes()
    measured = {tube: {N: {"seconds": seconds * int(N), "tube_cost": 600.0 + int(N)} for N in ("20", "30")}
                for tube, seconds in (("riccati", 0.1), ("mosek", 2.0))}
    (tmp_path / "scaling.json").write_text(json.dumps(measured))
    draw("light-dark/plot.py", tmp_path, monkeypatch, "--measured", tmp_path / "scaling.json")
    assert (tmp_path / "imgs/light_dark.png").read_bytes() != paper


def test_humanoid_figures(tmp_path, monkeypatch):
    make_up_run(tmp_path, "G1_robust", "G1_rollout", nx=59, steps=6)
    draw("humanoid/plot_rollout.py", tmp_path, monkeypatch)
    for name in ("", "_all_CL", "_all_OL_CL"):
        assert_drawn(tmp_path / f"imgs/G1_rollout{name}.png")


def test_quadrotor_states_figure(tmp_path, monkeypatch):
    make_up_run(tmp_path, "quad10d_perception_1", "rollout_1", nx=10, steps=36)
    draw("quad_perception/plot_rollout.py", tmp_path, monkeypatch, "--index", 1, "--pdf")
    assert_drawn(tmp_path / "imgs/rollout_quad10d.png")
    assert (tmp_path / "imgs/rollout_quad10d.pdf").exists()


def test_turtlebot_figures(tmp_path, monkeypatch):
    make_up_run(tmp_path, "turtlebot_CE_0", None, nx=3, steps=61)
    draw("hardware/plot_rollout.py", tmp_path, monkeypatch)
    assert_drawn(tmp_path / "imgs/turtlebot_rollout.png")
    assert not (tmp_path / "imgs/turtlebot_images.png").exists(), "without the images of the robot"
    (tmp_path / "obs_imgs_DINO_1_6").mkdir()
    for step in range(60):
        Image.effect_noise((64, 64), 80).save(tmp_path / f"obs_imgs_DINO_1_6/frame_{step:03d}.png")
    draw("hardware/plot_rollout.py", tmp_path, monkeypatch)
    assert_drawn(tmp_path / "imgs/turtlebot_images.png", height=50)


def test_parking_lot_through_images(tmp_path, backbone, monkeypatch):
    """The commands of Fig. 4, with one variant: the car reaches its goal with the trained network in the loop."""
    import torch

    poses, features = torch.load(EXPE / CAR_IMAGES, map_location="cpu")
    backbone("ParkingLotCamera",
             lambda x: features[np.linalg.norm(poses.numpy() - (x + PARKING_OFFSET)[:3], axis=1).argmin()])
    for step in ([], ["--simulate-only"]):
        assert main([*command("parking-lot", tmp_path), "--rollouts", "2", *step]) == 0
    rollouts = np.load(tmp_path / "data/rollout_CE_0.npz")
    plan = np.load(tmp_path / "data/unicycle_of_perception_CE_0.npz")["nominal_traj"].squeeze()
    assert rollouts["avg_inference_time"] > 0
    distance = np.linalg.norm(rollouts["rollout_states"][:, :2] - plan[:2], axis=1)
    assert distance.max() < 0.3 and distance[:, -1].max() < 0.15
    assert len(list((tmp_path / "video_frames_CE").glob("*.png"))) == plan.shape[1] - 1

    # the figure compares three variants: the same run stands for all
    copy_run(tmp_path, {"unicycle_of_perception_CE_0": "unicycle_of_perception_0", "rollout_CE_0": "rollout_0"})
    copy_run(tmp_path, {"unicycle_of_perception_0": "unicycle_of_perception_nonrobust_0", "rollout_0": "rollout_nonrobust_0"})
    (tmp_path / "video_frames_CE").rename(tmp_path / "video_frames")
    draw("parking_lot/plot.py", tmp_path, monkeypatch)
    assert_drawn(tmp_path / "imgs/parking_lot_full.png")


def test_quadrotor_through_images(tmp_path, backbone, monkeypatch):
    """The commands of Fig. 5, with one variant."""
    import torch

    backbone("QuadrotorCamera", lambda x: torch.zeros(1024))
    for step in ([], ["--simulate-only"]):
        assert main([*command("quadrotor", tmp_path), "--rollouts", "1", *step]) == 0
    assert np.load(tmp_path / "data/rollout_CE_0.npz")["avg_inference_time"] > 0
    copy_run(tmp_path, {"quad10d_perception_CE_0": "quad10d_perception_0", "rollout_CE_0": "rollout_0"})
    copy_run(tmp_path, {"quad10d_perception_0": "quad10d_perception_nonrobust_0", "rollout_0": "rollout_nonrobust_0"})
    (tmp_path / "video_frames_CE").rename(tmp_path / "video_frames")
    draw("quad_perception/plot_with_baselines.py", tmp_path, monkeypatch)
    assert_drawn(tmp_path / "imgs/quad_perception.png")
