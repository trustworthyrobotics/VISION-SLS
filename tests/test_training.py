"""The training of the perception network of the hardware experiment, on its images."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

for package in ("torch", "tqdm"):
    pytest.importorskip(package)

import torch  # noqa: E402

from vision_sls.perception.networks import MeasurementHead, Network  # noqa: E402
from vision_sls.training import loop  # noqa: E402
from vision_sls.training.config import Decay, LossWeights, OptimizerSettings, Tracking, TrainingConfig  # noqa: E402
from vision_sls.training.datasets import (  # noqa: E402
    TrajectoryDataset,
    error_dataset,
    feature_dataset,
    image_dataset,
    state_input_error_dataset,
)
from vision_sls.training.observability import MeasurementLoss, observability_loss  # noqa: E402

HARDWARE = Path(__file__).parents[1] / "expe/hardware"
SETTINGS = HARDWARE / "config/learn_model.yaml"


@pytest.fixture
def config(tmp_path):
    config = TrainingConfig.load(SETTINGS)
    return replace(config, train=replace(config.train, epochs=4, save_ckpt_train=str(tmp_path / "train.pt"),
                                         save_ckpt_val=str(tmp_path / "val.pt")))


@pytest.fixture
def data(config):
    return feature_dataset(HARDWARE / config.dataset.load_filename)


def value(loss, head, data):
    with torch.no_grad():
        return loss(head, *data.tensors).item()


def smallest_singular_value(head):
    return torch.linalg.svdvals(head.measurement_matrix())[-1].item()


def test_training_reduces_the_loss_and_saves_the_best_network(config, data):
    torch.manual_seed(0)
    head, loss = MeasurementHead(config.model), MeasurementLoss()
    before = value(loss, head, data)
    history = loop.train_network(head, loss, data, config.train)
    for losses in (history.train, history.validation):
        assert losses.shape == (config.train.epochs,) and np.isfinite(losses).all()
    assert value(loss, MeasurementHead(config.model).load(config.train.save_ckpt_val), data) < 0.5 * before
    assert not list(Path(config.train.save_ckpt_val).parent.glob("*.tmp"))


@pytest.mark.parametrize("decay", [None, Decay(epochs=2, factor=0.5)])
def test_learning_rate_decreases_once_over_the_training(config, data, monkeypatch, decay):
    """With several batches per epoch, it must not come back up."""
    optimizers, rates = [], []

    class Adam(torch.optim.Adam):
        def __init__(self, *args):
            super().__init__(*args)
            optimizers.append(self)

        def step(self, *args, **kwargs):
            rates.append(self.param_groups[0]["lr"])
            return super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "Adam", Adam)
    loop.train_network(MeasurementHead(config.model), MeasurementLoss(), data, replace(config.train, decay=decay))
    assert len(rates) > config.train.epochs and rates[0] == pytest.approx(1e-3)
    assert (np.diff(rates) <= 0).all()
    halfway = rates[len(rates) // 2]  # the cosine is at one half
    assert halfway == pytest.approx(5e-4 if decay is None else 2.5e-4)
    assert optimizers[0].param_groups[0]["lr"] == pytest.approx(0, abs=1e-9)


def test_observability_is_the_smallest_singular_value():
    """At rest, only the measurement itself shows the pose; if it shows all of it, nothing is left to gain."""
    rest = torch.zeros(10, 5)
    assert observability_loss(torch.eye(3), rest).item() == pytest.approx(-1)
    partial = torch.tensor([[1.0, 0, 0], [0, 1, 0], [0.6, 0.8, 0]])  # no heading
    assert observability_loss(partial, rest).item() == pytest.approx(0, abs=1e-6)
    # in motion, the velocity v (cos, sin) and the acceleration v w (-sin, cos) of the position show the heading
    position, v, w = torch.tensor([[1.0, 0, 0], [0, 1, 0]]), 0.4, 0.8
    turning = torch.tensor([[1.0, 2, heading, v, w] for heading in (0.0, 0.7, -2.0)])
    assert observability_loss(position, turning).item() == pytest.approx(-v * np.sqrt(1 + w**2), abs=1e-6)


def test_observability_loss_conditions_the_measurement_matrix(config, data):
    values = {}
    for weight in (0.0, 1.0):
        torch.manual_seed(0)
        head = MeasurementHead(config.model)
        loop.train_network(head, MeasurementLoss(LossWeights(weight_observability=weight)), data,
                           replace(config.train, epochs=20, lr=5e-3))
        values[weight] = smallest_singular_value(head)
    assert values[1.0] > 0.9 > 0.6 > values[0.0]


def test_sparsity_is_the_size_of_the_measurement_matrix(config, data):
    head = MeasurementHead(config.model)
    extra = value(MeasurementLoss(LossWeights(weight_sparsity=0.5)), head, data) - value(MeasurementLoss(), head, data)
    assert extra == pytest.approx(0.5 * head.measurement_matrix().abs().sum().item(), rel=1e-4)


def test_script_trains_the_network_of_its_settings(tmp_path, monkeypatch, capsys):
    """The same settings and seed give the same weights, and a warm start continues from them."""
    spec = importlib.util.spec_from_file_location("train_observability", HARDWARE / "train_observability.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    settings = yaml.safe_load(SETTINGS.read_text())
    weights, losses = [], []
    for name, start in (("a", None), ("b", None), ("c", "a.pt")):
        settings["train"].update(save_ckpt_val=str(tmp_path / f"{name}.pt"), save_ckpt_train=None, warm_start=start is not None,
                                 load_ckpt=None if start is None else str(tmp_path / start))
        (tmp_path / "settings.yaml").write_text(yaml.safe_dump(settings))
        script.main(["--config", str(tmp_path / "settings.yaml"), "--epochs", "2"])
        weights.append(torch.load(tmp_path / f"{name}.pt"))
        losses.append(float(capsys.readouterr().out.split(" on the validation")[0].split()[-1]))
    assert all(torch.equal(weights[0][key], weights[1][key]) for key in weights[0])
    assert losses[2] < losses[0]
    assert sorted(file.name for file in tmp_path.glob("*.pt")) == ["a.pt", "b.pt", "c.pt"]


def test_input_of_a_network_can_be_optimized():
    inputs, target = torch.nn.Parameter(torch.zeros(3)), torch.tensor([1.0, -2.0, 0.5])
    losses = loop.optimize_input(torch.nn.Identity(), inputs, lambda network, x: (network(x) - target).pow(2).sum(),
                                 OptimizerSettings(lr=0.1, epochs=200))
    assert losses[0] == pytest.approx(5.25) and losses[-1] < 1e-3
    torch.testing.assert_close(inputs.detach(), target, atol=0.05, rtol=0)


def test_tracker_sends_the_settings_and_losses_only_if_enabled(monkeypatch):
    sent = []

    class Run:
        def log(self, losses, step):
            sent.append((step, losses))

        def finish(self):
            sent.append("finished")

    wandb = type(sys)("wandb")
    wandb.init = lambda **options: sent.append(options) or Run()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    for enabled in (False, True):
        with loop.Tracker(Tracking(enabled, "project"), torch.nn.Identity(), {"seed": 1}) as tracker:
            tracker.log(0, train_loss=0.5)
        assert enabled or not sent
    assert sent == [{"project": "project", "entity": None, "config": {"seed": 1, "layers": "Identity()"}},
                    (0, {"train loss": 0.5}), "finished"]


@pytest.mark.parametrize("change, message", [
    ({"losses": {"weight_observable": 1.0}}, "losses has no setting weight_observable"),
    ({"dataset": {"load_filename": "a", "split": [0.9, 0.2]}}, "split"),
    ({"train": {"epochs": 10}}, "train needs lr"),
    ({"train": {"lr": "fast", "epochs": 10}}, "lr"),
    ({"train": {"lr": 1e-3, "epochs": 0}}, "epochs"),
    ({"train": {"lr": 1e-3, "epochs": 1, "warm_start": True}}, "load_ckpt"),
    ({"train": {"lr": 1e-3, "epochs": 1, "decay": {"epoch": 3}}}, "train.decay has no setting epoch"),
    ({"model": {"z_dim": 0, "y_red_dim": 1, "x_dim": 1}}, "z_dim"),
    ({"mode": {}}, "no setting mode"),
])
def test_wrong_settings_are_errors(tmp_path, change, message):
    file = tmp_path / "settings.yaml"
    file.write_text(yaml.safe_dump({**yaml.safe_load(SETTINGS.read_text()), **change}))
    with pytest.raises(ValueError, match=message):
        TrainingConfig.load(file)


def test_datasets(tmp_path):
    """Each sample keeps its own row, wherever the file has it."""
    n, file, features_file = 6, tmp_path / "data.pt", tmp_path / "features.pt"
    x, u, other = torch.rand(n, 3), torch.rand(n, 2), torch.rand(n, 4)

    torch.save((x, other), file)
    features, states = feature_dataset(file, states=5)[2]
    assert torch.equal(features, other[2]) and torch.equal(states[:3], x[2]) and states.shape == (5,)
    assert torch.equal(error_dataset(file, u, states=1)[3][0], other[3])
    assert torch.equal(image_dataset(file)[4][0], x[4])
    torch.save(other, features_file)
    torch.save((u, u, x), file)
    features, states = feature_dataset(file, features_file)[1]
    assert torch.equal(features, other[1]) and torch.equal(states, x[1])

    torch.save((x, u, other), file)
    inputs, errors = state_input_error_dataset(file)[5]
    assert torch.equal(inputs, torch.cat([x[5], u[5]])) and torch.equal(errors, other[5])

    torch.save((x, u, other, torch.arange(3)), file)
    trajectories = TrajectoryDataset(file, z_dim=2, nodes=4)
    images, inputs, latent, trajectory = trajectories[2]
    assert len(trajectories) == n and latent.shape == (4, 2) and latent.requires_grad
    assert torch.equal(images, x[2]) and torch.equal(inputs, u[2]) and torch.equal(trajectory, other[2])


def test_files_that_could_run_code_are_refused(tmp_path):
    torch.save({"x": Path("/")}, tmp_path / "data.pt")
    with pytest.raises(Exception, match="[Uu]nsupported|weights_only|WeightsUnpickler"):
        feature_dataset(tmp_path / "data.pt")


def test_an_interrupted_save_keeps_the_earlier_weights(tmp_path, monkeypatch):
    network, file = Network(), tmp_path / "weights.pt"
    network.weight = torch.nn.Parameter(torch.ones(2))
    network.save(file)

    def interrupted(weights, path):
        Path(path).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(KeyboardInterrupt):
        network.save(file)
    assert torch.equal(torch.load(file)["weight"], torch.ones(2))
