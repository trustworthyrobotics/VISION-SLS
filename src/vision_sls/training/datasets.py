"""The files of the training, as datasets of torch. All tensors of a dataset have one row per sample."""

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, TensorDataset


def load_tensors(file: str | Path) -> Sequence[torch.Tensor]:
    """The tensors of a .pt file, on the CPU. Refuses files that contain anything else, since they could run code."""
    return torch.load(file, map_location="cpu", weights_only=True)


def load_tensor(file: str | Path) -> torch.Tensor:
    """The same for a file with one tensor."""
    return torch.load(file, map_location="cpu", weights_only=True)


def feature_dataset(file: str | Path, features_file: str | Path | None = None, states: int | None = None) -> TensorDataset:
    """(features, states) of the images, as float32.

    :param file: with the states and the features; or, with features_file, with the images and the states last
    :param states: size of the state, if larger than in the file. The images do not show the others, such as the speed:
        they are drawn at random, so that the measurement matrix learns to ignore them
    """
    if features_file is None:
        x, features = load_tensors(file)
    else:
        x, features = load_tensors(file)[-1], load_tensor(features_file)
    if states is not None and states > x.shape[1]:
        x = torch.hstack([x, torch.randn(len(x), states - x.shape[1])])
    return TensorDataset(features.float(), x.float())


def error_dataset(file: str | Path, errors: torch.Tensor, states: int = 0) -> TensorDataset:
    """(states, errors), for a bound of the perception error.

    :param states: their position in the file
    """
    return TensorDataset(load_tensors(file)[states], errors)


def state_input_error_dataset(file: str | Path) -> TensorDataset:
    """(states and inputs side by side, errors), for a bound of the error of learned dynamics."""
    states, inputs, errors = load_tensors(file)
    return TensorDataset(torch.cat([states, inputs], dim=1), errors)


def image_dataset(file: str | Path) -> TensorDataset:
    """(images,), to reconstruct."""
    images, _ = load_tensors(file)
    return TensorDataset(images)


class TrajectoryDataset(Dataset):
    """(images, inputs, latent states, trajectory) of each sample. The latent states [nodes, z_dim] are learned as well."""

    def __init__(self, file: str | Path, z_dim: int, nodes: int = 1, latent: torch.Tensor | None = None,
                 device: str | torch.device = "cpu"):
        """:param latent: [n, nodes, z_dim] to start from, zero by default"""
        images, inputs, trajectories, self.times = load_tensors(file)
        self.images, self.inputs, self.trajectories = (tensor.to(device) for tensor in (images, inputs, trajectories))
        self.latent = nn.Parameter(torch.zeros(len(images), nodes, z_dim, device=device) if latent is None
                                   else latent.detach().to(device))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        return self.images[index], self.inputs[index], self.latent[index], self.trajectories[index]
