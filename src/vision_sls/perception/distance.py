"""A network that tells the distance to the nearest obstacle from a camera image, for the learned CBF. Needs torch."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from vision_sls.interfaces import IMAGE


class DistanceNetwork(nn.Module):
    """From images [n, 3, height, width], with colours from 0 to 255, to the distance, scaled to [0, 1] over RANGE.

    The layers have the names and shapes of the original code, whose checkpoints load.
    """

    RANGE = (-0.4, 4.0)  # m

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = 3
        for following, kernel in ((32, 5), (64, 3), (128, 3), (256, 3)):
            layers += [nn.Conv2d(channels, following, kernel, stride=2, padding=kernel // 2), nn.BatchNorm2d(following),
                       nn.SiLU()]
            channels = following
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((1, 1)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(256, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(images))

    @classmethod
    def scale(cls, distances: np.ndarray) -> np.ndarray:
        low, high = cls.RANGE
        return np.clip((distances - low) / (high - low), 0.0, 1.0)

    @classmethod
    def unscale(cls, outputs: np.ndarray) -> np.ndarray:
        low, high = cls.RANGE
        return np.clip(outputs * (high - low) + low, low, high)

    @classmethod
    def load(cls, file: Path, device: str) -> "DistanceNetwork":
        """From the weights alone, or from a checkpoint of the training."""
        network, stored = cls().to(device), torch.load(file, map_location=device)
        network.load_state_dict(stored.get("model_state_dict", stored))
        return network.eval()


class ObstacleDistance:
    """The distance to the nearest obstacle that the network sees in the image of each state [n, nx], in m: [n]."""

    def __init__(self, camera: Callable[[np.ndarray], Any], network: nn.Module, device: str):
        self.camera, self.network, self.device = camera, network, device

    def __call__(self, states: np.ndarray) -> np.ndarray:
        seen = [self.camera(state) for state in states]
        IMAGE.check("the network takes RGB images, but got one", seen[0])
        images = torch.from_numpy(np.stack(seen)).to(self.device)
        with torch.no_grad():
            outputs = self.network(images.permute(0, 3, 1, 2).float())
        return DistanceNetwork.unscale(outputs.cpu().numpy()[:, 0].astype(float))
