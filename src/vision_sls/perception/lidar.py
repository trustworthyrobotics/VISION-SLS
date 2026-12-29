"""A trained network on LiDAR scans, for the F1/10 car. Needs torch."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from vision_sls.interfaces import SCAN

NOISE = 2 / 3  # m, mean of the exponential noise that is added to each distance


class LidarNetwork(nn.Sequential):
    """From distances [n, rays] to measurements [n, ny]."""

    def __init__(self, rays: int = 64, ny: int = 3, width: int = 512):
        layers: list[nn.Module] = []
        for inputs in (rays, width, width):
            layers += [nn.Linear(inputs, width), nn.GELU(approximate="tanh")]
        super().__init__(*layers, nn.Linear(width, ny))


class LidarPerception:
    """Adds noise to the distances, then the network gives the measurement.

    The sensor noise drawn by the simulation is ignored: it is that of the measurement. The noise of the distances has a
    generator of its own, which starts anew with each run and does not depend on the seed of the experiment.
    """

    def __init__(self, network: nn.Module, files: Sequence[Path] = ()):
        """:param files: that the network was loaded from, for the record of a run"""
        self.network, self.files, self.random = network.eval(), list(files), np.random.default_rng(0)

    @classmethod
    def load(cls, file: Path) -> "LidarPerception":
        network = LidarNetwork()
        network.load_state_dict(torch.load(file, map_location="cpu"))
        return cls(network, [file])

    def measure(self, observations: Sequence[np.ndarray], noise: np.ndarray) -> np.ndarray:
        """:param observations: distances of each environment, [rays]"""
        SCAN.check("the perception takes LiDAR scans, but got one", observations[0])
        distances = np.stack(observations)
        distances = distances + self.random.exponential(NOISE, distances.shape)
        with torch.no_grad():
            return self.network(torch.from_numpy(distances).float()).numpy().astype(float)

    def provenance(self) -> dict[str, Any]:
        return {"network": "lidar", "device": "cpu", "files": self.files}
