"""A trained network on DINOv2 features: from a camera image to a measurement. Needs torch.

The networks and their noise bounds were trained on the images of one simulator (see vision_sls.simulation.pybullet_scenes)
and are only valid with it.
"""

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from vision_sls.interfaces import IMAGE
from vision_sls.perception.dinov2 import FeatureExtractor
from vision_sls.perception.networks import HeadSettings, MeasurementHead

PARKING_LOT = "data/unicycle_checkpoint_observability_ft_075w_3pi4_097_300000_post.pt"  # the trained heads, in the assets
QUADROTOR = "data/quad10d_checkpoint_observability_ft_2000000_snowdensev4.pt"


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class DinoPerception:
    """Image -> DINOv2 class token -> trained head -> measurement in the planner's coordinates.

    The sensor noise drawn by the simulation is ignored: the network brings its own.
    """

    # images that go through DINOv2 at once. With 1, avg_inference_time is what a robot with one camera would wait for. On an
    # M1, 8 give the same measurements in 20% less time per image, and more give nothing; other GPUs may gain more
    batch_size = 1

    def __init__(self, head: torch.nn.Module, backbone: str, device: str, bias: np.ndarray | float = 0.0,
                 files: Sequence[Path] = ()):
        """
        :param head: from the DINOv2 class token to the measurement
        :param backbone: DINOv2 size, vitl14 or vitg14
        :param bias: subtracted from the output, where the network was trained in shifted coordinates
        :param files: that the head was loaded from, for the record of a run
        """
        self.head, self.device, self.bias = head, device, bias
        self.backbone, self.files = f"dinov2_{backbone}", list(files)
        self.extractor = FeatureExtractor(backbone, device)
        self.inference_times: list[float] = []

    @property
    def C(self) -> np.ndarray | None:
        """The measurement matrix [ny, nx] that the head was trained for."""
        matrix = getattr(self.head, "measurement_matrix", None)
        return None if matrix is None else matrix().detach().cpu().numpy()

    def features(self, images: torch.Tensor) -> torch.Tensor:
        return self.extractor(images)

    def measure(self, observations: Sequence[np.ndarray], noise: np.ndarray) -> np.ndarray:
        """:param observations: RGB images, [height, width, 3] of uint8"""
        measurements = []
        IMAGE.check("the perception takes RGB images, but got one", observations[0])  # colours in [0, 1] would pass unnoticed
        for first in range(0, len(observations), self.batch_size):
            images = np.array(observations[first:first + self.batch_size])
            start = time.perf_counter()
            descriptors = self.features(torch.from_numpy(images).to(self.device))
            measurements.append(self.head(descriptors.to(self.device)).detach().cpu().numpy() - self.bias)
            self.inference_times += [(time.perf_counter() - start) / len(images)] * len(images)
        return np.concatenate(measurements)

    @classmethod
    def parking_lot(cls, assets: Path, C: np.ndarray, offset: np.ndarray, device: str | None = None,
                    checkpoint: Path | None = None) -> "DinoPerception":
        """Network of expe/parking_lot, trained with the car 3 m further along x than in the planner's coordinates.

        :param checkpoint: of another head for the same C, such as one of expe/rendering
        """
        device, file = device or default_device(), checkpoint or assets / PARKING_LOT
        return cls(parking_lot_head(assets, device, file), "vitg14", device, bias=C @ offset, files=[file])

    @classmethod
    def quadrotor(cls, assets: Path, device: str | None = None, checkpoint: Path | None = None) -> "DinoPerception":
        """Network of expe/quad_perception, or another head for the same measurement matrix."""
        device, file = device or default_device(), checkpoint or assets / QUADROTOR
        return cls(quadrotor_head(assets, device, file), "vitl14", device, files=[file])

    def provenance(self) -> dict[str, Any]:
        """What the measurements depend on, besides the images."""
        weights = Path(torch.hub.get_dir()) / "checkpoints" / f"{self.backbone}_pretrain.pth"
        return {"network": self.backbone, "device": self.device,
                "files": [*self.files, *([weights] if weights.is_file() else [])]}

    def statistics(self) -> dict[str, Any]:
        return {"avg_inference_time": float(np.mean(self.inference_times))} if self.inference_times else {}


def _head(assets: Path, architecture: str) -> MeasurementHead:
    settings = yaml.safe_load((assets / "data/learn_model_error_observability.yaml").read_text())
    return MeasurementHead(HeadSettings.select(settings["model"]), architecture)


def parking_lot_head(assets: Path, device: str, file: Path) -> MeasurementHead:
    return _head(assets, "parking-lot").load(file, device)


def quadrotor_head(assets: Path, device: str, file: Path) -> MeasurementHead:
    """Its measurement matrix is pruned below 0.05, as when its bound was fitted."""
    head = _head(assets, "quadrotor").load(file, device)
    with torch.no_grad():
        head.C[head.C.abs() <= 5e-2] = 0.0
    return head
