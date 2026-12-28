"""The settings of a training, from a YAML file such as expe/hardware/config/learn_model.yaml.

Every section and setting is checked: one that is unknown, missing, given twice or out of range is an error.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vision_sls.perception.networks import HeadSettings
from vision_sls.settings import read_yaml, section


@dataclass(frozen=True)
class DatasetSettings:
    load_filename: str  # states and features
    split: tuple[float, float] = (0.95, 0.05)  # shares of the training and the validation

    def __post_init__(self) -> None:
        object.__setattr__(self, "split", tuple(self.split))
        if len(self.split) != 2 or min(self.split) <= 0 or abs(sum(self.split) - 1) > 1e-6:
            raise ValueError(f"dataset.split must be two positive shares that sum to 1, got {self.split}")


@dataclass(frozen=True)
class LossWeights:
    weight_observability: float = 0.0  # of the observability of the pose, see vision_sls.training.observability
    weight_sparsity: float = 0.0  # of the sizes of the entries of C

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, int | float) or not value >= 0:
                raise ValueError(f"losses.{name} must be zero or more, got {value!r}")


@dataclass(frozen=True)
class Decay:
    """Multiply the learning rate by factor every so many epochs, on top of its cosine."""

    epochs: int
    factor: float


@dataclass(frozen=True)
class Tracking:
    """Weights & Biases: sends the settings and the losses to its server. Needs pip install wandb."""

    enabled: bool = False
    project: str | None = None
    entity: str | None = None


@dataclass(frozen=True)
class OptimizerSettings:
    lr: float
    epochs: int
    batch_size: int = 64
    decay: Decay | None = None
    warm_start: bool = False  # start from load_ckpt
    load_ckpt: str | None = None
    save_ckpt_train: str | None = None  # the weights with the lowest loss on the training data, None to not save them
    save_ckpt_val: str | None = None  # the same on the validation data
    wandb: Tracking = field(default_factory=Tracking)

    def __post_init__(self) -> None:
        for name, cls in (("decay", Decay), ("wandb", Tracking)):
            if isinstance(getattr(self, name), Mapping):
                object.__setattr__(self, name, section(cls, f"train.{name}", getattr(self, name)))
        if not isinstance(self.lr, int | float) or not self.lr > 0:
            raise ValueError(f"train.lr must be positive, got {self.lr!r}")
        for name in ("epochs", "batch_size"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"train.{name} must be a positive integer, got {getattr(self, name)!r}")
        if self.warm_start and self.load_ckpt is None:
            raise ValueError("train.warm_start needs train.load_ckpt")


@dataclass(frozen=True)
class TrainingConfig:
    dataset: DatasetSettings
    model: HeadSettings
    train: OptimizerSettings
    losses: LossWeights = field(default_factory=LossWeights)
    seed: int = 0
    device: str = "auto"  # an NVIDIA GPU if there is one, otherwise the CPU; or a device of torch

    def __post_init__(self) -> None:
        sections = {"dataset": DatasetSettings, "model": HeadSettings, "train": OptimizerSettings, "losses": LossWeights}
        for name, cls in sections.items():
            if isinstance(getattr(self, name), Mapping):
                object.__setattr__(self, name, section(cls, name, getattr(self, name)))

    @classmethod
    def load(cls, file: str | Path) -> "TrainingConfig":
        return section(cls, str(file), read_yaml(file))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def torch_device(self) -> str:
        import torch

        return ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
