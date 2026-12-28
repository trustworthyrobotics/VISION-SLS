"""The trained heads: from the DINOv2 class token to a measurement, or from a measurement to a bound of its error.

They differ only in their layers, which are in ARCHITECTURES. Needs torch.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, TypeVar

import torch
from torch import nn

N = TypeVar("N", bound="Network")


def activation_layer(name: str) -> nn.Module:
    """A class of torch.nn, such as GELU, Mish, Tanh or ReLU. GELU is the approximation that the heads were trained with."""
    if name == "GELU":
        return nn.GELU(approximate="tanh")
    layer = getattr(nn, name, None)
    if layer is None:
        raise ValueError(f"unknown activation {name!r}: choose a class of torch.nn, such as GELU, Mish, Tanh or ReLU")
    return layer()


def mlp(sizes: Sequence[int], activation: str = "GELU", last: str | None = None, first: str | None = None) -> nn.Sequential:
    """Linear layers with an activation between them.

    :param sizes: of the input, of each hidden layer and of the output
    :param last: activation after the output, None for a linear output
    :param first: activation after the first layer, None for the same as the others
    """
    layers: list[nn.Module] = []
    for i, (before, after) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        name = last if i == len(sizes) - 2 else first if first is not None and i == 0 else activation
        layers.append(nn.Linear(before, after))
        if name is not None:
            layers.append(activation_layer(name))
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class Architecture:
    hidden: tuple[int, ...]  # sizes of the hidden layers
    activation: str = "GELU"
    first: str | None = None  # activation after the first layer, None for the same as the others
    last: str | None = None  # activation after the output, None for a linear output


ARCHITECTURES = {
    # from the DINOv2 class token to a measurement
    "turtlebot": Architecture((512, 512, 512)),
    "parking-lot": Architecture((512, 512)),
    "quadrotor": Architecture((1024,) * 8),
    "quadrotor-small": Architecture((512,) * 4),
    "linear": Architecture(()),
    # from a state or a measurement to a bound of the error
    "error": Architecture((512, 512, 512)),
    "error-sigmoid": Architecture((512, 512), "Tanh", last="Sigmoid"),  # between 0 and 1
    "bound-quadrotor": Architecture((512, 512, 512), "Mish"),
    "bound-rope": Architecture((1024,) * 4, "Mish"),
    "bound-large": Architecture((1024,) * 4, first="Tanh"),
}


@dataclass(frozen=True)
class HeadSettings:
    """Sizes of a measurement head, and what replaces the layers of its architecture. The names are those of the settings files."""

    z_dim: int  # features: 1024 for vitl14, 1536 for vitg14
    y_red_dim: int  # measurements
    x_dim: int  # states
    hidden: tuple[int, ...] | None = None
    activation: str | None = None
    output_activation: str | None = None

    def __post_init__(self) -> None:
        for name in ("z_dim", "y_red_dim", "x_dim"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer, got {getattr(self, name)!r}")
        if self.hidden is not None:
            object.__setattr__(self, "hidden", tuple(self.hidden))

    @classmethod
    def select(cls, settings: Mapping[str, Any]) -> "HeadSettings":
        """From the model section of a settings file that also has the sizes of other networks."""
        names = {field.name for field in fields(cls)}
        return cls(**{name: value for name, value in settings.items() if name in names})

    def architecture(self, name: str) -> Architecture:
        if name not in ARCHITECTURES:
            raise ValueError(f"unknown architecture {name!r}, choose from {', '.join(ARCHITECTURES)}")
        base = ARCHITECTURES[name]
        return replace(base, hidden=base.hidden if self.hidden is None else self.hidden,
                       activation=self.activation or base.activation, last=self.output_activation or base.last)


class Network(nn.Module):
    """A network whose weights can be saved and loaded."""

    def save(self, file: str | Path) -> None:
        """Under a temporary name first: an interrupted run leaves the earlier weights as they were."""
        file = Path(file)
        file.parent.mkdir(parents=True, exist_ok=True)
        temporary = file.with_name(f"{file.name}.tmp")
        torch.save(self.state_dict(), temporary)
        temporary.replace(file)

    def load(self: N, file: str | Path, device: str | torch.device = "cpu") -> N:
        """Weights saved on any device, onto this one."""
        self.load_state_dict(torch.load(file, map_location=device, weights_only=True))
        return self.to(device)


class Head(Network):
    """A multilayer perceptron, from [n, inputs] to [n, outputs]."""

    def __init__(self, inputs: int, outputs: int, architecture: Architecture):
        super().__init__()
        a = architecture
        self.net = mlp([inputs, *a.hidden, outputs], a.activation, last=a.last, first=a.first)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class MeasurementHead(Head):
    """From features [n, z_dim] to measurements [n, y_red_dim], with the matrix C [y_red_dim, x_dim] learned at the same time.

    The network is trained so that head(features of the image of x) = C x, with the rows of C scaled to length 1.
    """

    def __init__(self, settings: HeadSettings, architecture: str = "turtlebot"):
        super().__init__(settings.z_dim, settings.y_red_dim, settings.architecture(architecture))
        self.C = nn.Parameter(torch.randn(settings.y_red_dim, settings.x_dim))

    def measurement_matrix(self) -> torch.Tensor:
        """C with rows of length 1."""
        return self.C / self.C.norm(dim=1, keepdim=True)
