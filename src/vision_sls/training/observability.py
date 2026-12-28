"""The loss of a measurement head whose matrix C is learned as well, so that the pose can be observed through it.

The pose is seen from the measurements and how they change as the robot moves. The motion is that of the TurtleBot:
x = (px, py, heading, forward speed, yaw rate), in m, rad, m/s and rad/s, at constant speeds.
"""

from collections.abc import Callable

import torch
from torch.func import jacrev

from vision_sls.perception.networks import MeasurementHead
from vision_sls.training.config import LossWeights

POSE = 3  # the first states: position and heading
SPEED_LIMITS = ((-0.2, -1.0), (0.4, 1.0))  # lowest and highest forward speed and yaw rate, those of the Turtlebot model


def turtlebot_dynamics(x: torch.Tensor) -> torch.Tensor:
    """Time derivative of the states x [n, 5]."""
    heading, speed, yaw_rate = x[:, 2:3], x[:, 3:4], x[:, 4:5]
    return torch.hstack([speed * torch.cos(heading), speed * torch.sin(heading), yaw_rate, torch.zeros_like(x[:, 3:5])])


def sample_speeds(poses: torch.Tensor) -> torch.Tensor:
    """States [n, 5] with these poses [n, 3] and random speeds: the images only show the pose."""
    low, high = torch.tensor(SPEED_LIMITS, device=poses.device)
    return torch.hstack([poses, low + (high - low) * torch.rand(poses.shape[0], 2, device=poses.device)])


def lie_derivative(function: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Time derivative of function(x) [n, outputs] along the motion."""
    return (jacobian(function, x) @ turtlebot_dynamics(x)[:, :, None]).squeeze(-1)


def jacobian(function: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Of each row of function(x) with respect to the same row of x: [n, outputs, inputs]."""
    return jacrev(lambda x: function(x).sum(dim=0))(x).transpose(0, 1)


def observability_loss(C: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Minus the smallest singular value of the observability matrix of the pose, at most 1, averaged over the states x [n, 5].

    The matrix has the derivatives, with respect to the pose, of the measurement and of its first two time derivatives.
    :param C: measurement matrix of the pose, [ny, 3]
    """
    def measurement(x: torch.Tensor) -> torch.Tensor:
        return x[:, :POSE] @ C.T

    def velocity(x: torch.Tensor) -> torch.Tensor:
        return turtlebot_dynamics(x)[:, :POSE] @ C.T

    def acceleration(x: torch.Tensor) -> torch.Tensor:
        return lie_derivative(velocity, x)

    matrix = torch.cat([jacobian(function, x) for function in (measurement, velocity, acceleration)], dim=1)
    return -torch.linalg.svdvals(matrix[:, :, :POSE]).amin(dim=1).clamp(max=1.0).mean()


class MeasurementLoss:
    """Mean distance between head(features) and C x, plus the weighted terms on C."""

    def __init__(self, weights: LossWeights | None = None):
        self.weights = weights or LossWeights()

    def __call__(self, head: MeasurementHead, features: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        C = head.measurement_matrix()
        loss = (states @ C.T - head(features)).norm(dim=1).mean()
        if self.weights.weight_sparsity > 0:
            loss = loss + self.weights.weight_sparsity * C.abs().sum()
        if self.weights.weight_observability > 0:
            loss = loss + self.weights.weight_observability * observability_loss(C, sample_speeds(states))
        return loss
