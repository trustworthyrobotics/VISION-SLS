"""Losses for learned latent dynamics and reconstructed images."""

import torch
import torch.nn.functional as F


def contrastive_loss(z: torch.Tensor, z_next: torch.Tensor, predicted: torch.Tensor, scale: float = 1.0,
                     uniformity: bool = False) -> torch.Tensor:
    """Contrastive predictive coding: each predicted state should be closer to its next state than to the other states.

    :param z: states of the batch, [n, z_dim]
    :param z_next: the states that follow them
    :param predicted: the states that the model predicts to follow them
    :param scale: of the distance to the next state
    :param uniformity: also spread the predicted states apart
    """
    negative = -_squared_distances(predicted, z)
    negative = negative.masked_fill(torch.eye(len(z), dtype=torch.bool, device=z.device), float("-inf"))  # not z itself
    positive = -((z_next**2).sum(1) - 2 * (z_next * predicted).sum(1) + (predicted**2).sum(1))
    scores = F.log_softmax(torch.cat([negative, scale * positive[:, None]], dim=1), dim=1)
    loss = -scores[:, -1].mean()
    if uniformity:
        loss = loss + (-torch.pdist(predicted).pow(2.0)).exp().mean().log()
    return loss


def _squared_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[n, m], between the rows of a [n, dim] and those of b [m, dim]."""
    return (a**2).sum(1)[:, None] - 2 * a @ b.T + (b**2).sum(1)[None, :]


def reconstruction_loss(reconstructed: torch.Tensor, image: torch.Tensor, background: float = 1.0) -> torch.Tensor:
    """Cross entropy of the pixels, from 0 to 1.

    :param background: weight of the dark pixels, below 1 if the object is small
    """
    weight = (background + (1.0 - background) * image).detach()
    return F.binary_cross_entropy(reconstructed, image, weight=weight)


def state_error(predicted: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    """Mean distance between the rows of [n, dim]: for a model that predicts one step."""
    return (states - predicted).norm(dim=1).mean()


def trajectory_error(predicted: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    """Mean over the trajectories [..., steps, dim] of the norm of all their errors: for a model that predicts several steps."""
    return (predicted - states).reshape(-1, *states.shape[-2:]).norm(dim=(1, 2)).mean()
