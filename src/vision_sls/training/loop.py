"""The training loop: Adam with a learning rate that follows a cosine, down to zero in the last epoch."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

from vision_sls.perception.networks import Network
from vision_sls.training.config import OptimizerSettings, Tracking

Loss = Callable[..., torch.Tensor]  # of the network and the tensors of a batch


@dataclass(frozen=True)
class History:
    """The mean loss of each epoch."""

    train: np.ndarray
    validation: np.ndarray


def make_scheduler(optimizer: torch.optim.Optimizer, settings: OptimizerSettings) -> torch.optim.lr_scheduler.LRScheduler:
    """To be stepped once per epoch: its period is the number of epochs."""
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings.epochs)
    if settings.decay is None:
        return cosine
    steps = torch.optim.lr_scheduler.StepLR(optimizer, settings.decay.epochs, gamma=settings.decay.factor)
    return torch.optim.lr_scheduler.ChainedScheduler([cosine, steps])


class Tracker:
    """Sends the settings, the layers and then the losses to Weights & Biases, if that is enabled. Otherwise does nothing."""

    def __init__(self, tracking: Tracking, network: torch.nn.Module, settings: Mapping[str, Any]):
        self.run: Any = None
        if tracking.enabled:
            import wandb  # only when asked for

            self.run = wandb.init(project=tracking.project, entity=tracking.entity,
                                  config={**settings, "layers": str(network)})

    def __enter__(self) -> "Tracker":
        return self

    def __exit__(self, *error: Any) -> None:
        if self.run is not None:
            self.run.finish()

    def log(self, epoch: int, **losses: float) -> None:
        if self.run is not None:
            self.run.log({name.replace("_", " "): loss for name, loss in losses.items()}, step=epoch)


class BestWeights:
    """Saves the network each time that its loss is the lowest so far."""

    def __init__(self, file: str | Path | None):
        self.file, self.loss = file, np.inf

    def update(self, network: Network, loss: float) -> None:
        if self.file is not None and loss < self.loss:
            network.save(self.file)
            self.loss = loss


def train_network(network: Network, loss: Loss, dataset: Dataset, settings: OptimizerSettings,
                  split: tuple[float, float] = (0.95, 0.05), record: Mapping[str, Any] | None = None) -> History:
    """Train the network, and save the weights with the lowest loss on the training and on the validation data.

    The caller seeds torch: the split of the data depends on it.
    :param loss: loss(network, *batch), a mean over the batch
    :param dataset: of tensors on the device of the network
    :param split: shares of the training and the validation
    :param record: settings that the tracker stores with the losses
    """
    training, validation = random_split(dataset, split)
    if not len(training) or not len(validation):
        raise ValueError(f"{len(training) + len(validation)} samples are too few to split them into {split}")
    batches = DataLoader(training, batch_size=settings.batch_size)
    validation_batch = DataLoader(validation, batch_size=len(validation))
    optimizer = torch.optim.Adam(network.parameters(), settings.lr)
    scheduler = make_scheduler(optimizer, settings)
    best_train, best_validation = BestWeights(settings.save_ckpt_train), BestWeights(settings.save_ckpt_val)
    history = History(np.zeros(settings.epochs), np.zeros(settings.epochs))

    network.train()
    with Tracker(settings.wandb, network, record or {}) as tracker, tqdm(total=settings.epochs, desc="Epoch") as progress:
        for epoch in range(settings.epochs):
            history.train[epoch] = np.mean([optimization_step(optimizer, loss, network, *batch) for batch in batches])
            scheduler.step()
            with torch.no_grad():
                history.validation[epoch] = np.mean([loss(network, *batch).item() for batch in validation_batch])
            losses = {"train_loss": history.train[epoch], "val_loss": history.validation[epoch]}
            best_train.update(network, losses["train_loss"])
            best_validation.update(network, losses["val_loss"])
            tracker.log(epoch, **losses)
            progress.set_postfix(losses)
            progress.update()
    return history


def optimize_input(network: torch.nn.Module, inputs: torch.nn.Parameter, loss: Loss, settings: OptimizerSettings,
                   record: Mapping[str, Any] | None = None) -> np.ndarray:
    """Minimise loss(network, inputs) over the inputs, for the network as it is.

    :return: the loss before each step
    """
    optimizer = torch.optim.Adam([inputs], settings.lr)
    scheduler = make_scheduler(optimizer, settings)
    losses = np.zeros(settings.epochs)
    with Tracker(settings.wandb, network, record or {}) as tracker:
        for epoch in tqdm(range(settings.epochs)):
            losses[epoch] = optimization_step(optimizer, loss, network, inputs)
            scheduler.step()
            tracker.log(epoch, train_loss=losses[epoch])
    return losses


def optimization_step(optimizer: torch.optim.Optimizer, loss: Loss, *arguments: Any) -> float:
    """:return: the loss before the step"""
    value = loss(*arguments)
    optimizer.zero_grad()
    value.backward()
    optimizer.step()
    return value.item()
