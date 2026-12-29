"""Train the perception network of the TurtleBot on the DINOv2 features of its images, and its measurement matrix C with it.

    python expe/hardware/train_observability.py
    python expe/hardware/train_observability.py --config expe/hardware/config/learn_model.yaml --epochs 200

The settings are explained in the configuration file, whose files are relative to this folder. The weights with the lowest
loss on the training data and on the validation data are saved, not those of the last epoch.
"""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from vision_sls.perception.networks import MeasurementHead
from vision_sls.training.config import TrainingConfig
from vision_sls.training.datasets import feature_dataset
from vision_sls.training.loop import History, train_network
from vision_sls.training.observability import MeasurementLoss

HERE = Path(__file__).resolve().parent


def in_folder(file: str | None) -> str | None:
    return None if file is None else str(HERE / file)


def train(config: TrainingConfig) -> History:
    torch.manual_seed(config.seed)
    device, settings = config.torch_device(), config.train
    data = feature_dataset(HERE / config.dataset.load_filename, states=config.model.x_dim)
    data = TensorDataset(*(tensor.to(device) for tensor in data.tensors))
    head = MeasurementHead(config.model, "turtlebot").to(device)
    if settings.warm_start and settings.load_ckpt is not None:
        head.load(HERE / settings.load_ckpt, device)
    settings = replace(settings, save_ckpt_train=in_folder(settings.save_ckpt_train),
                       save_ckpt_val=in_folder(settings.save_ckpt_val))
    return train_network(head, MeasurementLoss(config.losses), data, settings, config.dataset.split, config.to_dict())


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "config/learn_model.yaml")
    parser.add_argument("--epochs", type=int, help="instead of those of the configuration")
    args = parser.parse_args(argv)
    config = TrainingConfig.load(args.config)
    if args.epochs is not None:
        config = replace(config, train=replace(config.train, epochs=args.epochs))
    history = train(config)
    print(f"lowest loss: {history.train.min():.4f} on the training data, {history.validation.min():.4f} on the validation data")
    print(f"weights: {config.train.save_ckpt_train}, {config.train.save_ckpt_val}")


if __name__ == "__main__":
    main()
