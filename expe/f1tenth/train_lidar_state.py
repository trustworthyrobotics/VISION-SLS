"""Train the network that estimates the F1/10 car's state from LiDAR scans, for the baseline robust-cbf, then compare its
error with the margin of the controller: python expe/f1tenth/train_lidar_state.py. Takes two minutes.

It covers the first hallway. The LiDAR sees its end from 5 m only, so farther away the position along the hallway is a
guess: it counts little in the training, and the controller only uses it to know when it arrives.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from vision_sls.perception.lidar import NOISE, LidarNetwork, LidarPerception
from vision_sls.simulation.hallway import HallwayLidar

WEIGHTS = (1.0, 0.02, 1.0)  # of the errors of the states: across [m], along [m], heading [rad]


def draw(count: int, random: np.random.Generator) -> np.ndarray:
    """States [count, 3], up to 3 cm from the walls, with headings up to 1 rad to the side."""
    return np.column_stack([random.uniform(-0.72, 0.72, count), random.uniform(-8.4, 9.4, count),
                            random.uniform(np.pi / 2 - 1, np.pi / 2 + 1, count)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data/lidar_state_network.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--states", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    random, lidar = np.random.default_rng(args.seed), HallwayLidar()

    states = draw(args.states, random)
    scans, targets = torch.from_numpy(lidar.scan(states)).float(), torch.from_numpy(states).float()
    network, weights = LidarNetwork(), torch.tensor(WEIGHTS)
    optimizer = torch.optim.Adam(network.parameters(), args.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * int(np.ceil(args.states / args.batch_size)))
    for epoch in range(1, args.epochs + 1):
        losses = []
        for chosen in torch.randperm(args.states).split(args.batch_size):
            noisy = scans[chosen] - NOISE * torch.log1p(-torch.rand_like(scans[chosen]))  # exponential
            loss = ((network(noisy) - targets[chosen]) * weights).square().sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        print(f"epoch {epoch}: loss {np.mean(losses):.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(network.eval().state_dict(), args.output)

    states = draw(12_500, random)
    error = LidarPerception(network).measure(lidar.scan(states), np.zeros_like(states)) - states
    error = np.linalg.norm(error[:, [0, 2]], axis=1)
    print("error across the hallway and of the heading: "
          + ", ".join(f"{share:.0%} below {np.quantile(error, share):.3f}" for share in (0.75, 0.99)))


if __name__ == "__main__":
    main()
