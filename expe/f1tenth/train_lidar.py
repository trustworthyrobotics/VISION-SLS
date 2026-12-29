"""Train the network that measures the F1/10 car's state from LiDAR scans, then compare its error with the noise bound of
the plan: python expe/f1tenth/train_lidar.py, see docs/reproduce.md. Takes a few minutes.

After the training of the original code, on the same grid of states, in 20 epochs instead of 100. C is that of the planner's model, not learned again;
each epoch draws new noise for the scans, where the original draws it 100 times beforehand.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from vision_sls.dyn.f1tenth_of import F1Tenth_OF
from vision_sls.perception.lidar import NOISE, LidarNetwork
from vision_sls.simulation.hallway import HallwayLidar


def grid(shift: float = 0.0) -> np.ndarray:
    """States [n, 3] over the hallway: 0.15 m from the walls, headings up to 1 rad to the side.

    :param shift: 1 for the states between, to validate: 0.07 m across and 0.08 m along the hallway
    """
    across = -0.6 + 0.15 * np.arange(8) + 0.07 * shift
    ahead = (1.6 + np.arange(17)[:, None] + 0.1666 * np.arange(6)).ravel() + 0.08 * shift  # m from the end of the hallway
    headings = np.pi / 2 - 1.0 + 0.4 * np.arange(5)
    return np.stack(np.meshgrid(across, 10.0 - ahead, headings, indexing="ij"), axis=-1).reshape(-1, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data/lidar_network.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--draws", type=int, default=100, help="noisy scans of each state per epoch")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    model, lidar = F1Tenth_OF(), HallwayLidar()

    def tensors(states):
        return torch.from_numpy(lidar.scan(states)).float(), torch.from_numpy(states @ model.C.T).float()

    def noisy(scans):
        return scans - NOISE * torch.log1p(-torch.rand_like(scans))  # exponential

    scans, targets = tensors(grid())
    network = LidarNetwork()
    optimizer = torch.optim.Adam(network.parameters(), args.learning_rate)
    steps = args.epochs * int(np.ceil(len(scans) * args.draws / args.batch_size))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for epoch in range(1, args.epochs + 1):
        losses = []
        for chosen in torch.randperm(len(scans) * args.draws).split(args.batch_size):
            state = chosen % len(scans)
            loss = (network(noisy(scans[state])) - targets[state]).norm(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        print(f"epoch {epoch}: mean error {np.mean(losses):.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(network.eval().state_dict(), args.output)

    scans, targets = tensors(grid(shift=1.0))
    with torch.no_grad():
        errors = torch.cat([(network(noisy(scans)) - targets).norm(dim=1) for _ in range(args.draws)])
    bound = model.F[0, 0]
    print(f"between these states: mean error {errors.mean():.4f}, 99% below {errors.quantile(0.99):.4f}, "
          f"largest {errors.max():.4f}; {(errors <= bound).double().mean():.3%} within the bound {bound} of the plan")


if __name__ == "__main__":
    main()
