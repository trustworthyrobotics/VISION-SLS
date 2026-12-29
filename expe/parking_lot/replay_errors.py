"""Rollouts of the 4D car with the perception errors of the original images, without rendering any.

The measurement of a state is C x plus an error of the trained network: the one on the stored DINOv2 features of the
nearest calibration state. Takes the options of vision_sls.experiments.sweep, for example

    python expe/parking_lot/replay_errors.py --config expe/configs/paper/parking-lot.yaml --vary index=0,1,2 --output results/replay

The columns of sweep.csv are those of the other sweeps. Rollouts can run in parallel, with --jobs.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from vision_sls.experiments.components import PERCEPTIONS, PerceptionEntry
from vision_sls.experiments.scenarios import PARKING_OFFSET
from vision_sls.experiments.sweep import main
from vision_sls.perception.dino import PARKING_LOT, parking_lot_head

DATA = Path(__file__).resolve().parent / "data"
FEATURES = DATA / "unicycle_10000_512small_03width_background4_075w_3pi4_op097_dino_1536_states_large_val.pt"


def calibration() -> tuple[np.ndarray, torch.Tensor]:
    """States [n, 4] in the planner's coordinates, with speed 0, and the DINOv2 features [n, 1536] of their images."""
    positions, features = torch.load(FEATURES, map_location="cpu")
    states = np.zeros((len(positions), 4))
    states[:, :3] = positions.numpy()
    return states - PARKING_OFFSET, features.float()


def errors(features: torch.Tensor, states: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Of the measurements that the trained network makes from the features, [n, ny]."""
    head = parking_lot_head(DATA.parent, "cpu", DATA.parent / PARKING_LOT)
    with torch.no_grad():
        return head(features).numpy() - (states + PARKING_OFFSET) @ C.T


class ReplayedErrors:
    """A perception that observes the states."""

    def __init__(self, C: np.ndarray):
        states, features = calibration()
        self.C, self.errors, self.tree = C, errors(features, states, C), cKDTree(states[:, :3])

    def measure(self, observations: np.ndarray, noise: np.ndarray) -> np.ndarray:
        poses = observations[:, :3].copy()
        poses[:, 2] = (poses[:, 2] + np.pi) % (2 * np.pi) - np.pi  # an image shows the heading without full turns
        return observations @ self.C.T + self.errors[self.tree.query(poses)[1]]


PERCEPTIONS["replay"] = PerceptionEntry(lambda scenario, model: ReplayedErrors(np.asarray(scenario.model.C)), takes="state",
                                        available=lambda scenario: scenario.assets == "parking_lot")


if __name__ == "__main__":
    raise SystemExit(main(["--simulator", "model", "--perception", "replay", *sys.argv[1:]]))
