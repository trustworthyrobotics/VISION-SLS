"""Images of the parking lot with the distance to the nearest obstacle, to train the network of the learned CBF:
python expe/learned_cbf/generate_cbf_data.py [--chunks 100] [--jobs 3], opens a PyBullet window per job.

Only the car changes between images, so each is stored as the patch around the car and one background for all: the full
images can be put together again exactly, from 1 GB instead of 80 GB.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from vision_sls.experiments.components import camera
from vision_sls.experiments.scenarios import parking_lot

CHUNK = 1024  # images per file
PATCH = 96  # pixels
LOW, HIGH = np.array([-3.0, -2.0, -np.pi * 3 / 4, 0.0]), np.array([0.0, 2.0, np.pi * 3 / 4, 0.0])  # in the planner's frame


def obstacle_distance(positions: np.ndarray, obstacles) -> np.ndarray:
    """From each position [n, 2] to the nearest obstacle, negative inside."""
    return np.min([np.linalg.norm(positions - center, axis=1) - radius for center, radius in obstacles], axis=0)


def crop(image: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The patch that has every pixel that differs from the background, and its first row and column."""
    changed = (image != background).any(axis=2)
    corner = np.zeros(2, dtype=np.int16)
    for axis in range(2):
        lines = np.flatnonzero(changed.any(axis=1 - axis))
        if lines.size:
            if np.ptp(lines) >= PATCH:
                raise ValueError(f"the images differ over {np.ptp(lines) + 1} pixels, more than a patch")
            corner[axis] = min(lines[0], image.shape[axis] - PATCH)
    row, column = corner
    return image[row : row + PATCH, column : column + PATCH], corner


def generate(chunks: list[int], folder: Path) -> None:
    """Each chunk has a seed of its own, so that the data do not depend on the number of jobs."""
    scenario = parking_lot()
    view = camera(scenario)
    background = view(np.array([100.0, 0.0, 0.0, 0.0]))  # the car is out of sight
    for chunk in chunks:
        states = np.random.default_rng(chunk).uniform(LOW, HIGH, (CHUNK, len(LOW)))
        patches, corners = zip(*(crop(view(state), background) for state in states), strict=True)
        unfinished = folder / f"unfinished_{chunk:06d}.npz"
        np.savez_compressed(unfinished, patches=np.array(patches), corners=np.array(corners), background=background,
                            states=states, distances=obstacle_distance(states[:, :2], scenario.obstacles))
        unfinished.rename(folder / f"chunk_{chunk:06d}.npz")
        print(f"chunk {chunk}", flush=True)
    view.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, default=100, help=f"files of {CHUNK} images, keeps those that exist")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data/images")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    missing = [chunk for chunk in range(args.chunks) if not (args.output / f"chunk_{chunk:06d}.npz").exists()]
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        list(pool.map(generate, [missing[job :: args.jobs] for job in range(args.jobs)], [args.output] * args.jobs))
