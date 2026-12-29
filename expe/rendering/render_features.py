"""Images of random states, rendered on this computer, as DINOv2 features: the training data of train_head.py.

    python expe/rendering/render_features.py parking-lot --count 9000
    python expe/rendering/render_features.py parking-lot --original   # the 5000 states whose original features are in expe/parking_lot/data
    python expe/rendering/render_features.py parking-lot_edges --count 3000   # along both sides
    python expe/rendering/render_features.py quadrotor --count 24000

Writes data/<scenario>_<part>.npz, 500 images each. An interrupted run goes on where it stopped, and a larger --count adds
images. States and seed do not depend on the count.
"""

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vision_sls.experiments.scenarios import PARKING_OFFSET, SCENARIOS
from vision_sls.simulation.pybullet_scenes import FOREST

DATA = Path(__file__).resolve().parent / "data"
PART, BATCH = 500, 8


def parking_states(generator: np.random.Generator, count: int) -> np.ndarray:
    """Everywhere that the constraints allow, in any heading."""
    states = np.zeros((count, 4))
    states[:, :3] = generator.uniform([-3.4, -2.0, -np.pi], [0.55, 2.0, np.pi], (count, 3))
    return states


def parking_edge_states(generator: np.random.Generator, count: int) -> np.ndarray:
    """Along both long sides of the parking lot, which the original images (|y| <= 1.69) leave out."""
    states = np.zeros((count, 4))
    states[:, :3] = generator.uniform([-3.4, 1.55, -0.75 * np.pi], [0.55, 2.05, 0.75 * np.pi], (count, 3))
    states[:, 1] *= generator.choice([-1.0, 1.0], count)
    return states


def quadrotor_states(generator: np.random.Generator, count: int) -> np.ndarray:
    """Around the 15 starts and goals of Table I and the paths between them, outside the trees."""
    states = np.zeros((0, 10))
    while len(states) < count:
        draw = np.zeros((count, 10))
        draw[:, [0, 1, 2, 6, 7]] = generator.uniform([-2.0, 0.1, -0.1, -0.25, -0.25], [1.9, 3.8, 1.9, 0.25, 0.25], (count, 5))
        free = np.ones(count, bool)
        for radius, _, center, _ in FOREST:
            free &= np.hypot(draw[:, 0] - center[0], draw[:, 1] - center[1]) > radius + 0.03
        states = np.concatenate([states, draw[free]])
    return states[:count]


def original_parking_lot() -> tuple[np.ndarray, np.ndarray]:
    """States, in the planner's coordinates, and features of the original images that the bound of the paper was fitted to."""
    assets = Path(__file__).resolve().parents[1] / "parking_lot/data"
    poses, features = torch.load(assets / "unicycle_10000_512small_03width_background4_075w_3pi4_op097_dino_1536_states_large_val.pt",
                                 map_location="cpu")
    return np.column_stack([poses.numpy(), np.zeros(len(poses))]).astype(float) - PARKING_OFFSET, features.numpy()


STATES = {"parking-lot": parking_states, "parking-lot_edges": parking_edge_states, "quadrotor": quadrotor_states}


def load(scenario: str) -> tuple[np.ndarray, np.ndarray]:
    """States in the planner's coordinates and features of all parts."""
    parts = [np.load(file) for file in sorted(DATA.glob(f"{scenario}_[0-9]*.npz"))]
    if not parts:
        raise FileNotFoundError(f"no images of {scenario}: run render_features.py {scenario}")
    return np.concatenate([part["states"] for part in parts]), np.concatenate([part["features"] for part in parts])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", choices=STATES)
    parser.add_argument("--count", type=int, default=9000)
    parser.add_argument("--original", action="store_true", help="the states of the original images instead, for the parking lot")
    args = parser.parse_args()
    if args.original and args.scenario != "parking-lot":
        parser.error("only the parking lot has original images")
    original = original_parking_lot()[0] if args.original else None
    name, count = args.scenario, args.count
    if original is not None:
        name, count = "parking-lot_original", len(original)
    DATA.mkdir(exist_ok=True)
    files = [DATA / f"{name}_{part:03d}.npz" for part in range(-(-count // PART))]
    missing = [part for part, file in enumerate(files) if not file.exists()]
    if not missing:
        return
    scenario: Any = SCENARIOS[args.scenario.removesuffix("_edges")](0)
    assets = Path(__file__).resolve().parents[1] / scenario.assets
    camera, dino = scenario.camera.make(assets), scenario.network(assets, scenario.model)
    for part in missing:
        start = time.perf_counter()
        states = STATES[args.scenario](np.random.default_rng([0, part]), PART) if original is None else original[part * PART:][:PART]
        features = []
        for first in range(0, len(states), BATCH):
            images = np.array([camera(state) for state in states[first:first + BATCH]])
            features.append(dino.features(torch.from_numpy(images).to(dino.device)).numpy())
        partial = files[part].with_name("partial.npz")
        np.savez(partial, states=states, features=np.concatenate(features))
        partial.rename(files[part])
        print(f"{name}: part {part + 1} of {len(files)}, {time.perf_counter() - start:.0f} s", flush=True)
    camera.close()


if __name__ == "__main__":
    main()
