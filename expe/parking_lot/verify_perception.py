"""Test a bound of the car's perception error on images of random states, rendered now: the coverage of Table II.

    python expe/parking_lot/verify_perception.py                                                   # the bound of the planner
    python expe/parking_lot/verify_perception.py --bound expe/parking_lot/checkpoints/error_bound_3_0.97_0.04_250.npz   # one of train_error_bound.py
    python expe/parking_lot/verify_perception.py --perception dino-local                           # the network of expe/rendering

Opens a PyBullet window. The network of the paper needs images like the original ones: see check_rendering.py.
"""

import argparse
from pathlib import Path

import numpy as np

from vision_sls.experiments.components import LOCAL_NETWORKS
from vision_sls.experiments.scenarios import PARKING_OFFSET, parking_camera, parking_lot, parking_network
from vision_sls.perception.fit_bound import PolynomialBound

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bound", type=Path)
    parser.add_argument("--perception", choices=("dino", "dino-local"), default="dino")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true", help="print the states outside the bound")
    args = parser.parse_args()
    model = parking_lot().model
    generator = np.random.default_rng(args.seed)
    states = np.zeros((args.count, 4))
    states[:, :3] = generator.uniform([0, -1.5, -0.75 * np.pi], [3, 1.5, 0.75 * np.pi], (args.count, 3))
    states -= PARKING_OFFSET
    if args.bound:
        saved = np.load(args.bound)
        polynomial = PolynomialBound(saved["theta_poly"], float(saved["theta_bias"][0]), int(saved["degree"]), int(saved["nx"]))
        bound = polynomial((states + PARKING_OFFSET)[:, :2])
    else:
        bound = np.asarray(model.get_disturbance(states.T))
    camera = parking_camera(HERE)
    network = parking_network(HERE, model, LOCAL_NETWORKS / "parking_lot.pt" if args.perception == "dino-local" else None)
    network.batch_size = 8
    measured = np.concatenate([network.measure([camera(state) for state in states[first:first + 8]], np.zeros(0))
                               for first in range(0, args.count, 8)])
    camera.close()
    error = np.abs(measured - states @ np.asarray(model.C).T).max(axis=1)
    if args.verbose:
        for state, size, limit in zip(states, error, bound, strict=True):
            if size > limit:
                print(f"x = {state[0]:.2f}, y = {state[1]:.2f}, heading = {state[2]:.2f}: error {size:.3f}, bound {limit:.3f}")
    print(f"{100 * np.mean(error <= bound):.1f}% of {args.count} states within the bound, median error {np.median(error):.3f}")


if __name__ == "__main__":
    main()
