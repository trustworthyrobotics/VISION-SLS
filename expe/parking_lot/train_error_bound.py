"""Fit the bound of the car's perception error, as in Table II, and test it on states that were not used for the fit.

    python expe/parking_lot/train_error_bound.py                                 # all columns of Table II, in seconds
    python expe/parking_lot/train_error_bound.py --samples 250 --solver mosek    # the mixed-integer program of the paper; or gurobi, scipy
    python expe/parking_lot/train_error_bound.py --images rendered               # on the images of this computer, see expe/rendering
    python expe/parking_lot/train_error_bound.py --degree 2 4 --coverage 0.95 0.99 --bias-max 0.02   # every combination of the settings

Writes checkpoints/error_bound_<degree>_<coverage>_<bias max>_<samples>.npz, and with --plot a figure of each bound.
verify_perception.py tests one of them on new images.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from vision_sls.dyn.unicycle_of_perception import Unicycle_OF
from vision_sls.experiments.components import LOCAL_NETWORKS
from vision_sls.experiments.scenarios import PARKING_OFFSET
from vision_sls.perception import dino
from vision_sls.perception.fit_bound import SOLVERS, PolynomialBound, fit_bound

HERE = Path(__file__).resolve().parent
FEATURES = HERE / "data/unicycle_10000_512small_03width_background4_075w_3pi4_op097_dino_1536_states_large_val.pt"
RENDERED = HERE.parent / "rendering/data"


def samples(images: str) -> tuple[np.ndarray, np.ndarray]:
    """States [n, 4] in the coordinates of the network, and the largest error of its measurements at each, [n]."""
    if images == "original":
        poses, features = torch.load(FEATURES, map_location="cpu")
        states, checkpoint = np.column_stack([poses.numpy(), np.zeros(len(poses))]), HERE / dino.PARKING_LOT
    else:
        held_out = np.load(RENDERED / "parking-lot_held_out.npz")
        states, features = held_out["states"] + PARKING_OFFSET, torch.from_numpy(held_out["features"])
        checkpoint = LOCAL_NETWORKS / "parking_lot.pt"
    with torch.no_grad():
        measured = dino.parking_lot_head(HERE, "cpu", checkpoint)(features.float()).numpy()
    return states, np.abs(measured - states @ np.asarray(Unicycle_OF().C).T).max(axis=1)


def draw(bound: PolynomialBound, x: np.ndarray, path: Path) -> None:
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots()
    fig.colorbar(ax.scatter(x[:, 0], x[:, 1], c=bound(x), s=4), label="bound of the perception error")
    ax.set(title=f"degree {bound.degree}, constant {bound.theta_bias:.3f}", xlabel="$p_x$ [m]", ylabel="$p_y$ [m]")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, nargs="+", default=[50, 100, 250, 500, 1500, 2500])
    parser.add_argument("--degree", type=int, nargs="+", default=[3])
    parser.add_argument("--coverage", type=float, nargs="+", default=[0.97])
    parser.add_argument("--bias-max", type=float, nargs="+", default=[0.04], help="for the mixed-integer solvers")
    parser.add_argument("--solver", choices=("lp", *SOLVERS), default="lp")
    parser.add_argument("--time-limit", type=float, default=180.0, help="of a mixed-integer solver, in seconds")
    parser.add_argument("--images", choices=("original", "rendered"), default="original")
    parser.add_argument("--seed", type=int, default=0, help="of the choice of the samples")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    states, errors = samples(args.images)
    x, order = states[:, :2], np.random.default_rng(args.seed).permutation(len(states))
    test = order[max(args.samples):]
    if not len(test):
        parser.error(f"only {len(states)} states: none are left for the test")
    (HERE / "checkpoints").mkdir(exist_ok=True)
    for count, degree, coverage, bias_max in product(args.samples, args.degree, args.coverage, args.bias_max):
        fitted = order[:count]
        bound = fit_bound(x[fitted], errors[fitted], degree, coverage, bias_max, solver=args.solver, time_limit=args.time_limit)
        name = HERE / f"checkpoints/error_bound_{degree}_{coverage}_{bias_max}_{count}.npz"
        bound.save(name)
        print(f"{count} samples, degree {degree}, coverage {coverage}, constant up to {bias_max}: "
              f"{100 * bound.coverage(x[test], errors[test]):.1f}% of {len(test)} other states within the bound, mean {bound(x).mean():.3f}")
        if args.plot:
            draw(bound, x, name.with_suffix(".png"))


if __name__ == "__main__":
    main()
