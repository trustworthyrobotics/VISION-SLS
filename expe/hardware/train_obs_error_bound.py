"""Fit the bound of the TurtleBot's perception error, for every combination of the settings.

    python expe/hardware/train_obs_error_bound.py                      # with linear programs, in seconds
    python expe/hardware/train_obs_error_bound.py --solver mosek       # the mixed-integer program: mosek, gurobi or scipy
    python expe/hardware/train_obs_error_bound.py --degree 2 4 6 --coverage 0.9 0.99 --bias-max 0.02 --plot

The network was trained on most of these images, so the errors on new ones are larger. The hardware plan does not use this
bound: its noise is constant. Writes checkpoints/turtlebot_error_bound<degree>_<coverage>_<bias max>.npz
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
import yaml

from vision_sls.perception.fit_bound import SOLVERS, PolynomialBound, fit_bound
from vision_sls.perception.networks import HeadSettings, MeasurementHead
from vision_sls.training.datasets import load_tensors

HERE = Path(__file__).resolve().parent


def measurement_errors() -> tuple[np.ndarray, np.ndarray]:
    """Poses [n, 3] and the errors of the three measurements at each, [n, 3]."""
    settings = yaml.safe_load((HERE / "config/learn_model_error_observability.yaml").read_text())
    poses, features = load_tensors(HERE / settings["dataset"]["load_filename"])
    head = MeasurementHead(HeadSettings.select(settings["model"])).load(HERE / settings["train"]["load_ckpt"])
    with torch.no_grad():
        return poses.numpy(), (head(features.float()) - poses.float() @ head.measurement_matrix().T).abs().numpy()


def draw(bound: PolynomialBound, poses: np.ndarray, path: Path) -> None:
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots()
    fig.colorbar(ax.scatter(poses[:, 0], poses[:, 1], c=bound(poses)), label="bound of the perception error")
    ax.set(title=f"degree {bound.degree}, constant {bound.theta_bias:.3f}", xlabel="$p_x$ [m]", ylabel="$p_y$ [m]")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--degree", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--coverage", type=float, nargs="+", default=[0.9, 0.95, 0.97])
    parser.add_argument("--bias-max", type=float, nargs="+", help="for the mixed-integer solvers, default: 0.02 0.04 0.06 0.08")
    parser.add_argument("--solver", choices=("lp", *SOLVERS), default="lp")
    parser.add_argument("--time-limit", type=float, default=120.0, help="of a mixed-integer solver, in seconds")
    parser.add_argument("--seed", type=int, default=0, help="of the choice of the samples")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    biases = args.bias_max or ([0.06] if args.solver == "lp" else [0.02, 0.04, 0.06, 0.08])
    poses, each = measurement_errors()
    print("errors above 0.05, per measurement:", (each > 0.05).sum(axis=0), "of", len(each))
    errors, order = each.max(axis=1), np.random.default_rng(args.seed).permutation(len(each))
    fitted, test = order[:args.samples], order[args.samples:]
    for degree, coverage, bias_max in product(args.degree, args.coverage, biases):
        settings = f"degree {degree}, coverage {coverage}, constant up to {bias_max}"
        try:
            bound = fit_bound(poses[fitted], errors[fitted], degree, coverage, bias_max, solver=args.solver, time_limit=args.time_limit)
        except RuntimeError as error:
            print(f"{settings}: {error}")
            continue
        path = HERE / f"checkpoints/turtlebot_error_bound{degree}_{coverage}_{bias_max}.npz"
        bound.save(path)
        print(f"{settings}: {100 * bound.coverage(poses[test], errors[test]):.1f}% of {len(test)} other poses within the bound, "
              f"mean {bound(poses).mean():.3f}")
        if args.plot:
            draw(bound, poses, path.with_suffix(".png"))


if __name__ == "__main__":
    main()
