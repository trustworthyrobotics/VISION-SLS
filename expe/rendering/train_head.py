"""Adapt the perception network of an experiment to the images of this computer, from render_features.py.

    python expe/rendering/train_head.py parking-lot
    python expe/rendering/train_head.py quadrotor

The rendered images may differ between GPUs, and the networks of the paper were trained on those of an NVIDIA GPU on Linux.
This continues their training on images of this computer, with the measurement matrix C as it is.

- Parking lot: on the original features and on images of both sides rendered here. If the 5000 original states were rendered
  here as well (render_features.py parking-lot --original), for a GPU that draws differently, a linear map from those features
  to the original ones comes first. The noise bound and the plans stay as they are.
- Quadrotor: without original features, on images rendered here. Its noise bound is then fitted again, to the errors at
  states that were not used for training: the plans change with it.

The last lines tell how many errors keep to the bound of the planner, at states that were used for neither. Writes
checkpoints/, which the experiments use with --perception dino-local, and for the quadrotor with --noise-bound as well:

    python -m vision_sls.experiments quadrotor --perception dino-local --noise-bound expe/rendering/checkpoints/quad_perception_bound.npz
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from render_features import DATA, load, original_parking_lot

from vision_sls.experiments.scenarios import PARKING_OFFSET, SCENARIOS
from vision_sls.perception import dino
from vision_sls.perception.bounds import QuadrotorNoiseBound
from vision_sls.perception.fit_bound import fit_bound

CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"


def errors(head: torch.nn.Module, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return (head(features) - targets).abs()


def correct(head: Any, matrix: torch.Tensor, shift: torch.Tensor) -> None:
    """Make head(features) what head(features + features @ matrix + shift) was, by changing its first layer only."""
    first = head.net[0]
    with torch.no_grad():
        first.bias += first.weight @ shift.to(first.weight)
        first.weight += first.weight @ matrix.T.to(first.weight)


def ridge(rendered: torch.Tensor, original: torch.Tensor, weight: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The matrix and shift of least squares from the rendered to the original features [n, nz]."""
    x, difference = rendered.double(), (original - rendered).double()
    mean, shift = x.mean(0), difference.mean(0)
    x = x - mean
    matrix = torch.linalg.solve(x.T @ x + weight * torch.eye(x.shape[1], dtype=x.dtype), x.T @ (difference - shift))
    return matrix, shift - mean @ matrix


def align(head: torch.nn.Module, rendered: torch.Tensor, original: torch.Tensor, targets: torch.Tensor) -> None:
    """Correct with ridge regression; its weight is the best one for the measurements on a tenth of the images."""
    import copy

    training = len(rendered) - len(rendered) // 10
    scores = {}
    for weight in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        trial = copy.deepcopy(head)
        correct(trial, *ridge(rendered[:training], original[:training], weight))
        scores[weight] = errors(trial, rendered[training:], targets[training:]).amax(1).quantile(0.9).item()
    print("90% quantile of the error by ridge weight:", {weight: round(score, 4) for weight, score in scores.items()})
    correct(head, *ridge(rendered, original, min(scores, key=scores.__getitem__)))


def fine_tune(head: Any, features: torch.Tensor, targets: torch.Tensor, epochs: int, rate: float, batch: int = 128) -> None:
    """Continue the training of all layers with a small learning rate, for C as it is."""
    head.requires_grad_(False)
    layers = list(head.net.parameters())
    for layer in layers:
        layer.requires_grad_(True)
    optimizer = torch.optim.AdamW(layers, lr=rate, weight_decay=1e-2)
    steps = epochs * -(-len(features) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=rate, total_steps=steps, pct_start=0.1)
    for _ in range(epochs):
        for index in torch.randperm(len(features)).split(batch):
            loss = torch.nn.functional.smooth_l1_loss(head(features[index]), targets[index], beta=0.02)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()


def fit_quadrotor_bound(states: np.ndarray, error: np.ndarray, coverage: float, degree: int) -> dict[str, np.ndarray]:
    """One bound per measurement, in the position and the two tilt angles, as QuadrotorNoiseBound reads them.

    Each is nowhere below the median error, so that the planner finds no state without noise between the samples.
    :param states: [n, 10]
    :param error: size of the errors, [n, ny]
    :return: theta_poly [126, ny] and theta_bias [ny]
    """
    bounds = [fit_bound(states[:, [0, 1, 2, 6, 7]], one, degree, coverage, floor=float(np.median(one))).raised(4) for one in error.T]
    return {"theta_poly": np.stack([bound.theta_poly for bound in bounds], axis=1),
            "theta_bias": np.array([bound.theta_bias for bound in bounds])}


def report(name: str, error: np.ndarray, bound: np.ndarray) -> None:
    """error: [n, ny]; bound: [n] for all measurements, or [n, ny]"""
    bound = bound.reshape(len(error), -1)
    print(f"{name}: median error {np.median(error.max(1)):.3f}, 95% below {np.quantile(error.max(1), 0.95):.3f}, "
          f"{100 * np.mean((error <= bound).all(1)):.1f}% of {len(error)} within the bound (median {np.median(bound):.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", choices=("parking-lot", "quadrotor"))
    parser.add_argument("--epochs", type=int, help="default: 40 for the parking lot, 150 for the quadrotor")
    parser.add_argument("--rate", type=float, help="learning rate, default: 3e-5 for the parking lot, 3e-4 for the quadrotor")
    parser.add_argument("--coverage", type=float, default=0.97, help="share of the errors within the quadrotor's new bound")
    parser.add_argument("--degree", type=int, default=2, help="of the quadrotor's new bound, up to 4")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    scenario: Any = SCENARIOS[args.scenario](0)
    C, assets = np.asarray(scenario.model.C), Path(__file__).resolve().parents[1] / scenario.assets
    states, features = load(args.scenario)
    if args.scenario == "parking-lot":
        device = "cpu"
        original_states, original = original_parking_lot()
        edge_states, edges = load("parking-lot_edges")
        inside = (np.abs(states) <= np.abs(original_states).max(axis=0)).all(axis=1)  # the region of the original images
        states, features = states[inside], features[inside]
        head, bias = dino.parking_lot_head(assets, device, assets / dino.PARKING_LOT), PARKING_OFFSET
        test = np.ones(len(states), bool)
        kept = np.arange(len(edges)) < int(0.85 * len(edges))
        sets = {"": (states, features), " at the sides": (edge_states[~kept], edges[~kept])}
    else:
        device = dino.default_device()
        head, bias = dino.quadrotor_head(assets, device, assets / dino.QUADROTOR), np.zeros(C.shape[1])
        test = np.arange(len(states)) >= int(0.85 * len(states))
        sets = {"": (states[test], features[test])}

    def data(states: np.ndarray, features: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.tensor(features, dtype=torch.float32, device=device),
                torch.tensor((states + bias) @ C.T, dtype=torch.float32, device=device))

    def test_all(name: str) -> None:
        for where, (unseen, images) in sets.items():
            bound = np.asarray(scenario.model.get_disturbance(unseen.T)).T
            report(name + where, errors(head, *data(unseen, images)).cpu().numpy(), bound)

    test_all("network of the paper")
    if args.scenario == "parking-lot":
        if list(DATA.glob("parking-lot_original_[0-9]*.npz")):
            rendered = load("parking-lot_original")[1]
            pairs = len(rendered)
            x, y = data(original_states[:pairs], rendered)
            align(head, x, torch.from_numpy(original[:pairs]), y)
            test_all("with the linear map")
        else:
            x, y = data(original_states, original)
        side_x, side_y = data(edge_states[kept], edges[kept])
        fine_tune(head, torch.cat([x, side_x]), torch.cat([y, side_y]), args.epochs or 40, args.rate or 3e-5)
        test_all("trained at the sides")
    else:
        fine_tune(head, *data(states[~test], features[~test]), args.epochs or 150, args.rate or 3e-4)
        test_all("trained on these images")
    CHECKPOINTS.mkdir(exist_ok=True)
    np.savez(DATA / f"{args.scenario}_held_out.npz", states=states[test], features=features[test])  # for the bounds
    torch.save(head.state_dict(), CHECKPOINTS / f"{scenario.assets}.pt")
    if args.scenario == "quadrotor":
        allowed = states[test & (states[:, 2] >= 0)], features[test & (states[:, 2] >= 0)]  # above the ground, as the plans
        error = errors(head, *data(*allowed)).cpu().numpy()
        unseen = np.arange(len(error)) % 3 == 2  # a third tests the bound
        path = CHECKPOINTS / f"{scenario.assets}_bound.npz"
        np.savez(path, **fit_quadrotor_bound(allowed[0][~unseen], error[~unseen], args.coverage, args.degree))
        report("with the bound fitted here", error[unseen], np.asarray(QuadrotorNoiseBound(path)(allowed[0][unseen].T)).T)
        print(f"plan with it: --perception dino-local --noise-bound {path}")


if __name__ == "__main__":
    main()
