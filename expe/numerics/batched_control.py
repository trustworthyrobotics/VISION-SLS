"""How the time of the controller grows with the number of environments, in NumPy and in PyTorch on the CPU and the GPU.

    python expe/numerics/batched_control.py [quadrotor] [--batches 1 10 100 1000 10000 100000] [--output .]

Writes data/batched_control.csv and prints the time of one step, all environments together, averaged over the horizon: the
later steps take more, as they remember more measurements. The measurements are drawn beforehand on the device of the
controller, so the times have neither the simulator nor copies between CPU and GPU. Close other programs first.
"""

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vision_sls.control import SLSPolicy
from vision_sls.control.torch_sls import TorchSLSPolicy, default_device
from vision_sls.experiments import ExperimentConfig
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.interfaces import Plan

REPEATS = 5  # of the horizon; the median counts


def wait(policy: Any) -> None:
    """A GPU works in the background. Reading a number back waits for it; otherwise only starting the work is timed."""
    float(policy.innovation[0, -1])


def seconds_per_step(policy: Any, measurements: Any) -> float:
    count, N, times = len(measurements), measurements.shape[1], []
    for _ in range(REPEATS + 1):
        policy.reset(np.arange(count))
        wait(policy)
        start = time.perf_counter()
        for t in range(N):
            policy.act({"measurement": measurements[:, t]})
        wait(policy)
        times.append(time.perf_counter() - start)
    return float(np.median(times[1:])) / N  # the first one also sets up the GPU


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", nargs="?", default="quadrotor")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 10, 100, 1_000, 10_000, 100_000])
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()

    config = ExperimentConfig(args.experiment, solver={"parallel": True, "verbose": False})
    scenario = make_scenario(config)
    found = scenario.make_solver(config).solve(scenario.x0, scenario.xG, scenario.obstacles)
    plan = Plan(found.primal_x, found.primal_u, *(found[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy")))
    C, rng = scenario.model.C, np.random.default_rng(0)

    rows = []
    for count in args.batches:
        expected = SLSPolicy(plan, C, 1).expected
        measurements = expected + 0.01 * rng.standard_normal((count, *expected.shape))
        row = {"environments": count, "numpy [ms]": 1e3 * seconds_per_step(SLSPolicy(plan, C, count), measurements)}
        for device in dict.fromkeys(["cpu", default_device()]):
            policy = TorchSLSPolicy(plan, C, count, device=device)
            on_device = torch.as_tensor(measurements, dtype=policy.dtype, device=device)
            precision = str(policy.dtype).removeprefix("torch.")
            row[f"torch {device} {precision} [ms]"] = 1e3 * seconds_per_step(policy, on_device)
        rows.append(row)
    path = args.output / "data" / "batched_control.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for key in rows[0]:
        print(f"{key:26}", *(f"{row[key]:>9.3g}" for row in rows))


if __name__ == "__main__":
    main()
