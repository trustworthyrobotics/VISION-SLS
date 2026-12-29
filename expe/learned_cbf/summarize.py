"""Success and violation rates of a sweep over the starts, by the definitions of the first version of the code and by
those of the other experiments: python expe/learned_cbf/summarize.py <folder of the sweep>, see docs/reproduce.md."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from vision_sls.control.cbf import at_goal
from vision_sls.experiments import ExperimentConfig
from vision_sls.experiments.scenarios import make_scenario

# success and collisions of each start, noted in the first version of the code
ORIGINAL = ((0.78, 0.2), (0.8, 0.2), (0.92, 0.08), (0.76, 0.24), (0.44, 0.56), (0.44, 0.5), (0.46, 0.54), (0.7, 0.28),
            (0.9, 0.06), (0, 0.06), (0.82, 0), (0, 0.72), (0, 0.9), (0.48, 0.48), (1, 0))


def original_outcomes(states, scenario):
    """The original stops a run at a collision or at the goal. Success: it stops in the goal region; violation: at a collision.

    :param states: [rollouts, nx, N + 1]
    """
    positions = np.moveaxis(states[:, :2], 1, 2)
    distance = np.min([np.linalg.norm(positions - center, axis=2) - radius for center, radius in scenario.obstacles], axis=0)
    N = states.shape[2] - 1
    arrived = np.stack([at_goal(states[:, :, t], scenario.xG) for t in range(N)], axis=1)
    collided = distance < 0
    arrival = np.where(arrived.any(1), arrived.argmax(1), N)
    collision = np.where(collided.any(1), collided.argmax(1), N + 1)
    last = positions[np.arange(len(states)), np.minimum(arrival, collision)]
    nx, m = scenario.model.nx, scenario.model
    inside = ((last <= m.gf[:2]) & (last >= -m.gf[nx : nx + 2])).all(1)
    return inside, collision <= arrival


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    results = {}
    with (folder / "sweep.csv").open() as file:
        for row in csv.DictReader(file):
            record = json.loads((folder / "data" / f"{row['rollouts']}.json").read_text())
            config = ExperimentConfig(**record["config"])
            with np.load(folder / "data" / f"{row['rollouts']}.npz") as rollouts:
                success, violation = original_outcomes(rollouts["rollout_states"], make_scenario(config))
            results[config.index] = (success.mean(), violation.mean(), record["success_rate"], record["violation_rate"])
    print("start | original definitions: success, collision | noted there | our definitions: success, violation")
    for index, (success, collision, *ours) in sorted(results.items()):
        print(f"{index:5} | {success:7.1%} {collision:7.1%} | " + " ".join(f"{rate:7.1%}" for rate in ORIGINAL[index])
              + " | " + " ".join(f"{rate:7.1%}" for rate in ours))
    means = np.mean(list(results.values()), axis=0)
    noted = np.mean([ORIGINAL[index] for index in results], axis=0)
    print(" mean | " + " | ".join(" ".join(f"{rate:7.1%}" for rate in rates) for rates in (means[:2], noted, means[2:])))


if __name__ == "__main__":
    main()
