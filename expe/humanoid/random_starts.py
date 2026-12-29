"""Simulate a stored humanoid plan from random starts near its own, with its feedback and without. Takes a minute.

    python expe/humanoid/random_starts.py --results results/humanoid [--variant nonrobust] [--starts 15] [--radius 0.05]

Table I averages over 15 random starts, of which one is in the repository. Planning each takes hours, so the plan stays the same:
its feedback corrects the deviation. Without feedback, the planned inputs are applied whatever is measured. The planned
start is 0.007 from the limit of the quaternion's q_z, so some of the drawn starts are outside it: these are drawn again.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from vision_sls.evaluation import Evaluator, unit
from vision_sls.experiments import ExperimentConfig, components
from vision_sls.experiments.runner import CONFIGS, check_plan
from vision_sls.experiments.scenarios import DISTURBANCES, make_scenario
from vision_sls.interfaces import Plan


def draw_starts(planned: np.ndarray, lowest: np.ndarray, highest: np.ndarray, count: int, radius: float, seed: int
                ) -> np.ndarray:
    """In random directions from the planned start, at this distance and within the limits: [count, nx]."""
    random, starts = np.random.default_rng(seed), []
    while len(starts) < count:
        start = planned + radius * unit(random.normal(size=len(planned)))
        if ((start >= lowest) & (start <= highest)).all():
            starts.append(start)
    return np.array(starts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="ours", choices=("ours", "CE", "nonrobust"))
    parser.add_argument("--rollouts", type=int, default=50, help="of each start")
    parser.add_argument("--starts", type=int, default=15)
    parser.add_argument("--radius", type=float, default=0.05, help="distance from the planned start, over all 59 states")
    parser.add_argument("--disturbance", default="uniform", choices=DISTURBANCES)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--results", type=Path, default=Path("."), metavar="FOLDER",
                        help="the --output of the plan, where the rates go too; default: this folder")
    parser.add_argument("--plan", type=Path, help="default: that of the variant, in the folder of the results")
    args = parser.parse_args()

    base = ExperimentConfig.load(CONFIGS / "humanoid.yaml")
    config = ExperimentConfig("humanoid", args.variant, seed=args.seed, rollouts=args.rollouts, solver=base.solver,
                              disturbance=args.disturbance)
    scenario = make_scenario(config)
    path = args.plan or args.results / "data" / f"{scenario.file_names(config)[0]}.npz"
    check_plan(path, config)
    plan = Plan.load(path)
    policy, simulator, perception = components.build(scenario, config, plan)
    evaluator = Evaluator(scenario.model, components.disturbance(scenario, config), scenario.obstacles, scenario.position_dims)

    m = scenario.model
    starts = draw_starts(plan.nominal_x[:, 0], -m.g[m.nx + m.nu : 2 * m.nx + m.nu], m.g[: m.nx], args.starts, args.radius, args.seed)
    rates: dict[str, list[dict[str, float]]] = {"rollout_states": [], "rollout_states_open": []}
    for seed, start in enumerate(starts):
        result = evaluator.run(plan, start, simulator, policy, perception, args.rollouts, seed)
        for name, found in rates.items():
            found.append(evaluator.metrics(result[name]))
    summary = {label: {rate: float(np.mean([start[rate] for start in rates[name]])) for rate in ("success_rate", "violation_rate")}
               for label, name in (("with feedback", "rollout_states"), ("without feedback", "rollout_states_open"))}
    for label, means in summary.items():
        print(f"{args.variant}, {label}: success rate {means['success_rate']:.1%}, "
              f"constraint violation rate {means['violation_rate']:.1%}")
    output = args.results / "data" / f"random_starts_{args.variant}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"starts": args.starts, "rollouts": args.rollouts, "radius": args.radius, "seed": args.seed,
                                  "disturbance": args.disturbance, **summary}, indent=2) + "\n")


if __name__ == "__main__":
    main()
