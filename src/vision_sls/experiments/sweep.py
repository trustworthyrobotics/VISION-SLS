"""Sensitivity analysis: the rollouts of an experiment over a grid of settings, gathered in one table.

    python -m vision_sls.experiments.sweep parking-lot --simulator model --perception model \
        --vary "true.E*=1,2,4" --vary variant=ours,nonrobust --rollouts 50 --output sweeps/parking

Each plan is solved once per planner setting and kept in data/ for later sweeps; changing only what the rollouts
depend on (seed, controller, simulator, perception, true.*) does not solve again. One row per run in sweep.csv.
"""

import argparse
import csv
import itertools
import json
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from vision_sls.experiments import components
from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.record import describe_task, file_hash, plan_settings, settings_of
from vision_sls.experiments.runner import PlanningError, experiment_parser, parse, plan, save_rollouts
from vision_sls.experiments.scenarios import make_scenario, short_hash
from vision_sls.simulation import true_model

FIELDS = ("variant", "index", "seed", "controller", "simulator", "perception")  # of ExperimentConfig


def axis(text: str) -> tuple[str, list[Any]]:
    """NAME=V1,V2,...: a field of ExperimentConfig, set.<solver option> or true.<coefficient>."""
    name, separator, values = text.partition("=")
    if not separator or not values:
        raise argparse.ArgumentTypeError(f"expected NAME=V1,V2,..., got {text!r}")
    if name not in FIELDS and not name.startswith(("set.", "true.")):
        raise argparse.ArgumentTypeError(f"cannot vary {name!r}: choose from {', '.join(FIELDS)}, set.NAME or true.NAME")
    parsed = []
    for value in values.split(","):
        try:
            parsed.append(json.loads(value))
        except json.JSONDecodeError:
            parsed.append(value)
    return name, parsed


def with_value(config: ExperimentConfig, name: str, value: Any) -> ExperimentConfig:
    if name.startswith("set."):
        return replace(config, solver={**config.solver, name[4:]: value})
    if name.startswith("true."):
        return replace(config, true_model={**config.true_model, name[5:]: value})
    return replace(config, **{name: value})


def grid(base: ExperimentConfig, axes: Sequence[tuple[str, list[Any]]]) -> list[tuple[dict[str, Any], ExperimentConfig]]:
    points = []
    for values in itertools.product(*(values for _, values in axes)):
        config = base
        for (name, _), value in zip(axes, values, strict=True):
            config = with_value(config, name, value)
        points.append((dict(zip((name for name, _ in axes), values, strict=True)), config))
    return points


def plan_name(config: ExperimentConfig) -> str:
    """From all that the plan depends on, defaults too: the same plan has one name, however its settings are written."""
    return "sweep_plan_" + short_hash(settings_of(config))


def rollout_name(config: ExperimentConfig) -> str:
    scenario = make_scenario(config)
    return "sweep_" + short_hash({
        "plan": plan_name(config), "variant": config.variant, "index": config.index, "seed": config.seed,
        "rollouts": config.rollouts, "true_model": config.true_model, "components": components.resolve(scenario, config),
        "disturbance": describe_task(scenario, config)["disturbance"]})


def plan_is_stored(config: ExperimentConfig, output: Path) -> bool:
    path = output / "data" / f"{plan_name(config)}.npz"
    if not (path.exists() and path.with_suffix(".json").exists()):
        return False
    stored = json.loads(path.with_suffix(".json").read_text())
    return bool(stored.get("sha256") == file_hash(path) and plan_settings(stored["solver"], stored["task"]) == settings_of(config))


def simulate(config: ExperimentConfig, output: Path) -> dict[str, float]:
    return save_rollouts(config, output, name=rollout_name(config), plan_name=plan_name(config), frames=False)


def main(argv: Sequence[str] | None = None) -> int:
    parser = experiment_parser()
    parser.description = __doc__
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("--vary", type=axis, action="append", default=[], metavar="NAME=V1,V2,...",
                        help="one axis of the grid: " + ", ".join(FIELDS) + ", set.<solver option> or true.<coefficient>")
    parser.add_argument("--jobs", type=int, default=1, help="rollouts in parallel processes, for simulators without GUI")
    args = parser.parse_args(argv)
    base, output = parse(argv, parser=parser)
    points = grid(base, args.vary)
    try:  # reject wrong values before solving anything
        for _, config in points:
            scenario = make_scenario(config)
            components.resolve(scenario, config)
            true_model(scenario.model, config.true_model)
            scenario.solver_config(config)
    except (TypeError, ValueError) as error:
        parser.error(str(error))

    planned: dict[str, bool] = {}

    def can_run(config: ExperimentConfig) -> bool:
        return config.controller in components.OWN_PLAN or planned[plan_name(config)]

    for _, config in points:
        key = plan_name(config)
        if key not in planned and config.controller not in components.OWN_PLAN:
            planned[key] = plan_is_stored(config, output)
            if not planned[key]:
                try:
                    plan(config, output, name=key)
                    planned[key] = True
                except PlanningError as error:
                    print(error, file=sys.stderr)
    runs = [(values, config) for values, config in points if can_run(config)]

    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            rates = list(pool.map(simulate, [config for _, config in runs], [output] * len(runs)))
    else:
        rates = [simulate(config, output) for _, config in runs]

    rows = []
    for (values, config), rate in zip(runs, rates, strict=True):
        policy = json.loads((output / "data" / f"{rollout_name(config)}.json").read_text())["policy"]
        rows.append({**values, **rate, "observes": " ".join(policy["observes"]) or "-",
                     "knows": " ".join(policy["knows"]) or "-", "rollouts": rollout_name(config),
                     "plan": "-" if config.controller in components.OWN_PLAN else plan_name(config)})
    given = {(row["observes"], row["knows"]) for row in rows}
    if len(given) > 1:
        print("warning: the policies of this sweep observe or know different things, see the columns observes and "
              "knows of sweep.csv: " + "; ".join(f"observes {o}, knows {k}" for o, k in sorted(given)), file=sys.stderr)
    rows += [{**values, "plan": plan_name(config), "success_rate": "", "violation_rate": "", "rollouts": "not planned"}
             for values, config in points if not can_run(config)]
    table = output / "sweep.csv"
    with table.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[name for name, _ in args.vary]
                                + ["success_rate", "violation_rate", "observes", "knows", "rollouts", "plan"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(runs)} of {len(points)} runs, see {table}")
    return 0 if len(runs) == len(points) else 1


if __name__ == "__main__":
    sys.exit(main())
