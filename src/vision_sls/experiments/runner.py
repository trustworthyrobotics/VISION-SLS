"""Plan, simulate and record an experiment."""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from vision_sls.evaluation import Evaluator
from vision_sls.experiments import components
from vision_sls.experiments.compare import differences
from vision_sls.experiments.config import VARIANTS, ExperimentConfig
from vision_sls.experiments.record import (
    describe_task,
    file_hash,
    plan_settings,
    write_record,
)
from vision_sls.experiments.scenarios import DISTURBANCES, SCENARIOS, make_scenario
from vision_sls.interfaces import Plan
from vision_sls.simulation import true_model

CONFIGS = Path(__file__).resolve().parents[3] / "expe/configs"

class PlanningError(RuntimeError):
    """There is no plan that can be relied on."""


class PlanMismatch(ValueError):
    """The stored plan is not that of the configuration."""


def plan(config: ExperimentConfig, output: Path = Path("."), name: str | None = None) -> Path:
    """Run the planner of the controller. Writes data/<name>.npz, its record and a figure.

    Without a usable plan it writes data/<name>.failed.json only, and keeps the files of an earlier run.
    :param name: of the files, by default that of the scenario
    """
    scenario = make_scenario(config)
    task = describe_task(scenario, config)  # before planning: the solver may change the model
    planner = components.make_planner(scenario, config)
    settings = planner.settings()
    name = name or scenario.file_names(config, components.planner_name(config))[0]
    path = output / "data" / f"{name}.npz"

    found = planner.solve()
    print(f"total runtime: {found.seconds:.3f}s")
    usable = found.arrays is not None
    if found.arrays is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **found.arrays)
    write_record(path.with_suffix(".json" if usable else ".failed.json"), config, solver=settings, task=task,
                 status=found.status, reason=found.reason, seconds=round(found.seconds, 3), **found.record,
                 sha256=file_hash(path) if usable else None)
    if not usable:
        reason = f" ({found.reason})" if found.reason else ""
        raise PlanningError(f"{name}: plan not saved, the solver stopped with status {found.status}{reason}")
    if found.warning:
        print(f"warning: {name} {found.warning}", file=sys.stderr)
    if found.draw is not None:
        found.draw(name, output / "imgs" / f"{name}.png")
    return path


def check_plan(path: Path, config: ExperimentConfig) -> None:
    """Raise PlanMismatch if the record of this plan has other settings than the configuration."""
    record = path.with_suffix(".json")
    stored = json.loads(record.read_text()) if record.exists() else {}
    if "model" not in stored.get("task", {}):
        print(f"warning: nothing tells with which settings {path} was made", file=sys.stderr)
        return
    if stored["sha256"] != file_hash(path):
        raise PlanMismatch(f"{path} is not the plan that {record.name} describes: plan again")
    found = differences(plan_settings(stored["solver"], stored["task"]), components.settings_of(config), ("solver", "task"))
    if found:
        raise PlanMismatch(f"{path} was made with other settings, plan again or change these: "
                         + "; ".join(f"{name} is {old} in the plan, {new} now" for name, old, new in found))


def save_rollouts(config: ExperimentConfig, output: Path = Path("."), name: str | None = None,
                  plan_name: str | None = None, frames: bool = True, video: bool = False) -> dict[str, float]:
    """Simulate the stored plan with the controller, simulator and perception of the configuration.

    Writes data/<name>.npz and its record, and the images of the first rollout, if any, to video_frames*.
    :param name, plan_name: of the files, by default those of the scenario
    :param video: render the images of the first rollout with the scenario's camera, where the simulator has none
    """
    scenario = make_scenario(config)
    sample = components.disturbance(scenario, config)
    default_plan, default_name = scenario.file_names(config, components.planner_name(config))
    plan_path, path = output / "data" / f"{plan_name or default_plan}.npz", output / "data" / f"{name or default_name}.npz"
    names = components.resolve(scenario, config)
    stored = Plan.load(plan_path)
    check_plan(plan_path, config)
    task = describe_task(scenario, config)
    policy, simulator, perception = components.build(scenario, config, stored)
    frame_dir = output / ("video_frames" if config.variant == "ours" else "video_frames_" + config.variant)
    renderer = None
    if video and names["simulator"] != "pybullet":
        try:
            renderer = components.camera(scenario)
        except BaseException:
            simulator.close()
            raise

    def observe(rollout: int, t: int, observation: Any) -> None:
        if rollout == 0:
            print(f"step {t}", flush=True)
        if not frames or rollout != 0:
            return
        image = renderer(observation) if renderer is not None else observation
        if np.ndim(image) == 3:  # an image, used by the baseline plot
            from matplotlib import pyplot as plt

            frame_dir.mkdir(parents=True, exist_ok=True)
            plt.imsave(frame_dir / f"frame_{t:03d}.png", image)

    evaluator = Evaluator(scenario.model, sample, scenario.obstacles, scenario.position_dims)
    try:
        x0 = stored.nominal_x[:, 0] if scenario.rollouts_start_at_plan else scenario.x0
        result = evaluator.run(stored, x0, simulator, policy, perception, config.rollouts, config.seed, observe)
    finally:
        simulator.close()
        if renderer is not None:
            renderer.close()
    statistics: dict[str, Any] = getattr(perception, "statistics", dict)()
    provenance: dict[str, Any] = getattr(perception, "provenance", dict)()
    if "files" in provenance:
        provenance["files"] = {file.name: file_hash(file) for file in provenance["files"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **result, **statistics)
    rates = evaluator.metrics(result["rollout_states"])
    write_record(path.with_suffix(".json"), config, components=names, policy=policy.information.to_dict(),
                 task=task, metrics=evaluator.definition(), perception=provenance, **rates,
                 **statistics, plan_sha256=file_hash(plan_path), sha256=file_hash(path))
    print(f"test {config.index}")
    print(f"success rate: {rates['success_rate']:.2%}")
    print(f"constraint violation rate: {rates['violation_rate']:.2%}")
    return rates


def option(text: str) -> tuple[str, Any]:
    key, separator, value = text.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError(f"expected name=value, got {text!r}")
    try:
        return key, json.loads(value.lower() if value in ("True", "False") else value)
    except json.JSONDecodeError:
        return key, value


def experiment_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", choices=SCENARIOS, help="or --config")
    parser.add_argument("--variant", choices=VARIANTS, help="default: ours")
    parser.add_argument("--rollouts", type=int, metavar="COUNT", help="number of simulations, default: 50")
    parser.add_argument("--index", type=int, help="start and goal, default: 0")
    parser.add_argument("--seed", type=int, help="of the disturbances, default: 42")
    parser.add_argument("--set", dest="solver", type=option, action="append", default=[], metavar="NAME=VALUE",
                        help="solver option, see SolverConfig")
    parser.add_argument("--noise-bound", metavar="FILE",
                        help="plan with this noise bound, fitted to the images of your computer: see expe/rendering")
    rollouts = parser.add_argument_group("rollouts", "default: those of the experiment, see vision_sls.experiments.components")
    rollouts.add_argument("--controller", choices=components.CONTROLLERS)
    rollouts.add_argument("--simulator", choices=components.SIMULATORS)
    rollouts.add_argument("--perception", choices=components.PERCEPTIONS)
    rollouts.add_argument("--disturbance", choices=DISTURBANCES)
    rollouts.add_argument("--video", action="store_true", help="images of the first rollout through the scene's camera")
    rollouts.add_argument("--true", dest="true_model", type=option, action="append", default=[], metavar="NAME=VALUE",
                          help="coefficient of the simulated robot, unlike the planner's model; NAME*=FACTOR scales it")
    parser.add_argument("--config", type=Path, help="start from this configuration, or repeat the run of this record")
    parser.add_argument("--output", type=Path, default=Path("."), help="folder of the results, default: this one")
    parser.add_argument("--simulate-only", action="store_true", help="simulate the stored plan, without planning")
    return parser


def parse(argv: Sequence[str] | None = None, parser: argparse.ArgumentParser | None = None) -> tuple[ExperimentConfig, Path]:
    """Read the command line, which overrides the experiment file."""
    parser = parser or experiment_parser()
    args = parser.parse_args(argv)

    fields = ("variant", "rollouts", "index", "seed", "noise_bound", "controller", "simulator", "perception", "disturbance")
    changes = {key: value for key in fields if (value := getattr(args, key)) is not None}
    try:
        if args.config:
            config = ExperimentConfig.load(args.config)
            if args.scenario and config.scenario != args.scenario:
                parser.error(f"{args.config} is for {config.scenario}, not {args.scenario}")
        elif args.scenario:
            config = ExperimentConfig(args.scenario)
        else:
            parser.error("give a scenario or --config")
        config = replace(config, **changes, solver={**config.solver, **dict(args.solver)},
                         true_model={**config.true_model, **dict(args.true_model)})
        if config.scenario not in SCENARIOS:
            parser.error(f"unknown scenario {config.scenario!r}")
        experiment = make_scenario(config)
        experiment.solver_config(config)  # reject wrong options, also if nothing is planned
        components.resolve(experiment, config)
        if getattr(args, "video", False) and not components.renders_images(experiment):
            raise ValueError(f"{config.scenario} has no scene for --video")
        true_model(experiment.model, config.true_model)  # reject unknown coefficients before planning
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    return config, args.output


def main(argv: Sequence[str] | None = None) -> int:
    """Plan, then simulate if the experiment does so after planning. With --simulate-only, simulate the stored plan."""
    parser = experiment_parser()
    config, output = parse(argv, parser)
    args = parser.parse_args(argv)
    if not args.simulate_only:
        try:
            plan(config, output)
        except PlanningError as error:
            print(error, file=sys.stderr)
            return 1
    if (args.simulate_only or make_scenario(config).simulate_after_planning) and config.rollouts:
        try:
            save_rollouts(config, output=output, video=args.video)
        except PlanMismatch as error:
            print(error, file=sys.stderr)
            return 1
    return 0
