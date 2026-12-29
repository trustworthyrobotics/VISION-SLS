"""Where the time of an experiment goes: in each part of the solver, and in each part of a step of the closed loop.

    python -m vision_sls.experiments.profiling parking-lot [--perception dino --simulator pybullet] [--details]

Takes the arguments of vision_sls.experiments. Writes data/profile_<scenario>.csv and prints it. The last column is
Amdahl's law: how much faster the whole would be if this part took no time. Optimise a part only if that is worth it.
"""

import argparse
import cProfile
import csv
import functools
import os
import pstats
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from vision_sls.evaluation import Evaluator
from vision_sls.experiments import components
from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.runner import PlanningError, experiment_parser, parse
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.interfaces import Plan

REST = "everything else"


Times = dict[str, tuple[float, int]]  # of each part: seconds, calls


class Stopwatch:
    """Wall-clock time spent in each part. A part inside another one counts for itself only, so that they add up."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self.clock = clock
        self.times: Times = {}
        self.inside: list[float] = []  # for each part that is running, the time of the parts inside it

    def run(self, part: str, function: Callable, *args: Any, **kwargs: Any) -> Any:
        self.inside.append(0.0)
        start = self.clock()
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = self.clock() - start
            seconds, calls = self.times.get(part, (0.0, 0))
            self.times[part] = seconds + elapsed - self.inside.pop(), calls + 1
            if self.inside:
                self.inside[-1] += elapsed

    def watch(self, owner: Any, name: str, part: str) -> None:
        """Time each call of this function of the object. What it computes does not change."""
        setattr(owner, name, functools.partial(self.run, part, getattr(owner, name)))

    def median(self, function: Callable[[], Any], repeats: int) -> Times:
        """The run with the median time: its parts add up, unlike the medians of the parts."""
        runs = []
        for _ in range(repeats):
            self.times = {}
            self.run(REST, function)
            runs.append(self.times)
        return sorted(runs, key=total)[(repeats - 1) // 2]


def total(times: Times) -> float:
    return sum(seconds for seconds, _ in times.values())


def rows(phase: str, times: Times) -> list[dict[str, Any]]:
    """The slowest part first. The speedup is that of the phase, if the part took no time: Amdahl's law."""
    whole = total(times)
    return [{"phase": phase, "part": part, "calls": calls, "ms": 1e3 * seconds, "share": seconds / whole,
             "max speedup": whole / (whole - seconds) if seconds < whole else float("inf")}
            for part, (seconds, calls) in sorted(times.items(), key=lambda item: -item[1][0])]


def watch_solver(watch: Stopwatch, solver: Any) -> None:
    fast = solver.fast_SLS_solver
    for owner, name, part in (
        (solver.nominal_trajectory_solver, "solve", "initial trajectory (IPOPT)"),
        (solver.linearizer, "along", "linearisation"),
        (solver.tube_cost_model, "quadratize", "derivatives of the tube cost"),
        (fast.solver_forward, "update_dynamics", "QP matrices"),
        (fast.solver_forward, "solve", "QP"),
        (fast, "synthesize_tube", "tube"),
        (fast, "update_tightening", "tightening"),
        (solver, "errors", "check of the plan"),
    ):
        if owner is not None:  # the CE variant has no derivatives of the tube cost
            watch.watch(owner, name, part)


def watch_loop(watch: Stopwatch, simulator: Any, policy: Any, perception: Any) -> None:
    watch.watch(simulator, "observe", "rendering" if simulator.camera is not None else "observation")
    watch.watch(simulator, "step", "dynamics")
    watch.watch(policy, "act", "controller")
    if hasattr(perception, "features"):
        watch.watch(perception, "measure", "trained head")
        watch.watch(perception, "features", "DINOv2")
        watch.watch(perception.extractor, "preprocess", "image preprocessing")
    else:
        watch.watch(perception, "measure", "measurement")


def profile_solver(config: ExperimentConfig, repeats: int, functions: Path | None) -> tuple[list[dict[str, Any]], Plan]:
    """:param functions: where to write the time of each Python function, if at all"""
    scenario, watch = make_scenario(config), Stopwatch()
    task = (scenario.x0, scenario.xG, scenario.obstacles)
    solver = watch.run("construction (CasADi)", scenario.make_solver, config)
    solution = watch.run("solve", solver.solve, *task)
    if not solution.success:
        raise PlanningError(f"no plan to profile: {solution.status.value} ({solution.reason})")
    first = watch.times

    def solve() -> None:
        solver.reset()
        solver.solve(*task)

    if functions is not None:
        with cProfile.Profile() as profile:
            solve()
        profile.dump_stats(functions)
        pstats.Stats(profile).strip_dirs().sort_stats("tottime").print_stats(15)

    watch_solver(watch, solver)
    later = watch.median(solve, repeats)
    compilation = max(first["solve"][0] - total(later), 0.0)
    first = {**first, "solve": (total(later), 1), "compilation (Numba)": (compilation, 1)}
    responses = (solution[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy"))
    return rows("first solve", first) + rows("solve", later), Plan(solution.primal_x, solution.primal_u, *responses)


def profile_loop(config: ExperimentConfig, plan: Plan, repeats: int, trace: Path | None) -> list[dict[str, Any]]:
    """The time of one step for one robot, on average over the plan.

    :param trace: where to write the PyTorch operations of one measurement, if at all
    """
    scenario = make_scenario(config)
    sample = components.disturbance(scenario, config)
    policy, simulator, perception = components.build(scenario, config, plan)
    evaluator, watch = Evaluator(scenario.model, sample, scenario.obstacles, scenario.position_dims), Stopwatch()
    disturbance = sample(scenario.model, plan.horizon, np.random.RandomState(config.seed), 0)
    start = simulator.initial_state(plan.nominal_x[:, 0], disturbance.initial)

    def simulate() -> None:
        evaluator.simulate(plan.horizon, policy, [start], [disturbance], simulator, perception)

    def measure() -> None:
        perception.measure(simulator.observe(start[None]), disturbance.sensor[:, :1].T)

    try:
        measure()  # the first image takes longer
        if trace is not None and hasattr(perception, "features"):
            trace_operations(measure, trace)
        watch_loop(watch, simulator, policy, perception)
        times = watch.median(simulate, repeats)
    finally:
        simulator.close()
    steps = {part: (seconds / plan.horizon, calls // plan.horizon or calls) for part, (seconds, calls) in times.items()}
    return rows("control step", steps)


def trace_operations(function: Callable[[], Any], path: Path) -> None:
    """Print the slowest PyTorch operations and write their timeline, for chrome://tracing or ui.perfetto.dev."""
    from torch.profiler import ProfilerActivity, profile, supported_activities

    activities = {ProfilerActivity.CPU, ProfilerActivity.CUDA} & set(supported_activities())
    with profile(activities=activities) as operations:
        function()
    operations.export_chrome_trace(str(path))
    order = "self_cuda_time_total" if ProfilerActivity.CUDA in activities else "self_cpu_time_total"
    print(operations.key_averages().table(sort_by=order, row_limit=15))


def warn_if_busy() -> None:
    """Other programs slow down most what runs on several cores, and so change the shares too."""
    if not hasattr(os, "getloadavg"):  # on Windows
        return
    load, cores = os.getloadavg()[0], os.cpu_count() or 1
    if load > cores / 2:
        print(f"warning: the computer is busy (load {load:.1f} on {cores} cores), close other programs for reliable times",
              file=sys.stderr)


def report(table: list[dict[str, Any]], dt: float) -> None:
    for phase in dict.fromkeys(row["phase"] for row in table):
        parts = [row for row in table if row["phase"] == phase]
        whole = sum(row["ms"] for row in parts)
        print(f"\n{phase + f', {whole:.4g} ms':40}{'calls':>7}{'ms':>10}{'share':>8}{'max speedup':>13}")
        for row in parts:
            print(f"  {row['part']:38}{row['calls']:>7}{row['ms']:>10.4g}{row['share']:>8.1%}{row['max speedup']:>13.4g}")
        if phase == "control step":
            print(f"The robot has {1e3 * dt:.4g} ms for a step: {1e3 * dt / whole:.3g} times what it takes here.")


def make_parser() -> argparse.ArgumentParser:
    parser = experiment_parser()
    parser.description = __doc__
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("--repeats", type=int, default=3, help="runs, of which the median one is reported, default: 3")
    parser.add_argument("--details", action="store_true",
                        help="also the time of each Python function (cProfile) and of each PyTorch operation")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_parser()
    config, output = parse(argv, parser=parser)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    config = replace(config, rollouts=1, solver={**config.solver, "verbose": False})
    folder, name = output / "data", f"profile_{config.scenario}"
    folder.mkdir(parents=True, exist_ok=True)
    warn_if_busy()
    try:
        table, plan = profile_solver(config, args.repeats, folder / f"{name}.prof" if args.details else None)
    except PlanningError as error:
        print(error, file=sys.stderr)
        return 1
    scenario = make_scenario(config)
    report(table, scenario.model.dt)
    if scenario.sample is not None or config.disturbance is not None:  # otherwise it has no rollouts
        steps = profile_loop(config, plan, args.repeats, folder / f"{name}.trace.json" if args.details else None)
        report(steps, scenario.model.dt)
        table += steps
    with (folder / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, table[0])
        writer.writeheader()
        writer.writerows(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
