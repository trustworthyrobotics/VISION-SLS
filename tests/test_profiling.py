"""The profiler: its times add up, and it changes nothing in what it measures."""

import csv

import numpy as np
import pytest

from vision_sls.experiments import ExperimentConfig, profiling
from vision_sls.experiments.profiling import REST, Stopwatch, rows, total
from vision_sls.experiments.scenarios import make_scenario


class Clock:
    """Time passes only when told."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def work(self, seconds):
        self.now += seconds


def test_a_part_inside_another_counts_once():
    clock = Clock()
    watch = Stopwatch(clock)

    def outer():
        clock.work(1)
        watch.run("inner", clock.work, 2)
        watch.run("inner", clock.work, 3)
        clock.work(4)

    watch.run("outer", outer)
    assert watch.times == {"outer": (5.0, 1), "inner": (5.0, 2)}
    assert total(watch.times) == clock.now


def test_an_error_is_timed_and_raised():
    clock = Clock()
    watch = Stopwatch(clock)

    def fails():
        clock.work(2)
        raise ValueError("no")

    with pytest.raises(ValueError, match="no"):
        watch.run("fails", fails)
    assert watch.times == {"fails": (2.0, 1)} and not watch.inside


def test_the_median_run_is_reported_whole():
    clock = Clock()
    watch, durations = Stopwatch(clock), iter([5, 1, 3])
    assert watch.median(lambda: watch.run("part", clock.work, next(durations)), 3) == {"part": (3.0, 1), REST: (0.0, 1)}


def test_amdahl():
    times = {"rendering": (0.020, 1), "DINO": (0.015, 1), "dynamics": (0.002, 1), "feedback": (0.001, 1), "logging": (0.002, 1)}
    table = rows("step", times)
    speedup = {row["part"]: row["max speedup"] for row in table}
    assert speedup["feedback"] == pytest.approx(40 / 39) and speedup["rendering"] == pytest.approx(2)
    assert table[0]["part"] == "rendering" and sum(row["share"] for row in table) == pytest.approx(1)


def test_watching_does_not_change_the_plan():
    config = ExperimentConfig("light-dark", solver={"parallel": False, "verbose": False})
    scenario = make_scenario(config)
    plain, watched, watch = scenario.make_solver(config), scenario.make_solver(config), Stopwatch()
    profiling.watch_solver(watch, watched)
    one, other = (solver.solve(scenario.x0, scenario.xG, scenario.obstacles) for solver in (plain, watched))
    np.testing.assert_array_equal(one.primal_x, other.primal_x)
    np.testing.assert_array_equal(one.backoff, other.backoff)
    assert watch.times["linearisation"][1] == one.iterations + 1
    assert watch.times["tube"][1] >= watch.times["QP"][1] > one.iterations


@pytest.mark.parametrize("details", [False, True])
def test_profile_of_an_experiment(tmp_path, capsys, details):
    arguments = ["light-dark", "--set", "parallel=false", "--repeats", "1", "--output", str(tmp_path)]
    assert profiling.main([*arguments, *["--details"][:details]]) == 0
    with (tmp_path / "data/profile_light-dark.csv").open() as file:
        table = list(csv.DictReader(file))
    assert {row["phase"] for row in table} == {"first solve", "solve", "control step"}
    for phase in ("first solve", "solve", "control step"):
        assert sum(float(row["share"]) for row in table if row["phase"] == phase) == pytest.approx(1)
    assert {"dynamics", "controller", "measurement"} < {row["part"] for row in table}
    assert (tmp_path / "data/profile_light-dark.prof").is_file() == details
    assert "max speedup" in capsys.readouterr().out


def test_no_plan_is_reported(tmp_path, monkeypatch, capsys):
    def fails(*args):
        raise profiling.PlanningError("no plan to profile: infeasible")

    monkeypatch.setattr(profiling, "profile_solver", fails)
    assert profiling.main(["light-dark", "--output", str(tmp_path)]) == 1
    assert "infeasible" in capsys.readouterr().err


def test_operations_are_traced(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    layer = torch.nn.Linear(4, 4)
    profiling.trace_operations(lambda: layer(torch.ones(2, 4)), tmp_path / "trace.json")
    assert (tmp_path / "trace.json").stat().st_size > 0 and "aten::linear" in capsys.readouterr().out


@pytest.mark.parametrize("load, warns", [(7.0, True), (1.0, False)])
def test_a_busy_computer_is_reported(monkeypatch, capsys, load, warns):
    monkeypatch.setattr(profiling.os, "getloadavg", lambda: (load, 0.0, 0.0), raising=False)
    monkeypatch.setattr(profiling.os, "cpu_count", lambda: 8)
    profiling.warn_if_busy()
    assert ("busy" in capsys.readouterr().err) == warns
