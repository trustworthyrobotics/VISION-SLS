"""A run records what is needed to repeat it, and two runs can be compared."""

import json

import numpy as np
import pytest

from vision_sls.evaluation import TOLERANCE, Evaluator
from vision_sls.experiments import ExperimentConfig, compare
from vision_sls.experiments.record import file_hash
from vision_sls.experiments.runner import main
from vision_sls.experiments.scenarios import make_scenario

ROLLOUTS = 20


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The records of the rollouts of light-dark, with each variant, controller and seed."""
    folder = tmp_path_factory.mktemp("runs")

    def run(name, *arguments, variant="ours", rollouts=ROLLOUTS):
        output = folder / name
        assert main(["light-dark", "--variant", variant, "--rollouts", str(rollouts), "--set", "parallel=false", "--output", str(output), *arguments]) == 0
        return next(path for path in (output / "data").glob("rollout*.json"))

    return {"ours": run("ours"), "again": run("again"), "short": run("short", rollouts=8),
            "seed": run("seed", "--seed", "7"), "nonrobust": run("nonrobust", variant="nonrobust"),
            "open-loop": run("open-loop", "--controller", "open-loop")}


def results(record):
    with np.load(record.with_suffix(".npz")) as stored:
        return dict(stored)


def test_the_record_has_the_task_and_the_metrics(runs):
    record, m = json.loads(runs["ours"].read_text()), make_scenario(ExperimentConfig("light-dark")).model
    task = {name: value for name, value in record["task"].items() if name not in ("weights", "model")}  # test_configuration.py
    assert task == {"dt": m.dt, "horizon": 20, "integrator": "rk4", "observation_delay": 1, "start": [0, 2],
                    "goal": None, "obstacles": [], "disturbance": "light-dark"}
    assert record["metrics"]["goal_high"] == np.ravel(m.gf[:2]).tolist() and record["metrics"]["tolerance"] == 1e-3
    assert record["hardware"]["cores"] >= 1 and record["perception"] == {}
    assert record["code"] is None or record["code"]["modified"] == bool(record["code"]["modified_files"])


def test_the_noise_of_every_rollout_is_stored(runs):
    scenario = make_scenario(ExperimentConfig("light-dark"))
    stored, rng = results(runs["ours"]), np.random.RandomState(42)
    for rollout in range(ROLLOUTS):
        noise = scenario.sample(scenario.model, scenario.N, rng, rollout)
        np.testing.assert_array_equal(stored["process_noise"][rollout], noise.process)
        np.testing.assert_array_equal(stored["sensor_noise"][rollout], noise.sensor)
    record = json.loads(runs["ours"].read_text())
    assert stored["success"].shape == (ROLLOUTS,) and stored["success"].mean() == record["success_rate"]
    assert stored["violation"].mean() == record["violation_rate"]


@pytest.mark.parametrize("other", ["nonrobust", "open-loop", "short"])
def test_every_policy_meets_the_same_noise(runs, other):
    one, two = results(runs["ours"]), results(runs[other])
    count = len(two["success"])
    assert compare.same_noise(one, two, count) is None


def test_the_same_run_twice(runs, capsys):
    assert compare.main([str(runs["ours"]), str(runs["again"])]) == 0
    printed = capsys.readouterr().out
    assert "different" not in printed and "noise and the starts of the first 20 rollouts are the same" in printed


def test_another_controller_is_compared_one_by_one(runs, capsys):
    assert compare.main([str(runs["ours"]), str(runs["open-loop"])]) == 1
    printed = capsys.readouterr().out
    assert 'config.controller: "sls"  |  "open-loop"' in printed and "plan: the same" in printed
    one, two = (results(runs[name])["success"] for name in ("ours", "open-loop"))
    assert f"only the first {np.sum(one & ~two)}, only the second {np.sum(two & ~one)}" in printed


def test_another_seed_is_not_compared_one_by_one(runs, capsys):
    assert compare.main([str(runs["ours"]), str(runs["seed"])]) == 1
    printed = capsys.readouterr().out
    assert "config.seed: 42  |  7" in printed and "Not comparable one by one: the process noise differs" in printed


def test_another_definition_of_success_is_found(runs, tmp_path, capsys):
    record = json.loads(runs["ours"].read_text())
    record["metrics"]["tolerance"] = 0.1
    changed = tmp_path / "rollout.json"
    changed.write_text(json.dumps(record))
    changed.with_suffix(".npz").write_bytes(runs["ours"].with_suffix(".npz").read_bytes())
    compare.main([str(runs["ours"]), str(changed)])
    assert "metrics.tolerance: 0.001  |  0.1" in capsys.readouterr().out


def test_close_states_with_another_outcome_are_not_the_same(tmp_path, capsys):
    """0.2 mm apart, on both sides of the edge of the goal."""
    scenario = make_scenario(ExperimentConfig("light-dark"))
    m, evaluator, paths = scenario.model, Evaluator(scenario.model, scenario.sample), []
    for name, side in (("inside", -1e-4), ("outside", 1e-4)):
        states = np.zeros((2, m.nx, scenario.N + 1))
        states[0, 0, -1] = m.gf[0] + TOLERANCE + side
        outcomes = evaluator.outcomes(states)
        assert outcomes["success"].tolist() == [name == "inside", True]
        paths.append(tmp_path / f"{name}.json")
        paths[-1].write_text(json.dumps({"config": {"rollouts": 2}, **evaluator.metrics(states)}))
        np.savez(paths[-1].with_suffix(".npz"), rollout_states=states, process_noise=np.zeros((2, 2, 20)),
                 sensor_noise=np.zeros((2, 2, 20)), **outcomes)
    assert compare.main([str(path) for path in paths]) == 1
    assert "they do not all end the same" in capsys.readouterr().out
    assert compare.main([str(paths[0])] * 2) == 0


def test_runs_without_stored_noise_can_be_compared(runs, tmp_path, capsys):
    old = tmp_path / "rollout.json"
    record = json.loads(runs["ours"].read_text())
    old.write_text(json.dumps({key: value for key, value in record.items() if key not in ("task", "metrics")}))
    np.savez(old.with_suffix(".npz"), rollout_states=results(runs["ours"])["rollout_states"])
    assert compare.main([str(runs["ours"]), str(old)]) == 1
    printed = capsys.readouterr().out
    assert "task.dt: 0.2  |  not given" in printed and "the process noise is not stored" in printed


def test_only_rollouts_can_be_compared(runs, capsys):
    plan = next(path for path in runs["ours"].parent.glob("light-dark.json"))
    with pytest.raises(SystemExit):
        compare.main([str(runs["ours"]), str(plan)])
    assert "not the record of rollouts" in capsys.readouterr().err


def test_paired_counts():
    one, two = np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=bool), np.array([1, 0, 0, 0, 0, 0, 0, 1], dtype=bool)
    assert compare.paired(one, two) == "both 1, only the first 5, only the second 1, neither 1; p = 0.22"
    assert compare.paired(one, one).endswith("p = 1")


def test_more_rollouts_give_a_smaller_interval():
    (low, high), (lower, higher) = compare.interval(0.78, 1000), compare.interval(0.78, 50)
    assert lower < low < 0.78 < high < higher < 0.95


def test_the_hash_of_a_large_file(tmp_path):
    import hashlib

    path, content = tmp_path / "weights", bytes(range(256)) * 40_000  # more than one piece
    path.write_bytes(content)
    assert file_hash(path) == hashlib.sha256(content).hexdigest()
