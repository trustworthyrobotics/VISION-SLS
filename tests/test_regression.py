"""Run each planner script and compare its plan with a stored one.

Each plan must also be good by itself: a new stored plan cannot hide a worse solver. If a plan differs, the message says
whether it is worse, or another one that is as good. The rollouts compare the feedback, and how well the closed loop does.
The number of SCP iterations shows a solver that needs more steps to the same plan, on any computer. It does not show
slower steps: see vision_sls.experiments.profiling.

After an intended change of the results: pytest -m regression --update-golden
"""

import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

from vision_sls.experiments import ExperimentConfig, save_rollouts
from vision_sls.experiments.scenarios import make_scenario

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).parent / "golden"
KEYS = ("nominal_traj", "nominal_input", "backoff", "backoff_f")
ITERATIONS = GOLDEN / "iterations.json"  # of each stored plan
ATOL = 1e-4  # a 1% change of the noise moves the plan by 1e-3, changing package versions by 1e-14

# the hardware plan as the original code made it, with the OSQP of CasADi 3.7
CASES = [("light-dark", "light-dark/main_light_dark.py", "", "light-dark"),
         ("turtlebot", "hardware/turtlebot_plan.py", "", "turtlebot_CE_0")]
OLD_OSQP = tuple(int(part) for part in version("casadi").split(".")[:2]) < (3, 8)
for variant in ("ours", "CE", "nonrobust"):
    tag = "" if variant == "ours" else f"{variant}_"
    start = 1 if variant == "nonrobust" else 0  # of the car: no non-robust plan from start 0, see docs/reproduce.md
    CASES += [
        ("parking-lot", "parking_lot/main_parking_lot.py", f"{variant} --index {start}", f"unicycle_of_perception_{tag}{start}"),
        ("quadrotor", "quad_perception/main_quad10d_perception.py", variant, f"quad10d_perception_{tag}0"),
    ]


LIMITS = {"dynamics error": 1e-5, "start error": 1e-5, "constraint violation": 1e-3, "collision": 1e-3}


def quality(scenario, plan):
    """The largest errors of a plan, with the tube taken off the constraints and the obstacles, and its nominal cost."""
    m, xG = scenario.model, np.zeros(scenario.model.nx) if scenario.xG is None else scenario.xG
    x, u, backoff, backoff_f = (np.asarray(plan[key]).squeeze() for key in KEYS)
    N, e = u.shape[1], x - xG[:, None]
    steps = np.column_stack([np.ravel(m.ddyn(x[:, k], u[:, k])) for k in range(N)])
    path = np.asarray(m.G) @ np.vstack([x[:, :-1], u]) + backoff.T - np.reshape(m.g, (-1, 1))
    end = np.asarray(m.Gf) @ x[:, -1] + backoff_f - np.ravel(m.gf)
    tube = np.linalg.norm(np.vstack([backoff[1:, :2], backoff_f[:2]]), axis=1)
    overlap = [np.max(radius + tube - np.linalg.norm(x[:2, 1:] - np.reshape(center, (2, 1)), axis=0))
               for center, radius in scenario.obstacles]
    return {"dynamics error": np.abs(steps - x[:, 1:]).max(), "start error": np.abs(x[:, 0] - scenario.x0).max(),
            "constraint violation": max(path.max(), end.max(), 0.0), "collision": max([*overlap, 0.0]),
            "cost": sum(np.sum(z * (weight @ z)) for z, weight in
                        ((e[:, :-1], scenario.Q), (u, scenario.R), (e[:, -1], scenario.Qf)))}


def assert_same_plan(plan, golden, scenario):
    differences = {key: np.abs(np.squeeze(plan[key]) - np.squeeze(golden[key])).max() for key in KEYS}
    if max(differences.values()) > ATOL:
        new, old = quality(scenario, plan), quality(scenario, golden)
        pytest.fail("\n".join([f"the plan differs from the stored one, by more than {ATOL}:",
                               *(f"  {key}: {value:.2g}" for key, value in differences.items()),
                               "quality, new and stored:",
                               *(f"  {key}: {new[key]:.6g}, {old[key]:.6g}" for key in new)]))


def assert_no_more_iterations(name, count):
    """At most 20% more than stored, or one: rounding may move the last ones, which only wait for the plan to settle."""
    stored = json.loads(ITERATIONS.read_text())[name]
    limit = max(stored + 1, stored * 6 // 5)
    assert count <= limit, (f"the solver needs {count} iterations for {name}, {stored} before (limit {limit}). "
                            f"If this is intended, change the number in {ITERATIONS.relative_to(ROOT)}")


@pytest.mark.regression
@pytest.mark.parametrize(("scenario", "script", "variant", "name"), CASES, ids=[case[3] for case in CASES])
def test_plan_matches_golden(scenario, script, variant, name, tmp_path, update_golden):
    if name.startswith("turtlebot") and not OLD_OSQP:
        pytest.skip("the hardware plan needs the OSQP of CasADi 3.7; that of 3.8 makes another plan")
    env = os.environ | {"MPLBACKEND": "Agg"}
    cmd = [sys.executable, str(ROOT / "expe" / script), *variant.split()]
    run = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]

    plan, start = np.load(tmp_path / "data" / f"{name}.npz"), 1 if name.endswith("_1") else 0
    task = make_scenario(ExperimentConfig(scenario, index=start))
    found = quality(task, plan)
    assert all(found[key] <= limit for key, limit in LIMITS.items()), found
    record = json.loads((tmp_path / "data" / f"{name}.json").read_text())  # what the solver says of its plan
    assert record["feasible"] and record["tube_converged"]
    assert record["dynamics_error"] == pytest.approx(max(found["dynamics error"], found["start error"]), abs=1e-9)
    assert record["max_constraint_violation"] == pytest.approx(max(found["constraint violation"], found["collision"]), abs=1e-9)
    assert record["cost_nominal"] == pytest.approx(found["cost"], rel=1e-9)
    config = ExperimentConfig(scenario, record["config"]["variant"], start, rollouts=20, simulator="model", perception="model",
                              disturbance="uniform")
    rates = save_rollouts(config, tmp_path, name="rollouts", plan_name=name, frames=False)
    if "nonrobust" not in name:
        assert rates == {"success_rate": 1.0, "violation_rate": 0.0}
    states = np.load(tmp_path / "data" / "rollouts.npz")["rollout_states"][:2]
    if update_golden:
        np.savez_compressed(GOLDEN / f"{name}.npz", **{key: plan[key] for key in KEYS}, rollouts=states)
        counts = json.loads(ITERATIONS.read_text()) | {name: record["iterations"]}
        ITERATIONS.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n")
    golden = np.load(GOLDEN / f"{name}.npz")
    assert_same_plan(plan, golden, task)
    np.testing.assert_allclose(states, golden["rollouts"], atol=ATOL, rtol=0, err_msg="the plan is the same, the feedback is not")
    assert_no_more_iterations(name, record["iterations"])


# plans of the original code of the paper: not to be updated
@pytest.mark.regression
@pytest.mark.skipif(not OLD_OSQP, reason="the plans of the paper need the OSQP of CasADi 3.7")
@pytest.mark.parametrize(("scenario", "variant", "name"), [
    ("light-dark", "nonrobust", "light-dark_nonrobust_0"),
    ("parking-lot", "ours", "unicycle_of_perception_0"),
    ("quadrotor", "ours", "quad10d_perception_0"),
])
def test_paper_settings_give_the_plan_of_the_original_code(scenario, variant, name, tmp_path):
    cmd = [sys.executable, "-m", "vision_sls.experiments", scenario, variant, "--output", str(tmp_path),
           "--config", str(ROOT / "expe" / "configs" / "paper" / f"{scenario}.yaml")]
    run = subprocess.run(cmd, cwd=tmp_path, env=os.environ | {"MPLBACKEND": "Agg"}, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    plan, golden = np.load(tmp_path / "data" / f"{name}.npz"), np.load(GOLDEN / "paper" / f"{scenario}_{variant}_0.npz")
    assert_same_plan(plan, golden, make_scenario(ExperimentConfig(scenario)))


def test_a_different_plan_is_described():
    golden, task = np.load(GOLDEN / "unicycle_of_perception_0.npz"), make_scenario(ExperimentConfig("parking-lot"))
    plan = {key: golden[key].copy() for key in KEYS}
    assert_same_plan(plan, golden, task)
    plan["nominal_traj"][0, 5] += 0.01
    with pytest.raises(pytest.fail.Exception, match=r"nominal_traj: 0\.01(?s:.*)dynamics error: 0\.01"):
        assert_same_plan(plan, golden, task)


def test_more_iterations_are_described():
    stored = json.loads(ITERATIONS.read_text())
    assert set(stored) == {case[3] for case in CASES}
    assert_no_more_iterations("unicycle_of_perception_0", stored["unicycle_of_perception_0"])
    with pytest.raises(AssertionError, match=r"the solver needs 1000 iterations(?s:.*)iterations\.json"):
        assert_no_more_iterations("unicycle_of_perception_0", 1000)
