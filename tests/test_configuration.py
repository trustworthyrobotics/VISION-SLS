"""Each experiment has one definition: no setting is ambiguous, none is ignored, and results tell all settings they had."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.experiments import ExperimentConfig, scenarios
from vision_sls.experiments.components import settings_of
from vision_sls.experiments.record import coefficients, describe_task
from vision_sls.experiments.runner import main, parse
from vision_sls.experiments.scenarios import SCENARIOS, make_scenario
from vision_sls.experiments.sweep import plan_name, rollout_name

CONFIGS = Path(__file__).parents[1] / "expe" / "configs"
FILES = {str(path.relative_to(CONFIGS)): path for path in sorted(CONFIGS.rglob("*.yaml"))}
COMPILED = {"humanoid"}  # needs its compiled dynamics, see docs/reproduce.md


def test_every_scenario_has_an_experiment_file():
    assert {ExperimentConfig.load(path).scenario for path in FILES.values()} == set(SCENARIOS)


@pytest.mark.parametrize("name", FILES)
def test_experiment_files_are_valid(name):
    config = ExperimentConfig.load(FILES[name])
    if config.scenario not in COMPILED:
        assert parse(["--config", str(FILES[name])])[0] == config


@pytest.mark.parametrize("scenario", ["light-dark", "parking-lot", "quadrotor"])
def test_the_revised_settings_are_the_defaults(scenario):
    """And however they are written, a sweep knows that it is the same plan and the same rollouts."""
    default = ExperimentConfig(scenario)
    revised, paper = (ExperimentConfig.load(CONFIGS / folder / f"{scenario}.yaml") for folder in ("revised", "paper"))
    assert settings_of(default) == settings_of(revised) != settings_of(paper)
    chosen = make_scenario(default)
    named = replace(revised, simulator=chosen.simulator, perception=chosen.perception)
    assert plan_name(default) == plan_name(named) != plan_name(paper)
    assert rollout_name(default) == rollout_name(named) != rollout_name(replace(named, seed=1))


@pytest.mark.parametrize("text, message", [
    ("rollouts: {seed: 1, seed: 2}", "seed is given twice"), ("scenario: parking-lot", "scenario is given twice"),
    ("variant: CE\nplan: {variant: ours}", "variant is given twice"), ("plan: {index: 1.5}", "index must be an integer"),
    ("plan: {index: true}", "index must be an integer"), ("rollouts: {count: 2.5}", "rollouts must be an integer"),
    ("rollouts: {seed: abc}", "seed must be an integer"), ("rollouts: {perception: 3}", "perception must be a text"),
    ("plan: {variant: CE, solver: {certainty_equivalent: false}}", "contradicts the variant CE"),
    ("plan: {solver: {non_robust: true}}", "contradicts the variant ours")])
def test_ambiguous_or_wrong_settings_are_errors(tmp_path, text, message):
    path = tmp_path / "run.yaml"
    path.write_text(f"scenario: light-dark\n{text}\n")
    with pytest.raises(ValueError, match=message):
        ExperimentConfig.load(path)


def test_an_unknown_solver_option_is_an_error_without_planning_too(capsys):
    with pytest.raises(SystemExit):
        parse(["light-dark", "--simulate-only", "--set", "tolerence=1"])
    assert "unknown solver option tolerence" in capsys.readouterr().err


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    output = tmp_path_factory.mktemp("planned")
    assert main(["light-dark", "--rollouts", "2", "--output", str(output)]) == 0
    return output


def test_rollouts_need_the_plan_of_their_settings(planned, capsys):
    again = ["light-dark", "--rollouts", "2", "--output", str(planned), "--simulate-only"]
    before = (planned / "data" / "rollout.json").read_text()
    assert main([*again, "--set", "tolerance=1e-5"]) == 1
    assert "solver.tolerance is 0.001 in the plan, 1e-05 now" in capsys.readouterr().err
    assert (planned / "data" / "rollout.json").read_text() == before
    # what only the rollouts depend on may change
    assert main([*again, "--seed", "3", "--disturbance", "uniform", "--true", "noise*=2", "--set", "verbose=true"]) == 0


def test_a_change_in_the_code_gives_another_plan(planned, monkeypatch, capsys):
    """So a sweep does not take the plan that it stored before."""
    config, name = ExperimentConfig("light-dark"), plan_name(ExperimentConfig("light-dark"))
    limits = LightDark_OF.__init__

    def tighter(self):
        limits(self)
        self.g = 0.9 * self.g

    monkeypatch.setattr(LightDark_OF, "__init__", tighter)
    assert plan_name(config) != name
    assert main(["light-dark", "--rollouts", "2", "--output", str(planned), "--simulate-only"]) == 1
    assert "task.model.g is" in capsys.readouterr().err


def test_the_record_has_the_whole_problem(planned):
    record = json.loads((planned / "data" / "light-dark.json").read_text())
    task, m = record["task"], LightDark_OF()
    assert task["weights"]["Qf"] == {"diagonal": [50.0, 50.0]} and task["model"]["g"] == m.g.tolist()
    assert task["model"]["noise"] == m.noise and record["solver"]["qp_options"]
    assert task["model"] == json.loads(json.dumps(describe_task(SCENARIOS["light-dark"](0), ExperimentConfig("light-dark"))["model"]))


def test_the_learned_noise_bound_is_in_the_record():
    m = SCENARIOS["parking-lot"](0).model
    before = coefficients(m)["noise_bound"]
    m.noise_bound.theta_poly = 2 * m.noise_bound.theta_poly
    assert coefficients(m)["noise_bound"] != before


def test_every_disturbance_has_a_name_in_the_record():
    for name in set(SCENARIOS) - COMPILED:
        scenario = SCENARIOS[name](0)
        assert (describe_task(scenario, ExperimentConfig(name))["disturbance"] is None) == (scenario.sample is None)
    assert scenarios.sample_across_the_hallway not in scenarios.DISTURBANCES.values()  # it is for the F1/10 car only


def test_the_docs_name_every_experiment_file():
    text = (CONFIGS.parents[1] / "docs" / "code.md").read_text()
    for name in FILES:
        folder = name.partition("/")[0]
        assert f"`{name}`" in text or f"`{folder}/*.yaml`" in text, name
