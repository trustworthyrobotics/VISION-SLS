"""What the components declare is checked before planning, and one of your own is planned for and run like ours."""

import json
import re
import runpy
from pathlib import Path

import numpy as np
import pytest

from vision_sls.control import OpenLoopPolicy
from vision_sls.experiments import ExperimentConfig, components, main, planners
from vision_sls.experiments.components import CONTROLLERS, SIMULATORS, ControllerEntry, SimulatorEntry
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.interfaces import Information
from vision_sls.simulation import ModelSimulator

DOCS = Path(__file__).parents[1] / "docs/code.md"


@pytest.fixture
def add(monkeypatch):
    """Add an entry for one test."""
    return monkeypatch.setitem


def resolve(**choice):
    config = ExperimentConfig(**choice)
    return components.resolve(make_scenario(config), config)


@pytest.mark.parametrize(("choice", "message"), [
    ({"scenario": "parking-lot", "simulator": "model"}, "dino takes images, but the simulator model gives states"),
    ({"scenario": "parking-lot", "perception": "model"}, "model takes states, but the simulator pybullet gives images"),
    ({"scenario": "light-dark", "simulator": "pybullet"}, "light-dark has no simulator 'pybullet'"),
    ({"scenario": "light-dark", "perception": "dino"}, "light-dark has no perception 'dino'"),
    ({"scenario": "f1tenth", "simulator": "pybullet"}, "f1tenth has no simulator 'pybullet'"),
    ({"scenario": "parking-lot", "simulator": "model", "perception": "model", "controller": "cbf"},
     "cbf needs images, but the simulator model gives states")])
def test_what_does_not_fit_together_is_an_error_before_planning(choice, message):
    with pytest.raises(ValueError, match=message):
        resolve(**choice)


def test_a_controller_that_measures_nothing_needs_no_perception():
    assert resolve(scenario="parking-lot", simulator="model", controller="open-loop")["perception"] == "dino"


def test_every_controller_names_a_planner():
    assert {entry.planner for entry in CONTROLLERS.values()} == set(planners.PLANNERS)


def test_images_are_promised_only_by_a_simulator_that_renders(add):
    images = Information(observes=frozenset({"image"}))
    add(CONTROLLERS, "sees", ControllerEntry(lambda *arguments: None, images))
    assert resolve(scenario="parking-lot", controller="sees")["simulator"] == "pybullet"
    with pytest.raises(ValueError, match="sees needs images"):
        resolve(scenario="light-dark", controller="sees")


def test_a_policy_cannot_ask_for_more_than_its_entry(add, tmp_path):
    def more(scenario, plan, num_envs, simulator):
        policy = OpenLoopPolicy(plan, num_envs)
        policy.information = Information(observes=frozenset({"state"}))
        return policy

    add(CONTROLLERS, "more", ControllerEntry(more, OpenLoopPolicy.information))
    with pytest.raises(ValueError, match="more has the entry"):
        main(["light-dark", "--controller", "more", "--rollouts", "1", "--output", str(tmp_path)])


def test_a_planner_of_ones_own(add, tmp_path):
    """The harness runs it, stores its plan and checks its settings, without knowing it."""
    class Still:
        def __init__(self, scenario, config):
            self.scenario = scenario

        def settings(self):
            return {"planner": "still"}

        def solve(self):
            m, N = self.scenario.model, self.scenario.N
            x = np.tile(self.scenario.x0[:, None], N + 1)
            return planners.Planned("converged", planners.without_feedback(self.scenario, x, np.zeros((m.nu, N))), 0.0)

    def quiet(scenario, model):
        simulator = ModelSimulator(model)
        step = simulator.step
        simulator.step = lambda states, inputs, disturbances: step(states, inputs, 0 * disturbances)
        return simulator

    add(planners.PLANNERS, "still", Still)
    add(CONTROLLERS, "still", ControllerEntry(lambda scenario, plan, num_envs, simulator: OpenLoopPolicy(plan, num_envs),
                                              OpenLoopPolicy.information, planner="still"))
    add(SIMULATORS, "quiet", SimulatorEntry(quiet, gives="state"))
    assert main(["light-dark", "--controller", "still", "--simulator", "quiet", "--rollouts", "2", "--output", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "data/light-dark_still.json").read_text())["solver"] == {"planner": "still"}
    states = np.load(tmp_path / "data/rollout_still_quiet.npz")["rollout_states"]
    np.testing.assert_allclose(states, np.broadcast_to(states[:, :, :1], states.shape), atol=1e-12)


def test_the_example_of_the_docs_runs(add, tmp_path, monkeypatch):
    """The code of docs/code.md, as a script outside the repository."""
    example, = re.findall(r"```python\n(.*?)```", DOCS.read_text(), flags=re.DOTALL)
    script = tmp_path / "my_controller.py"
    script.write_text(example)
    add(CONTROLLERS, "proportional", None)  # the script adds it; removed after the test
    monkeypatch.setattr("sys.argv", [str(script), "light-dark", "--controller", "proportional", "--rollouts", "5",
                                     "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script), run_name="__main__")
    assert stopped.value.code == 0
    record = json.loads((tmp_path / "data/rollout_proportional.json").read_text())
    assert record["components"]["controller"] == "proportional" and record["success_rate"] == 1
