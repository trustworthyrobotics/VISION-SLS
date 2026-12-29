"""What the components declare is checked before planning, and one of your own is planned for and run like ours."""

import json
import re
import runpy
from pathlib import Path

import numpy as np
import pytest

from vision_sls.contracts import RobotNeeds, coordinates, implements
from vision_sls.control import OpenLoopPolicy
from vision_sls.dyn.f1tenth_of import F1Tenth_OF
from vision_sls.dyn.G1.G1 import G1
from vision_sls.dyn.light_dark_of import LightDark_OF
from vision_sls.dyn.quad_10d_of_perception import Quad10d_OF
from vision_sls.dyn.turtlebot_of import Turtlebot_OF
from vision_sls.dyn.unicycle_of_perception import Unicycle_OF
from vision_sls.evaluation import Disturbance, Evaluator
from vision_sls.experiments import ExperimentConfig, components, main, planners
from vision_sls.experiments.components import CONTROLLERS, SIMULATORS, ControllerEntry, PerceptionEntry, SimulatorEntry
from vision_sls.experiments.record import coefficients
from vision_sls.experiments.scenarios import make_scenario
from vision_sls.interfaces import IMAGE, INPUTS, Information, Plan, Policy
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator

DOCS = Path(__file__).parents[1] / "docs/code.md"
MODELS = [LightDark_OF, F1Tenth_OF, Unicycle_OF, Turtlebot_OF, Quad10d_OF]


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

    add(planners.PLANNERS, "still", planners.PlannerEntry(Still))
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


@pytest.mark.parametrize(("spec", "value", "message"), [
    (INPUTS, np.zeros((3, 1)), r"inputs of shape \(3, 1\), expected \(3, 2\)"),
    (INPUTS, np.zeros(2), r"of shape \(2,\), expected \(3, 2\)"),
    (INPUTS, np.full((3, 2), None), "of dtype object, expected real"),
    (IMAGE, np.zeros((8, 8), np.uint8), r"of shape \(8, 8\), expected \(any, any, 3\)"),
    (IMAGE, np.zeros((8, 8, 3)), "of dtype float64, expected uint8")])
def test_an_array_that_does_not_fit_is_named(spec, value, message):
    with pytest.raises(ValueError, match=message):
        spec.check("inputs", value, num_envs=3, nu=2)


def test_arrays_that_fit():
    for value in (np.zeros((3, 2)), np.zeros((3, 2), np.float32), np.zeros((3, 2), int)):
        INPUTS.check("inputs", value, num_envs=3, nu=2)
    IMAGE.check("an image", np.zeros((480, 640, 3), np.uint8))


@pytest.mark.parametrize("make", MODELS, ids=lambda make: make.__name__)
def test_the_declared_velocities_are_those_of_the_dynamics(make):
    """Each of x, y, z moves with its velocity, or with the speed along the heading, whether that is a state or an input."""
    model = make()
    model.check()
    names = [[entry.name for entry in part.entries] for part in (model.states, model.inputs)]
    rng = np.random.default_rng(0)
    x, u, nothing = rng.uniform(0.1, 1, model.nx), rng.uniform(0.1, 1, model.nu), np.zeros(model.nw)
    value = dict(zip(names[0] + names[1], [*x, *u], strict=True))
    if "speed" in value:
        value.update(vx=value["speed"] * np.cos(value["heading"]), vy=value["speed"] * np.sin(value["heading"]))
    rate = np.ravel(np.array(model.ode(x, u, nothing)))
    for axis in {"x", "y", "z"} & set(names[0]):
        assert rate[names[0].index(axis)] == pytest.approx(value[f"v{axis}"])


def test_the_humanoid_declares_every_entry():
    """Without its compiled dynamics."""
    assert (len(G1.states), len(G1.inputs)) == (59, 23)
    assert G1.states.entries[6] == ("qw", "1", "world") and G1.states.entries[30] == ("vx", "m/s", "body")


def test_a_model_whose_sizes_disagree_is_an_error():
    model = Unicycle_OF()
    model.C = np.zeros((3, 5))
    with pytest.raises(ValueError, match=r"Unicycle_OF.C of shape \(3, 5\), expected \(3, 4\)"):
        model.check()
    model = Unicycle_OF()
    model.states = coordinates("parking lot", x="m", y="m")
    with pytest.raises(ValueError, match="declares 2 states, but has 4"):
        model.check()
    del model.states
    model.inputs = None
    with pytest.raises(ValueError, match="does not declare its inputs"):
        model.check()


def test_units_have_one_spelling_and_names_are_unique():
    with pytest.raises(ValueError, match="unknown unit of speed 'm/sec'"):
        coordinates("body", speed="m/sec")
    with pytest.raises(ValueError, match="x is given twice"):
        coordinates("world", x="m") + coordinates("body", x="m")


def test_what_a_model_declares_does_not_change_its_stored_plans():
    assert not {"states", "inputs"} & set(coefficients(Unicycle_OF()))


@pytest.mark.parametrize(("entry", "scenario", "message"), [
    # it would drive the car as if its yaw rate and acceleration were velocities
    ({"needs": CONTROLLERS["robust-cbf"].needs}, "parking-lot", r"needs the input vx \[m/s\], vy .* Unicycle_OF is yaw_rate"),
    ({"planner": "straight"}, "parking-lot", "the planner straight needs the input vx"),
    ({"planner": "nominal"}, "light-dark", "needs the planner 'nominal', which this experiment lacks"),
    ({"planner": "mpc"}, "light-dark", "unknown planner of the controller mine 'mpc'"),
    ({"needs": CONTROLLERS["cbf"].needs}, "quadrotor", r"needs the state x .* heading \[rad\].* but that of Quad10d_OF")])
def test_a_controller_on_a_robot_that_it_cannot_drive_is_an_error_before_planning(add, entry, scenario, message):
    add(CONTROLLERS, "mine", ControllerEntry(lambda *arguments: None, OpenLoopPolicy.information, **entry))
    with pytest.raises(ValueError, match=message):
        resolve(scenario=scenario, controller="mine")


def test_velocities_in_the_frame_of_the_robot_are_not_those_of_the_hallway():
    """Same names and units, but the baseline compares them with the distance to the walls."""
    model, needs = F1Tenth_OF(), CONTROLLERS["robust-cbf"].needs
    needs.check("the baseline", model)
    model.inputs = coordinates("body", vx="m/s", vy="m/s")
    with pytest.raises(ValueError, match="in one frame, but F1Tenth_OF has them in body and hallway"):
        needs.check("the baseline", model)


def test_a_camera_of_another_scene_is_an_error_before_planning(monkeypatch):
    monkeypatch.setattr(Unicycle_OF, "states", coordinates("room", x="m", y="m", heading="rad") + coordinates("body", speed="m/s"))
    with pytest.raises(ValueError, match="sensor of the simulator pybullet needs the state x .* in parking lot.* in room"):
        resolve(scenario="parking-lot")
    assert resolve(scenario="parking-lot", simulator="model", perception="model")["simulator"] == "model"


def test_a_robot_may_have_more_states_but_not_other_inputs():
    needs = RobotNeeds(coordinates(None, x="m", y="m"), coordinates(None, vx="m/s"))
    with pytest.raises(ValueError, match="needs the input"):
        needs.check("it", F1Tenth_OF())
    RobotNeeds(needs.states).check("it", F1Tenth_OF())


@pytest.mark.parametrize("make", [
    # mypy finds these too, before running
    lambda: SimulatorEntry(lambda scenario, model: ModelSimulator(model), gives="images"),  # type: ignore[arg-type]
    lambda: PerceptionEntry(lambda scenario, model: ModelSensor(model), takes="picture"),  # type: ignore[arg-type]
    lambda: PerceptionEntry(lambda scenario, model: ModelSensor(model), "state", measures="states"),  # type: ignore[arg-type]
    lambda: Information(measures="y")])  # type: ignore[arg-type]
def test_a_misspelled_name_is_an_error_when_it_is_written(make):
    with pytest.raises(ValueError, match="unknown .* choose from"):
        make()


def test_a_component_with_other_methods_is_named():
    class NoReset:
        information = Information()

        def act(self, observations):
            return observations

    class OtherReset(NoReset):
        def reset(self):
            pass

    class MoreOptions(NoReset):
        def reset(self, env_ids, seed=0):
            pass

    with pytest.raises(ValueError, match="the controller mine has no reset: see Policy"):
        implements("the controller mine", NoReset(), Policy)
    assert isinstance(OtherReset(), Policy)  # which looks at the names only
    with pytest.raises(ValueError, match=r"reset must take \(env_ids\)"):
        implements("the controller mine", OtherReset(), Policy)
    implements("the controller mine", MoreOptions(), Policy)


def zero_plan(nx, nu, ny, N):
    x, u, y = ((N + 1) * size for size in (nx, nu, ny))
    return {"nominal_x": np.zeros((nx, N + 1)), "nominal_u": np.zeros((nu, N)), "Phi_xx": np.eye(x), "Phi_ux": np.zeros((u, x)),
            "Phi_xy": np.zeros((x, y)), "Phi_uy": np.zeros((u, y))}


def test_a_plan_whose_arrays_disagree_is_an_error():
    parts = zero_plan(2, 2, 2, 5)
    assert Plan(**parts).ny == 2
    for name, value in (("nominal_x", np.zeros((2, 5))), ("Phi_ux", np.zeros((10, 12))), ("nominal_u", np.zeros(5))):
        with pytest.raises(ValueError, match=f"the plan has {name} of shape"):
            Plan(**{**parts, name: value})


@pytest.mark.parametrize(("sizes", "message"), [((4, 2, 2, 20), "4 states, the experiment 2"), ((2, 2, 2, 19), "19 steps, the experiment 20")])
def test_a_plan_of_another_robot_is_an_error(sizes, message):
    config = ExperimentConfig("light-dark", rollouts=1)
    with pytest.raises(ValueError, match=message):
        components.build(make_scenario(config), config, Plan(**zero_plan(*sizes)))


def test_a_network_for_another_measurement_matrix_is_an_error(add):
    class Trained(ModelSensor):
        C = np.eye(2)

    add(components.PERCEPTIONS, "trained", PerceptionEntry(lambda scenario, model: Trained(model), takes="state"))
    config = ExperimentConfig("light-dark", rollouts=1, perception="trained")
    plan = Plan(**zero_plan(2, 2, 2, 20))
    components.build(make_scenario(config), config, plan)
    for C, message in ((np.array([[1.0, 0.1], [0.0, 1.0]]), "another C than the planner's: they differ by up to 0.1"),
                       (np.eye(3), "trained for a C of shape")):
        Trained.C = C
        with pytest.raises(ValueError, match=message):
            components.build(make_scenario(config), config, plan)


def test_disturbances_and_starts_of_another_size_are_errors():
    m, plan = LightDark_OF(), Plan(**zero_plan(2, 2, 2, 5))
    arguments = 5, OpenLoopPolicy(plan, 1)
    with pytest.raises(ValueError, match="the sampler returned process disturbances of shape"):
        Evaluator(m, None).simulate(*arguments, [np.zeros(2)], [Disturbance(np.zeros((1, 5)), np.zeros((2, 5)))],
                                    ModelSimulator(m), ModelSensor(m))
    with pytest.raises(ValueError, match="initial states of shape"):  # numpy would give both states this number
        Evaluator(m, None).simulate(*arguments, [np.zeros(1)], [Disturbance(np.zeros((2, 5)), np.zeros((2, 5)))],
                                    ModelSimulator(m), ModelSensor(m))


def test_a_video_without_a_scene_is_an_error_before_planning(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["light-dark", "--video", "--output", str(tmp_path)])
    assert "no scene for --video" in capsys.readouterr().err and not list(tmp_path.iterdir())
