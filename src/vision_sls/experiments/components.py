"""The controllers, simulators and perceptions that a configuration can name, and how it puts them together.

Each kind has one dictionary, with all its names and what each component needs and gives. To add a component, add an entry.
docs/code.md tells why these are dictionaries and not a registry with decorators.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vision_sls.contracts import ANY_ROBOT, Array, RobotNeeds, coordinates, implements, one_of
from vision_sls.control import OpenLoopPolicy, SLSPolicy
from vision_sls.control.cbf import LearnedCBFPolicy
from vision_sls.control.robust_cbf import RobustCBFPolicy
from vision_sls.evaluation import Sampler
from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.planners import PLANNERS, ExperimentPlanner, always, has_cbf_planner, nominal_planner
from vision_sls.experiments.record import describe_problem, plan_settings
from vision_sls.experiments.scenarios import DISTURBANCES, Scenario, make_scenario
from vision_sls.interfaces import MEASURES, SENSED, Information, Measured, Perception, Plan, Policy, Sensed, Simulator
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator, true_model

ROOT = Path(__file__).resolve().parents[3]  # the repository: scenes and networks are in expe/<scenario>
CBF_NETWORK = ROOT / "expe/learned_cbf/checkpoints/distance.pt"
LOCAL_NETWORKS = ROOT / "expe/rendering/checkpoints"
SAME_MATRIX = 1e-6  # the models have the C of their networks with 8 digits
POSITION = RobotNeeds(coordinates(None, x="m", y="m"))  # obstacles are circles in the plane


@dataclass(frozen=True)
class ControllerEntry:
    # from the experiment, the plan, the number of environments and the simulator, whose camera a policy may use as a renderer
    make: Callable[[Scenario, Plan, int, Simulator], Policy]
    information: Information  # of the policy, so that a wrong combination is an error before anything is planned
    planner: str = "sls"  # which plan the policy gets, a name in PLANNERS
    needs: RobotNeeds = ANY_ROBOT  # entries of the state or the input that the policy finds by their place
    available: Callable[[Scenario], bool] = always  # whether a scenario has what the component needs


@dataclass(frozen=True)
class SimulatorEntry:
    make: Callable[[Scenario, Any], Simulator]  # from the experiment and the simulated robot's model
    gives: Sensed  # what observe returns
    available: Callable[[Scenario], bool] = always

    def __post_init__(self) -> None:
        one_of("gives", self.gives, SENSED)


@dataclass(frozen=True)
class PerceptionEntry:
    make: Callable[[Scenario, Any], Perception]  # from the experiment and the simulated robot's model
    takes: Sensed  # what the simulator has to give
    measures: Measured = "output"  # the C x of the planner's model, or "state", as in Information.measures
    available: Callable[[Scenario], bool] = always

    def __post_init__(self) -> None:
        one_of("takes", self.takes, SENSED)
        one_of("measures", self.measures, MEASURES)


def assets(scenario: Scenario) -> Path:
    if scenario.assets is None:
        raise ValueError("this experiment has no scene or network files")
    folder = ROOT / "expe" / scenario.assets
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found: images need a checkout of the repository")
    return folder


# what a scenario has to have

def renders_images(scenario: Scenario) -> bool:
    return scenario.camera is not None and scenario.camera.gives == "image"


def has_lidar(scenario: Scenario) -> bool:
    return scenario.camera is not None and scenario.camera.gives == "scan"


def sees_images(scenario: Scenario) -> bool:
    return scenario.network is not None and renders_images(scenario)


def sees_scans(scenario: Scenario) -> bool:
    return scenario.network is not None and has_lidar(scenario)


def has_state_network(scenario: Scenario) -> bool:
    return scenario.state_network is not None


def has_cbf_target(scenario: Scenario) -> bool:
    return scenario.cbf_target is not None


def camera(scenario: Scenario) -> Any:
    """The scenario's PyBullet camera, from its scene files if it has any."""
    if scenario.camera is None or not renders_images(scenario):
        raise ValueError("this experiment has no PyBullet scene")
    return scenario.camera.make(assets(scenario) if scenario.assets else None)


def _pybullet(scenario: Scenario, model: Any) -> Simulator:
    """The model's equations; the sensor is a camera in a rendered scene."""
    return ModelSimulator(model, camera=camera(scenario))


def _lidar(scenario: Scenario, model: Any) -> Simulator:
    """The model's equations; the sensor measures the distances to the walls of the hallway."""
    assert scenario.camera is not None  # see available
    return ModelSimulator(model, camera=scenario.camera.make(assets(scenario)))


def _network(scenario: Scenario, model: Any) -> Perception:
    assert scenario.network is not None  # see available
    return scenario.network(assets(scenario), scenario.model)


def _local_network(scenario: Scenario, model: Any) -> Perception:
    """The same, with a head trained on the images of this computer: see expe/rendering."""
    assert scenario.network is not None  # see available
    checkpoint = LOCAL_NETWORKS / f"{scenario.assets}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{checkpoint} not found: train it with expe/rendering/train_head.py")
    return scenario.network(assets(scenario), scenario.model, checkpoint)


def _state_network(scenario: Scenario, model: Any) -> Perception:
    """Trained to measure the state itself instead of the planner's C x."""
    assert scenario.state_network is not None  # see available
    return scenario.state_network(assets(scenario))


def _torch_sls(scenario: Scenario, plan: Plan, num_envs: int, simulator: Simulator) -> Policy:
    """The same on a GPU, if there is one."""
    from vision_sls.control.torch_sls import TorchSLSPolicy  # only when asked for: torch is optional

    return TorchSLSPolicy(plan, scenario.model.C, num_envs)


def _cbf(scenario: Scenario, plan: Plan, num_envs: int, simulator: Simulator) -> Policy:
    """The learned CBF baseline."""
    from vision_sls.control.torch_sls import default_device
    from vision_sls.perception.distance import DistanceNetwork, ObstacleDistance
    device = default_device()
    distance = ObstacleDistance(simulator.camera, DistanceNetwork.load(CBF_NETWORK, device), device)  # type: ignore[attr-defined]
    return LearnedCBFPolicy(plan, scenario.model, nominal_planner(scenario), distance, num_envs)


def _robust_cbf(scenario: Scenario, **options: float) -> Policy:
    assert scenario.cbf_target is not None  # see available
    m = scenario.model
    return RobustCBFPolicy((-m.g[m.nx + m.nu], m.g[0]), scenario.cbf_target, m.g[m.nx : m.nx + m.nu], **options)


SIMULATORS: dict[str, SimulatorEntry] = {
    # the model's equations; the sensor gives the state
    "model": SimulatorEntry(lambda scenario, model: ModelSimulator(model), gives="state"),
    # the same; the sensor is a camera in a rendered scene
    "pybullet": SimulatorEntry(_pybullet, gives="image", available=renders_images),
    # the same; the sensor measures the distances to the walls of the hallway
    "lidar": SimulatorEntry(_lidar, gives="scan", available=has_lidar),
}
PERCEPTIONS: dict[str, PerceptionEntry] = {
    # the model's measurement equation
    "model": PerceptionEntry(lambda scenario, model: ModelSensor(model), takes="state"),
    # DINOv2 and a trained head
    "dino": PerceptionEntry(_network, takes="image", available=sees_images),
    # the same, with a head trained on the images of this computer: see expe/rendering
    "dino-local": PerceptionEntry(_local_network, takes="image", available=sees_images),
    # a trained network
    "lidar": PerceptionEntry(_network, takes="scan", available=sees_scans),
    # the same, trained to measure the state itself instead of the planner's C x
    "lidar-state": PerceptionEntry(_state_network, takes="scan", measures="state", available=has_state_network),
}
CONTROLLERS: dict[str, ControllerEntry] = {
    "sls": ControllerEntry(lambda scenario, plan, num_envs, _: SLSPolicy(plan, scenario.model.C, num_envs), SLSPolicy.information),
    # the same on a GPU, if there is one
    "sls-torch": ControllerEntry(_torch_sls, SLSPolicy.information),
    "open-loop": ControllerEntry(lambda scenario, plan, num_envs, _: OpenLoopPolicy(plan, num_envs), OpenLoopPolicy.information),
    # the learned CBF baseline
    "cbf": ControllerEntry(_cbf, LearnedCBFPolicy.information, planner="nominal", needs=LearnedCBFPolicy.needs,
                           available=has_cbf_planner),
    # the baseline of the F1/10 car
    "robust-cbf": ControllerEntry(lambda scenario, *_: _robust_cbf(scenario), RobustCBFPolicy.information,
                                  planner="straight", needs=RobustCBFPolicy.needs, available=has_cbf_target),
    # the same, but it trusts its measurements
    "vanilla-cbf": ControllerEntry(lambda scenario, *_: _robust_cbf(scenario, margin=0.0), RobustCBFPolicy.information,
                                   planner="straight", needs=RobustCBFPolicy.needs, available=has_cbf_target),
}


def resolve(scenario: Scenario, config: ExperimentConfig) -> dict[str, str]:
    """Names of the controller, simulator and perception: those of the configuration, else of the experiment.

    Raises ValueError if the scenario lacks one of them, or if they do not fit together, before anything is planned.
    """
    names = {"controller": config.controller, "simulator": config.simulator or scenario.simulator,
             "perception": config.perception or scenario.perception}
    entries: tuple[tuple[str, dict[str, Any]], ...] = (
        ("controller", CONTROLLERS), ("simulator", SIMULATORS), ("perception", PERCEPTIONS))
    for kind, known in entries:
        if names[kind] not in known:
            raise ValueError(f"unknown {kind} {names[kind]!r}, choose from {', '.join(known)}")
        if not known[names[kind]].available(scenario):
            raise ValueError(f"{config.scenario} has no {kind} {names[kind]!r}")
    check_contract(**names)
    check_robot(scenario, **names)
    if config.disturbance is not None and config.disturbance not in DISTURBANCES:
        raise ValueError(f"unknown disturbance {config.disturbance!r}, choose from {', '.join(DISTURBANCES)}")
    return names


def check_contract(controller: str, simulator: str, perception: str) -> None:
    """Raise ValueError unless the simulator and the perception give the controller what its information declares."""
    needs, gives, sensor = CONTROLLERS[controller].information, SIMULATORS[simulator].gives, PERCEPTIONS[perception]
    if "measurement" in needs.observes:
        if sensor.takes != gives:
            raise ValueError(f"the perception {perception} takes {sensor.takes}s, but the simulator {simulator} gives {gives}s")
        if sensor.measures != needs.measures:
            raise ValueError(f"the controller {controller} needs measurements of the {needs.measures}, but the perception "
                             f"{perception} measures the {sensor.measures}")
    if ("image" in needs.observes or "renderer" in needs.knows) and gives != "image":
        raise ValueError(f"the controller {controller} needs images, but the simulator {simulator} gives {gives}s")


def check_robot(scenario: Scenario, controller: str, simulator: str, perception: str) -> None:
    """Raise ValueError unless the robot has the states and inputs that each component finds by their place."""
    entry = CONTROLLERS[controller]
    one_of(f"planner of the controller {controller}", entry.planner, list(PLANNERS))
    planner = PLANNERS[entry.planner]
    if not planner.available(scenario):
        raise ValueError(f"the controller {controller} needs the planner {entry.planner!r}, which this experiment lacks")
    entry.needs.check(f"the controller {controller}", scenario.model)
    planner.needs.check(f"the planner {entry.planner}", scenario.model)
    if SIMULATORS[simulator].gives != "state" and scenario.camera is not None:
        scenario.camera.needs.check(f"the sensor of the simulator {simulator}", scenario.model)
    if scenario.obstacles:
        POSITION.check("an experiment with obstacles", scenario.model)


def planner_name(config: ExperimentConfig) -> str:
    return CONTROLLERS[config.controller].planner


def make_planner(scenario: Scenario, config: ExperimentConfig) -> ExperimentPlanner:
    """The one that the controller names."""
    return PLANNERS[planner_name(config)].make(scenario, config)


def settings_of(config: ExperimentConfig) -> dict[str, Any]:
    """All that the plan of this configuration depends on, see record.plan_settings."""
    scenario = make_scenario(config)
    return plan_settings(make_planner(scenario, config).settings(), describe_problem(scenario, config))


def disturbance(scenario: Scenario, config: ExperimentConfig) -> Sampler:
    """The disturbances of the rollouts: those the configuration names, else the scenario's."""
    if config.disturbance is not None:
        return DISTURBANCES[config.disturbance]
    if scenario.sample is None:
        raise ValueError(f"{config.scenario} has no disturbances for rollouts, choose one with --disturbance")
    return scenario.sample


def check_matrix(who: str, perception: Perception, C: np.ndarray) -> None:
    """Raise ValueError if a perception tells for which C it was trained, and that is not the planner's."""
    trained = getattr(perception, "C", None)
    if trained is not None:
        Array(C.shape).check(f"{who} was trained for a C", trained)
        if (gap := float(np.abs(trained - C).max())) > SAME_MATRIX:
            raise ValueError(f"{who} was trained for another C than the planner's: they differ by up to {gap:.2g}")


def build(scenario: Scenario, config: ExperimentConfig, plan: Plan) -> tuple[Policy, Simulator, Perception]:
    """The components of the rollouts, with a policy for config.rollouts environments. The simulated robot takes the
    coefficients of config.true_model.

    Raises ValueError if a component does not have the methods of its interface, or if the plan or the perception was made
    for another model.
    """
    names = resolve(scenario, config)
    m = scenario.model
    for what, planned, expected in (("states", len(plan.nominal_x), m.nx), ("inputs", len(plan.nominal_u), m.nu),
                                    ("measurements", plan.ny, m.ny), ("steps", plan.horizon, scenario.N)):
        if planned != expected:
            raise ValueError(f"the plan has {planned} {what}, the experiment {expected}")
    model = true_model(m, config.true_model)
    simulator = SIMULATORS[names["simulator"]].make(scenario, model)
    try:
        entry = CONTROLLERS[names["controller"]]
        implements(f"the simulator {names['simulator']}", simulator, Simulator)
        controller = entry.make(scenario, plan, config.rollouts, simulator)
        implements(f"the controller {names['controller']}", controller, Policy)
        if controller.information != entry.information:
            raise ValueError(f"the controller {names['controller']} has the entry {entry.information}, but the policy "
                             f"declares {controller.information}")
        perception = PERCEPTIONS[names["perception"]].make(scenario, model)
        implements(f"the perception {names['perception']}", perception, Perception)
        check_matrix(f"the perception {names['perception']}", perception, np.asarray(m.C))
    except BaseException:
        simulator.close()
        raise
    return controller, simulator, perception
