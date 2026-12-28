"""The registry: which policy (controller), simulator and perception a configuration names. Add new ones here."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from vision_sls.control import OpenLoopPolicy, SLSPolicy
from vision_sls.control.cbf import LearnedCBFPolicy, NominalPlanner
from vision_sls.control.robust_cbf import RobustCBFPolicy
from vision_sls.evaluation import Sampler
from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.scenarios import DISTURBANCES, Scenario
from vision_sls.interfaces import Perception, Plan, Policy, Simulator
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator, true_model

ROOT = Path(__file__).resolve().parents[3]  # the repository: scenes and networks are in expe/<scenario>
CBF_NETWORK = ROOT / "expe/learned_cbf/checkpoints/distance.pt"
LOCAL_NETWORKS = ROOT / "expe/rendering/checkpoints"


def assets(scenario: Scenario) -> Path:
    if scenario.assets is None:
        raise ValueError("this experiment has no scene or network files")
    folder = ROOT / "expe" / scenario.assets
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found: images need a checkout of the repository")
    return folder


def camera(scenario: Scenario) -> Any:
    """The scenario's PyBullet camera, from its scene files if it has any."""
    if scenario.camera is None or scenario.simulator == "lidar":
        raise ValueError("this experiment has no PyBullet scene")
    return scenario.camera(assets(scenario) if scenario.assets else None)


def _pybullet(scenario: Scenario, model: Any) -> Simulator:
    return ModelSimulator(model, camera=camera(scenario))


def _lidar(scenario: Scenario, model: Any) -> Simulator:
    assert scenario.camera is not None  # see resolve
    return ModelSimulator(model, camera=scenario.camera(assets(scenario)))


def _network(scenario: Scenario, model: Any) -> Perception:
    if scenario.network is None:
        raise ValueError("this experiment has no perception network")
    return scenario.network(assets(scenario), scenario.model)


def _local_network(scenario: Scenario, model: Any) -> Perception:
    assert scenario.network is not None  # see resolve
    checkpoint = LOCAL_NETWORKS / f"{scenario.assets}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{checkpoint} not found: train it with expe/rendering/train_head.py")
    return scenario.network(assets(scenario), scenario.model, checkpoint)


def _state_network(scenario: Scenario, model: Any) -> Perception:
    assert scenario.state_network is not None  # see resolve
    return scenario.state_network(assets(scenario))


# from the experiment and the simulated robot's model
SIMULATORS: dict[str, Callable[[Scenario, Any], Simulator]] = {
    "model": lambda scenario, model: ModelSimulator(model),  # the model's equations, observes the state
    "pybullet": _pybullet,  # the model's equations, observes a rendered image
    "lidar": _lidar,  # the model's equations, observes the distances to the walls of the hallway
}
PERCEPTIONS: dict[str, Callable[[Scenario, Any], Perception]] = {
    "model": lambda scenario, model: ModelSensor(model),  # the model's measurement equation
    "dino": _network,  # DINOv2 and a trained head, on images
    "dino-local": _local_network,  # the same, with a head trained on the images of this computer: see expe/rendering
    "lidar": _network,  # a trained network, on LiDAR scans
    "lidar-state": _state_network,  # the same, trained to measure the state itself instead of the planner's C x
}


def _torch_sls(scenario: Scenario, plan: Plan, num_envs: int, simulator: Simulator) -> Policy:
    from vision_sls.control.torch_sls import TorchSLSPolicy  # only when asked for: torch is optional

    return TorchSLSPolicy(plan, scenario.model.C, num_envs)


def _nominal_planner(scenario: Scenario) -> NominalPlanner:
    assert scenario.cbf_planner is not None and scenario.xG is not None  # see resolve
    return NominalPlanner(scenario.model, scenario.N, scenario.xG, scenario.obstacles, **scenario.cbf_planner)


def _cbf(scenario: Scenario, plan: Plan, num_envs: int, simulator: Simulator) -> Policy:
    from vision_sls.control.torch_sls import default_device
    from vision_sls.perception.distance import DistanceNetwork, ObstacleDistance
    device = default_device()
    distance = ObstacleDistance(simulator.camera, DistanceNetwork.load(CBF_NETWORK, device), device)  # type: ignore[attr-defined]
    return LearnedCBFPolicy(plan, scenario.model, _nominal_planner(scenario), distance, num_envs)


def _robust_cbf(scenario: Scenario, **options: float) -> Policy:
    assert scenario.cbf_target is not None  # see resolve
    m = scenario.model
    return RobustCBFPolicy((-m.g[m.nx + m.nu], m.g[0]), scenario.cbf_target, m.g[m.nx : m.nx + m.nu], **options)


# from the experiment, the plan, the number of environments and the simulator, whose camera a policy may use as a
# renderer; see interfaces.Policy
CONTROLLERS: dict[str, Callable[[Scenario, Plan, int, Simulator], Policy]] = {
    "sls": lambda scenario, plan, num_envs, _: SLSPolicy(plan, scenario.model.C, num_envs),
    "sls-torch": _torch_sls,  # the same on a GPU, if there is one
    "open-loop": lambda scenario, plan, num_envs, _: OpenLoopPolicy(plan, num_envs),
    "cbf": _cbf,  # the learned CBF baseline
    "robust-cbf": lambda scenario, *_: _robust_cbf(scenario),  # the baseline of the F1/10 car
    "vanilla-cbf": lambda scenario, *_: _robust_cbf(scenario, margin=0.0),  # the same, but it trusts its measurements
}


def _nominal_plan(scenario: Scenario) -> Plan:
    """A nominal trajectory without feedback."""
    solution = _nominal_planner(scenario).solve(scenario.x0)
    if solution is None:
        raise ValueError("IPOPT finds no nominal trajectory")
    return _without_feedback(scenario, *solution)


def _straight_plan(scenario: Scenario) -> Plan:
    """At constant speed from the start to the goal, for a model whose first inputs are its velocity."""
    assert scenario.xG is not None
    share = np.linspace(0, 1, scenario.N + 1)
    states = scenario.x0[:, None] + (scenario.xG - scenario.x0)[:, None] * share
    velocity = (scenario.xG - scenario.x0)[: scenario.model.nu] / (scenario.N * scenario.model.dt)
    return _without_feedback(scenario, states, np.tile(velocity[:, None], scenario.N))


def _without_feedback(scenario: Scenario, x: np.ndarray, u: np.ndarray) -> Plan:
    states, inputs, measurements = ((scenario.N + 1) * size for size in (scenario.model.nx, scenario.model.nu, scenario.model.ny))
    return Plan(x, u, np.eye(states), np.zeros((inputs, states)), np.zeros((states, measurements)),
                np.zeros((inputs, measurements)))


# controllers that make their own plan, and need none of ours
OWN_PLAN: dict[str, Callable[[Scenario], Plan]] = {
    "cbf": _nominal_plan, "robust-cbf": _straight_plan, "vanilla-cbf": _straight_plan}


def resolve(scenario: Scenario, config: ExperimentConfig) -> dict[str, str]:
    """Names of the controller, simulator and perception: those of the configuration, else of the experiment."""
    names = {"controller": config.controller, "simulator": config.simulator or scenario.simulator,
             "perception": config.perception or scenario.perception}
    for kind, registry in (("controller", CONTROLLERS), ("simulator", SIMULATORS), ("perception", PERCEPTIONS)):
        if names[kind] not in registry:
            raise ValueError(f"unknown {kind} {names[kind]!r}, choose from {', '.join(registry)}")
    for kind, default in (("simulator", scenario.simulator), ("perception", scenario.perception)):
        if names[kind] != "model" and names[kind].startswith("lidar") != (default == "lidar"):
            raise ValueError(f"{config.scenario} has no {kind} {names[kind]!r}")
    if names["perception"].startswith("lidar") and names["simulator"] != "lidar":
        raise ValueError(f"the perception {names['perception']} needs the simulator lidar")
    if (names["controller"] in ("robust-cbf", "vanilla-cbf")) != (names["perception"] == "lidar-state"):
        raise ValueError("the controllers robust-cbf and vanilla-cbf, and only they, need the perception lidar-state")
    if names["perception"] == "dino-local" and scenario.perception != "dino":
        raise ValueError(f"{config.scenario} has no perception through DINOv2")
    if names["controller"] == "cbf" and (scenario.cbf_planner is None or names["simulator"] != "pybullet"):
        raise ValueError("the controller cbf is for the parking lot, with the simulator pybullet")
    if config.disturbance is not None and config.disturbance not in DISTURBANCES:
        raise ValueError(f"unknown disturbance {config.disturbance!r}, choose from {', '.join(DISTURBANCES)}")
    return names


def disturbance(scenario: Scenario, config: ExperimentConfig) -> Sampler:
    """The disturbances of the rollouts: those the configuration names, else the scenario's."""
    if config.disturbance is not None:
        return DISTURBANCES[config.disturbance]
    if scenario.sample is None:
        raise ValueError(f"{config.scenario} has no disturbances for rollouts, choose one with --disturbance")
    return scenario.sample


def build(scenario: Scenario, config: ExperimentConfig, plan: Plan) -> tuple[Policy, Simulator, Perception]:
    """The components of the rollouts, with a policy for config.rollouts environments. The simulated robot takes the
    coefficients of config.true_model."""
    names = resolve(scenario, config)
    model = true_model(scenario.model, config.true_model)
    simulator = SIMULATORS[names["simulator"]](scenario, model)
    try:
        controller = CONTROLLERS[names["controller"]](scenario, plan, config.rollouts, simulator)
        perception = PERCEPTIONS[names["perception"]](scenario, model)
    except BaseException:
        simulator.close()
        raise
    return controller, simulator, perception
