"""The experiments: model, problem and solver options of each, and the scene and network that test them."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from vision_sls.contracts import ANY_ROBOT, RobotNeeds, coordinates, one_of
from vision_sls.evaluation import Disturbance, Sampler, unit
from vision_sls.experiments.config import VARIANTS, ExperimentConfig
from vision_sls.interfaces import SENSED, Sensed
from vision_sls.solver.config import SolverConfig
from vision_sls.solver.SCP_OF_SLS import SCP_OF_SLS


@dataclass(frozen=True)
class Camera:
    """The sensor of a scene: what it gives at a state, and which entries of the state it reads."""

    make: Callable[..., Any]  # from the assets folder (or None), a function of the state
    needs: RobotNeeds = ANY_ROBOT  # with the frame in which the scene was built
    gives: Sensed = "image"

    def __post_init__(self) -> None:
        one_of("sensor", self.gives, SENSED)


@dataclass(frozen=True)
class Scenario:
    model: Any
    N: int  # horizon
    Q: np.ndarray
    R: np.ndarray
    Qf: np.ndarray
    regularization: tuple[float, float, float]  # Q_reg, R_reg, Q_reg_f
    x0: np.ndarray
    plan_name: str  # file names, followed by the variant and index
    xG: np.ndarray | None = None
    obstacles: tuple[tuple[np.ndarray, float], ...] = ()
    solver: dict[str, Any] = field(default_factory=dict)
    position_dims: int = 2  # states that have to reach the goal region
    sample: Sampler | None = None  # disturbances of the rollouts
    default_names: tuple[str, str] | None = None  # plan and rollouts of variant ours, index 0, if not as usual
    needs_convergence: bool = True
    simulate_after_planning: bool = False
    rollouts_start_at_plan: bool = False  # at the plan's first state, else at x0; they differ by the solver's tolerance
    plot: bool = True
    # the rollouts by default, see vision_sls.experiments.components
    simulator: str = "model"
    perception: str = "model"
    assets: str | None = None  # folder in expe with the scene and network files
    camera: Camera | None = None
    network: Callable[..., Any] | None = None  # from the assets, the planner's model and maybe a checkpoint, a perception
    state_network: Callable[[Path], Any] | None = None  # from the assets, a perception that measures the state itself
    noise_bound: Callable[[Path], Any] | None = None  # from a file, a noise bound that the model can take instead of its own
    cbf_planner: dict[str, np.ndarray] | None = None  # of the learned CBF baseline: Q, R, Qf, guess of NominalPlanner
    cbf_target: np.ndarray | None = None  # of the baseline RobustCBFPolicy: the position it drives to

    def solver_config(self, config: ExperimentConfig) -> SolverConfig:
        known = [option.name for option in fields(SolverConfig)]
        if unknown := sorted(set(config.solver) - set(known)):
            raise ValueError(f"unknown solver option {', '.join(unknown)}: choose from {', '.join(known)}")
        defaults = {"verbose": False, "save_it_data": False}
        return SolverConfig(**{**defaults, **self.solver, **VARIANTS[config.variant], **config.solver})

    def make_solver(self, config: ExperimentConfig) -> SCP_OF_SLS:
        Q_reg, R_reg, Q_reg_f = self.regularization
        states, inputs = np.eye(self.model.nx), np.eye(self.model.nu)
        return SCP_OF_SLS(self.N, self.Q, self.R, self.model, self.Qf, Q_reg * states, R_reg * inputs, Q_reg_f * states,
                          obstacles=self.obstacles, config=self.solver_config(config))

    def file_names(self, config: ExperimentConfig, planner: str = "sls") -> tuple[str, str]:
        """Plan and rollouts, without extension. Rollouts with other components or coefficients than the default
        ones have them in their name, and do not replace those of the paper."""
        if self.default_names and config.variant == "ours" and config.index == 0:
            plan, rollouts = self.default_names
        else:
            run = f"{config.index}" if config.variant == "ours" else f"{config.variant}_{config.index}"
            plan, rollouts = f"{self.plan_name}_{run}", f"rollout_{run}"
        if config.noise_bound:  # another plan than with the bound of the paper
            plan, rollouts = (f"{name}_{Path(config.noise_bound).stem}" for name in (plan, rollouts))
        if planner != "sls":
            plan = f"{plan}_{planner}"
        chosen = ((config.controller, "sls"), (config.simulator, self.simulator), (config.perception, self.perception),
                  (config.disturbance, None))
        parts = [name for name, default in chosen if name is not None and name != default]
        if config.true_model:
            parts.append("true-" + short_hash(config.true_model))
        return plan, "_".join([rollouts, *parts])


def short_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:8]


def light_dark(index: int = 0) -> Scenario:
    from vision_sls.dyn.light_dark_of import LightDark_OF

    starts = [(x, y) for y in (2, 3, 2.5) for x in (0, 1, 2, -1, -0.5)]
    m = LightDark_OF()
    return Scenario(model=m, N=20, Q=np.eye(m.nx), R=np.eye(m.nu), Qf=50 * np.eye(m.nx), regularization=(1e4, 1e4, 1e4),
                    x0=np.array(starts[index]), solver={"H_reg_coef": 1e-6}, sample=sample_light_dark,
                    simulate_after_planning=True, plan_name="light-dark", default_names=("light-dark", "rollout"))


# state, its disturbance, measurement, its noise: the first rollouts, constant over time
LIGHT_DARK_WORST_CASES = (
    (0, -1, 0, -1), (1, -1, 1, -1), (0, 1, 0, 1), (1, 1, 1, 1), (0, 1, 0, -1), (1, 1, 1, -1), (0, -1, 0, 1), (1, -1, 1, 1),
    (0, -1, 1, -1), (0, -1, 1, -1), (0, 1, 1, 1), (0, 1, 1, 1), (1, 1, 0, -1), (1, 1, 0, -1), (1, -1, 0, 1), (1, -1, 0, 1),
)


def sample_light_dark(m, N: int, rng: np.random.RandomState, rollout: int) -> Disturbance:
    initial = unit(rng.random(m.nx) - 0.5)
    process, sensor = rng.random((m.nx, N)) - 0.5, rng.random((m.ny, N)) - 0.5
    process /= np.linalg.norm(process, axis=0)
    sensor /= np.linalg.norm(sensor, axis=0)
    if rollout < len(LIGHT_DARK_WORST_CASES):
        state, w, measurement, v = LIGHT_DARK_WORST_CASES[rollout]
        process[state], sensor[measurement] = w, v
    return Disturbance(process, sensor, initial)


def sample_worst_cases_first(m, N: int, rng: np.random.RandomState, rollout: int) -> Disturbance:
    """Push each state down, then up, for the whole horizon. Then random directions. The noise comes from the sensor."""
    process = np.zeros((m.nx, N))
    if rollout < 2 * m.nx:
        process[rollout % m.nx] = -1.0 if rollout < m.nx else 1.0
    else:
        process = np.column_stack([unit(rng.random(m.nx) - 0.5) for _ in range(N)])
    return Disturbance(process, np.zeros((m.ny, N)))


def sample_uniform(m, N: int, rng: np.random.RandomState, rollout: int) -> Disturbance:
    """Random directions at every step, for the state and the sensor; the planned initial state."""
    process, sensor = rng.random((m.nx, N)) - 0.5, rng.random((m.ny, N)) - 0.5
    return Disturbance(process / np.linalg.norm(process, axis=0, keepdims=True),
                       sensor / np.linalg.norm(sensor, axis=0, keepdims=True))


def sample_one_state_down(m, N: int, rng: np.random.RandomState, rollout: int) -> Disturbance:
    """Rollout k pushes state k down for the whole horizon; random directions for the sensor."""
    process = np.zeros((m.nx, N))
    if rollout < m.nx:
        process[rollout] = -1.0
    sensor = np.column_stack([unit(rng.random(m.ny) - 0.5) for _ in range(N)])
    return Disturbance(process, sensor)


# disturbance models of the rollouts, by name; each scenario has its own default
DISTURBANCES: dict[str, Sampler] = {
    "light-dark": sample_light_dark,
    "worst-cases-first": sample_worst_cases_first,
    "uniform": sample_uniform,
    "one-state-down": sample_one_state_down,
}


PARKING_GOALS = {  # goal, then smallest and largest final position
    "entry": ((0.25, 0.5), (0.0, 0.35), (0.45, 0.65)),
    "center": ((0.0, 0.0), (-0.2, -0.2), (0.2, 0.2)),
    "top": ((0.0, 1.5), (-0.2, 1.3), (0.2, 1.7)),
    "bottom": ((0.0, -1.25), (-0.2, -1.45), (0.2, -1.05)),
}
PARKING_OFFSET = np.array([3., 0., 0., 0.])  # from the planner's coordinates to those of the scene and network


def parking_camera(assets: Path) -> Any:
    from vision_sls.simulation.pybullet_scenes import ParkingLotCamera

    return ParkingLotCamera(assets, PARKING_OFFSET)


PARKING_CAMERA = Camera(parking_camera, RobotNeeds(coordinates("parking lot", x="m", y="m", heading="rad")))


def parking_network(assets: Path, model: Any, checkpoint: Path | None = None) -> Any:
    from vision_sls.perception.dino import DinoPerception

    return DinoPerception.parking_lot(assets, model.C, PARKING_OFFSET, checkpoint=checkpoint)


PARKING_TASKS = (  # x, y, heading, goal
    (-2.1, -1.75, np.pi / 2, "entry"), (-2.5, -1.5, 0.0, "center"), (-2.5, -1.0, 0.0, "center"),
    (-2.0, 1.5, 0.0, "center"), (-1.25, 1.2, 0.0, "center"), (-0.75, 1.75, -np.pi / 2, "center"),
    (-1.5, -1.75, np.pi / 2, "center"), (-2.5, 0.0, np.pi * 0.35, "top"), (-2.5, 0.5, np.pi / 4, "top"),
    (-2.5, 1.0, 0.0, "top"), (-2.75, 1.25, np.pi / 4, "top"), (-2.0, -1.5, 0.0, "bottom"),
    (-2.5, -1.5, 0.0, "bottom"), (-2.25, -0.75, 0.0, "bottom"), (-2.2, -0.6, 0.6, "center"),
)


def parking_lot(index: int = 0) -> Scenario:
    from vision_sls.dyn.unicycle_of_perception import Unicycle_OF

    x, y, heading, goal = PARKING_TASKS[index]
    target, lowest, highest = PARKING_GOALS[goal]
    m = Unicycle_OF()
    m.dt = 0.15
    turn = 2 * np.pi
    # x, y, heading, speed, then turning rate and acceleration
    m.g = np.array([0.5, 1.9, turn, 2.0, np.pi, 4.0, 3.5, 2.0, turn, 1.0, np.pi, 4.0])
    m.gf = np.concatenate([highest, [turn, 1.0], -np.array(lowest), [turn, 1.0]])
    obstacles = ((np.array([-3.55, 0.7]), 0.4), (np.array([-0.6, 1.15]), 0.35), (np.array([-1.2, -1.2]), 0.4))
    return Scenario(model=m, N=30, Q=np.diag([1.0, 1.0, 0.0, 0.0]), R=0.5 * np.eye(m.nu),
                    Qf=np.diag([100.0, 100.0, 0.0, 10.0]), regularization=(1e5, 1e5, 3e6),
                    x0=np.array([x, y, heading, 0.0]), xG=np.array([*target, 0.0, 0.0]), obstacles=obstacles,
                    solver={"H_reg_coef": 1.0}, sample=sample_worst_cases_first, plan_name="unicycle_of_perception",
                    simulator="pybullet", perception="dino", assets="parking_lot", camera=PARKING_CAMERA,
                    network=parking_network,
                    cbf_planner={"Q": np.diag([10.0, 10.0, 0.0, 0.5]), "R": np.eye(m.nu),
                                 "Qf": np.diag([10.0, 10.0, 0.0, 5.0]), "guess": -PARKING_OFFSET})


# position, velocity, angles and their rates: see Quad10d
QUADROTOR_STARTS = (
    [0.9, 3.1, 1., 0.001, 0.001,
     0.001, 0.001, -0.001, -0.001, -0.001],
    [-1.5, 1.5, 1., 0.001, 0.001,
     0.001, 0.001, 0.001, 0.001, 0.001],
    [-1.5, 1., 1.4, 0.001, 0.001,
     0.001, -0.001, -0.001, -0.001, -0.001],
    [-1.06593470, 1.5, 1.10456181, 2.67332447e-05, 3.83307696e-06,
     7.08075505e-04, -7.57944103e-04, -6.61702048e-04, -3.65235395e-04, -6.55121415e-04],
    [1.10908462, 1.74590952, 1.23074318, 8.81476428e-04, -3.21073508e-04,
     -2.24316359e-04, 3.01206361e-04, -9.99463201e-04, 3.67372965e-04, 8.55874892e-04],
    [-1., 1.2, 1.43348860, -6.51474351e-04, -1.19435135e-05,
     1.27502407e-04, 5.00949954e-04, -3.93577815e-04, -3.86666605e-04, 9.25646947e-04],
    [1.24921277, 3.30709532, 1.39855684, -3.54630626e-04, 9.60420333e-04,
     -1.21189988e-04, 2.53206418e-04, 2.19917194e-04, -5.26161249e-06, -9.85192052e-04],
    [9.18497747e-01, 3.49854528, 1.43001580, -3.38818143e-04, 8.12694421e-04,
     1.25370733e-04, 1.99184193e-04, 3.67443620e-05, -7.20104659e-04, 1.75409946e-04],
    [9.09025146e-01, 1.78647539, 1.01162208, 9.47650516e-04, -4.24438500e-04,
     -3.27323338e-04, 1.52521899e-05, -9.33170630e-04, -8.26410964e-04, 1.50665656e-04],
    [1.38664083, 1.67795747, 1.33548519, 2.24796503e-04, 4.02040567e-04,
     5.05786201e-04, -2.31956416e-05, 7.10199453e-04, -7.37747249e-04, -1.77197178e-04],
    [1.5, 1., 1.14684690, 8.68682345e-04, -1.83401133e-04,
     -7.98845957e-04, -6.33092081e-04, 5.78230045e-05, -9.41358914e-07, 9.29638793e-04],
    [1.45267802, 1.19938593, 1.02210279, 9.47074739e-04, 7.81317063e-04,
     7.47597111e-04, -5.36177642e-06, 2.49029350e-04, -2.07637014e-04, 7.84336561e-06],
    [1.43255604, 2.09522370, 1.17212090, 5.87481746e-05, 5.36093425e-04,
     4.45792076e-04, -5.08720833e-05, 2.62424053e-04, -1.46258867e-04, 1.84814170e-04],
    [1.26462429, 2.70203864, 1.10651198, -3.24105474e-04, -9.03459809e-05,
     2.85908747e-04, 1.31491574e-05, 5.16992626e-04, -3.39725758e-04, 7.16878499e-04],
    [1.01062306, 1.4, 1.41533893, -7.47929053e-04, 3.96140517e-04,
     -3.42311859e-04, 8.37502304e-04, 5.13426549e-04, -4.52686696e-05, -2.36126558e-04],
)
QUADROTOR_GOALS = (
    [-1.5, 2.5, 1.4, 0.001, 0.001,
     0.001, -0.001, -0.001, -0.001, -0.001],
    [1., 3., 1.4, 0.001, 0.001,
     0.001, 0.001, 0.001, 0.001, 0.001],
    [1.5, 1., 1., 0.001, 0.001,
     0.001, 0.001, -0.001, -0.001, -0.001],
    [1.61307398, 1.20354005, 1.24111589, 8.81952541e-04, -6.48578657e-04,
     3.51944254e-04, 4.14436699e-05, 8.59153391e-04, -1.70811717e-04, -6.19871227e-04],
    [-1.34084882, 1.78725668, 1.20805872, 4.51291291e-04, 5.75905947e-04,
     3.45811334e-04, 8.16050092e-04, 2.12146374e-04, -6.37836095e-04, -4.68739581e-04],
    [1.6, 1., 1.02158901, -2.85475923e-04, -2.36661149e-04,
     9.50059027e-04, 9.52208643e-04, -8.45302816e-04, 1.31390656e-04, -6.67949121e-04],
    [-1.47097551, 1.34677568, 1.20403039, -7.30086075e-04, -8.70862525e-04,
     7.07543827e-04, -1.94519710e-04, -1.80625561e-04, 5.53913815e-04, 9.10504329e-04],
    [-1.71537874, 2.44335244, 1.46160644, -4.84628964e-04, 7.14558262e-04,
     9.38953421e-04, -2.79352447e-04, -6.87336201e-05, -5.84337307e-04, 9.77690832e-04],
    [-1.60851273, 2.16588722, 1.38097482, -4.07575821e-04, 4.00385190e-04,
     3.07901248e-04, -8.74778461e-04, 2.45939679e-04, 8.91267063e-04, 8.47268430e-04],
    [-1.36737268, 2.88271015, 1.48649437, 2.02694831e-04, -6.57258878e-04,
     -1.13491042e-04, 7.77860203e-04, 6.81344067e-04, 6.41901408e-04, 2.28578616e-04],
    [-1.29382094, 0.95, 1.10975137, -6.54304150e-04, 3.02708499e-04,
     1.60718466e-04, -8.12299266e-04, -8.79364004e-04, -6.42443978e-04, 9.01851822e-04],
    [-1.39590546, 2.94564206, 1.49228515, -3.82756775e-04, 5.93724258e-04,
     -7.61641806e-04, 6.09836073e-04, 5.10959898e-04, -4.97125913e-04, 2.34471366e-04],
    [-1.36468461, 2.55195862, 1.42169291, -1.27241989e-04, -2.78517746e-04,
     5.04172499e-04, 7.38056544e-04, 7.46456515e-05, -8.69925008e-04, 9.81464019e-04],
    [-1.76436012, 2.87261109, 1.22441209, 1.02962855e-04, 1.23681998e-04,
     -5.61430850e-04, 4.34758068e-04, -5.70585013e-04, -1.15270628e-04, -2.51720155e-05],
    [-1.50368540, 1., 1.12272043, -2.51225175e-05, 8.25710192e-06,
     -8.76879956e-05, -8.43472772e-04, 1.55166766e-04, -9.48834834e-04, -2.95726656e-05],
)


def quadrotor_camera(assets: Path) -> Any:
    from vision_sls.simulation.pybullet_scenes import QuadrotorCamera

    return QuadrotorCamera(assets)


QUADROTOR_CAMERA = Camera(quadrotor_camera, RobotNeeds(coordinates(
    "world", x="m", y="m", z="m", vx="m/s", vy="m/s", vz="m/s", theta_x="rad", theta_y="rad")))


def quadrotor_network(assets: Path, model: Any, checkpoint: Path | None = None) -> Any:
    from vision_sls.perception.dino import DinoPerception

    return DinoPerception.quadrotor(assets, checkpoint=checkpoint)


def quadrotor_noise_bound(path: Path) -> Any:
    from vision_sls.perception.bounds import QuadrotorNoiseBound

    return QuadrotorNoiseBound(path)


def quadrotor(index: int = 0) -> Scenario:
    from vision_sls.dyn.quad_10d_of_perception import Quad10d_OF

    m = Quad10d_OF()
    m.dt = 0.15
    centers = ((1.0, 1.0), (-1.5, 4.0), (0.5, 3.0), (-0.5, 1.0), (-1.0, 2.5))
    return Scenario(model=m, N=35, Q=np.diag([1.0] * 7 + [0.0] * 3), R=np.diag([1.0, 1.0, 0.1]),
                    Qf=np.diag([50.0] * 3 + [5.0] * 4 + [1.0] * 3), regularization=(5e5, 5e5, 5e5),
                    x0=np.array(QUADROTOR_STARTS[index]), xG=np.array(QUADROTOR_GOALS[index]),
                    obstacles=tuple((np.array(center), 0.2) for center in centers), solver={"H_reg_coef": 1e-6},
                    position_dims=3, sample=sample_worst_cases_first, plan_name="quad10d_perception",
                    simulator="pybullet", perception="dino", assets="quad_perception", camera=QUADROTOR_CAMERA,
                    network=quadrotor_network, noise_bound=quadrotor_noise_bound)


def parking_lot_sdp(index: int = 0) -> Scenario:
    """The parking lot as in the MOSEK benchmark: an earlier set-up, with other constraints, weights and goal."""
    from vision_sls.dyn.unicycle_of_perception import Unicycle_OF

    if index:
        raise IndexError("the benchmark has one task only")
    m = Unicycle_OF()
    m.dt = 0.15
    # x, y, heading, speed, then turning rate and acceleration
    m.g = np.concatenate(([0.5, 2., 2 * np.pi, 2.], [np.pi, 4.], [3.5, 2., 2 * np.pi, 1.], [np.pi, 4.]))
    m.gf = np.array([0.25, 0.25, 2 * np.pi, 1., 0.25, 0.25, 2 * np.pi, 1.])
    obstacles = ((np.array([-3.55, 0.7]), 0.4), (np.array([-0.55, 1.25]), 0.35), (np.array([-1.2, -1.2]), 0.4))
    return Scenario(model=m, N=30, Q=np.diag([1., 1., 0., 0.]), R=0.5 * np.eye(m.nu), Qf=np.diag([10., 10., 0., 10.]),
                    regularization=(1e5, 1e5, 1e5), x0=np.array([-2.1, -1.75, 0., 0.]), xG=np.array([0.5, 0.5, 0., 0.]),
                    obstacles=obstacles, solver={"tube": "mosek", "parallel": False}, needs_convergence=False,
                    plan_name="unicycle_of_perception_SDP",
                    default_names=("unicycle_of_perception_SDP", "rollout_SDP"))


def turtlebot(index: int = 0) -> Scenario:
    """The hardware experiment, whose plan ran on the TurtleBot (variant CE). Rollouts on the robot: see the ROS 2
    repository. OSQP as when the plan was made: qpOASES gives another plan. Needs CasADi 3.7: the OSQP of CasADi 3.8
    solves one of its QPs inaccurately, and with more iterations makes another plan."""
    from vision_sls.dyn.turtlebot_of import Turtlebot_OF

    if index:
        raise IndexError("the hardware experiment has one task only")
    m = Turtlebot_OF()
    m.dt = 0.2
    robot_radius = 0.2
    obstacles = ((np.array([0.745, 0.656]), 0.432 + robot_radius), (np.array([2.66, 0.72]), 0.254 + robot_radius))
    return Scenario(model=m, N=60, Q=np.diag([1., 1., 0., 0.1, 0.1]), R=0.2 * np.eye(m.nu),
                    Qf=np.diag([10., 10., 1., 1., 1.]), regularization=(5e6, 5e6, 5e6), x0=np.zeros(5),
                    xG=np.array([3., 1.5, 0., 0., 0.]), obstacles=obstacles, solver={"qp_solver": "osqp"},
                    plan_name="turtlebot")


def hallway_lidar(assets: Path) -> Any:
    from vision_sls.simulation.hallway import HallwayLidar

    return HallwayLidar()


HALLWAY_LIDAR = Camera(hallway_lidar, RobotNeeds(coordinates("hallway", x="m", y="m", heading="rad")), gives="scan")


def lidar_network(assets: Path, model: Any) -> Any:
    from vision_sls.perception.lidar import LidarPerception

    return LidarPerception.load(assets / "data/lidar_network.pt")


def lidar_state_network(assets: Path) -> Any:
    from vision_sls.perception.lidar import LidarPerception

    return LidarPerception.load(assets / "data/lidar_state_network.pt")


def sample_across_the_hallway(m, N: int, rng: np.random.RandomState, rollout: int) -> Disturbance:
    """Start anywhere up to 0.5 m from the middle of the hallway, then random directions at every step."""
    uniform = sample_uniform(m, N, rng, rollout)
    return Disturbance(uniform.process, uniform.sensor, np.array([rng.uniform(-1, 1), 0.0, 0.0]))


def f1tenth(index: int = 0) -> Scenario:
    """The F1/10 car, which drives 14 m along a hallway and measures with a LiDAR. Safe: no constraint violation, which
    are the walls for the position."""
    from vision_sls.dyn.f1tenth_of import F1Tenth_OF

    if index:
        raise IndexError("the F1/10 car has one task only")
    m = F1Tenth_OF()
    return Scenario(model=m, N=150, Q=np.eye(m.nx), R=0.5 * np.eye(m.nu), Qf=np.diag([10.0, 10.0, 1.0]),
                    regularization=(1e6, 1e6, 1e6), x0=np.array([0.0, -5.0, np.pi / 2]), xG=np.array([0.0, 9.0, np.pi / 2]),
                    solver={"H_reg_coef": 1e-6}, sample=sample_across_the_hallway, plan_name="f1tenth",
                    simulate_after_planning=True, simulator="lidar", perception="lidar", assets="f1tenth",
                    camera=HALLWAY_LIDAR, network=lidar_network, state_network=lidar_state_network,
                    cbf_target=np.array([6.0, 9.25]))  # in the next hallway, to the right


def g1_camera(assets: Path | None) -> Any:
    from vision_sls.simulation.pybullet_scenes import G1Camera

    return G1Camera()


HUMANOID_DATA = Path(__file__).resolve().parents[3] / "expe/humanoid/data"


def humanoid_weights(m: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Q, R and Qf of the plan, and of the first trajectory: see expe/humanoid/find_initial_trajectory.py."""
    joints, joint_rates = m.nq - 7, m.ndq - 6
    # position, orientation, joints, then velocity, angular velocity, joint rates
    Q = np.diag([0.0, 100.0, 0.0, 10.0, 100.0, 10.0, 100.0] + [75.0] * joints
                + [0.0, 100.0, 0.0, 100.0, 100.0, 100.0] + [0.5] * joint_rates)
    Qf = np.diag([0.0, 100.0, 50.0, 100.0, 100.0, 100.0, 100.0] + [100.0] * joints
                 + [0.0, 100.0, 50.0, 100.0, 100.0, 100.0] + [0.0] * joint_rates)
    return Q, 1e-5 * np.eye(m.nu), Qf


def humanoid(index: int = 0) -> Scenario:
    """Reads its reference and its first trajectory in expe/humanoid/data. Takes hours."""
    from vision_sls.dyn.G1.G1_of import G1OF

    if index:
        raise IndexError("the humanoid has one task only")
    m = G1OF()
    start = HUMANOID_DATA / "G1_4.npz"
    initial = np.load(start)["initial_traj"]
    Q, R, Qf = humanoid_weights(m)
    # ours and CE have the same plan, as the paper says: the noise bound is constant, so there is no information to gather
    options = {"certainty_equivalent": True, "qp_solver": "osqp", "max_iterations": 20, "initialization_file": str(start)}
    return Scenario(model=m, N=initial.shape[1] - 1, Q=Q, R=R, Qf=Qf, regularization=(1e5, 1e5, 1e5),
                    x0=initial[:, 0], xG=np.load(HUMANOID_DATA / "reference_traj_G1_extracted.npz")["traj"], solver=options,
                    needs_convergence=False, plot=False, plan_name="G1", default_names=("G1_robust", "G1_rollout"),
                    position_dims=7, sample=sample_one_state_down, camera=Camera(g1_camera), rollouts_start_at_plan=True)


SCENARIOS: dict[str, Callable[[int], Scenario]] = {
    "light-dark": light_dark,
    "parking-lot": parking_lot,
    "quadrotor": quadrotor,
    "humanoid": humanoid,
    "turtlebot": turtlebot,
    "parking-lot-sdp": parking_lot_sdp,
    "f1tenth": f1tenth,
}


def make_scenario(config: ExperimentConfig) -> Scenario:
    if config.scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {config.scenario!r}, choose from {', '.join(SCENARIOS)}")
    try:
        scenario = SCENARIOS[config.scenario](config.index)
    except IndexError:
        raise ValueError(f"{config.scenario} has no task {config.index}") from None
    if config.noise_bound is not None:
        if scenario.noise_bound is None:
            raise ValueError(f"{config.scenario} takes no other noise bound")
        scenario.model.noise_bound = scenario.noise_bound(Path(config.noise_bound))
    scenario.model.check()
    return scenario
