"""Try a plan: run a controller in a simulator through a perception, and measure how it does."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from vision_sls.contracts import Array
from vision_sls.control import OpenLoopPolicy, measured_step
from vision_sls.interfaces import IMAGE, INPUTS, STATES, Observations, Perception, Plan, Policy, Simulator

TOLERANCE = 1e-3


@dataclass(frozen=True)
class Disturbance:
    process: np.ndarray  # [nw, N]
    sensor: np.ndarray  # [nv, N]
    initial: np.ndarray | None = None  # [nx], deviation of the initial state


Sampler = Callable[[Any, int, np.random.RandomState, int], Disturbance]  # model, N, generator, rollout
Observer = Callable[[int, int, Any], None]  # rollout, time step, observation


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


class Evaluator:
    """Runs the rollouts of a plan and measures them against the task: constraints, obstacles and goal region."""

    def __init__(self, model: Any, sample: Sampler, obstacles=(), position_dims: int = 2):
        """
        :param model: the planner's model: dimensions and constraints of the task
        :param sample: the disturbances of each rollout
        :param position_dims: states that have to reach the goal region
        """
        self.model, self.sample, self.obstacles, self.position_dims = model, sample, obstacles, position_dims

    def run(self, plan: Plan, x0: np.ndarray, simulator: Simulator, policy: Policy, perception: Perception,
            count: int, seed: int, observer: Observer | None = None) -> dict[str, Any]:
        """count rollouts with the policy, as one batch of environments, and the same ones open loop, under the same
        disturbances.

        As in the published results, the open-loop reference starts at the planned initial state, without the deviation
        of the initial state that the policy has to correct.
        :param policy: for a batch of count environments
        """
        rng = np.random.RandomState(seed)  # not default_rng: keeps the disturbances of the published results
        disturbances = [self.sample(self.model, plan.horizon, rng, rollout) for rollout in range(count)]
        starts = [simulator.initial_state(x0, disturbance.initial) for disturbance in disturbances]
        closed = self.simulate(plan.horizon, policy, starts, disturbances, simulator, perception, observer)
        reference = OpenLoopPolicy(plan, count)
        opened = self.simulate(plan.horizon, reference, [simulator.initial_state(x0, None)] * count, disturbances,
                               simulator, perception)

        errors = {name: np.linalg.norm(states[:, :, 1:] - plan.nominal_x[:, 1:], axis=1)
                  for name, states in (("feedback", closed), ("openloop", opened))}
        given = {"process_noise": np.stack([disturbance.process for disturbance in disturbances]),
                 "sensor_noise": np.stack([disturbance.sensor for disturbance in disturbances])} if disturbances else {}
        return {"rollout_states": closed, "rollout_states_open": opened, **given, **self.outcomes(closed),
                **{f"{name}_error": error.sum() for name, error in errors.items()},
                **{f"{name}_error_terminal": error[:, -1].sum() for name, error in errors.items()}}

    def simulate(self, N: int, policy: Policy, starts: list[np.ndarray], disturbances: list[Disturbance],
                 simulator: Simulator, perception: Perception, observer: Observer | None = None) -> np.ndarray:
        """N steps of all environments together, one per start. Each step computes only what the policy observes.

        A robot whose state is no longer finite has failed its rollout: it is not measured any more, so that the others
        go on.
        """
        count, nx, nu = len(starts), self.model.nx, self.model.nu
        observes = policy.information.observes
        states = np.zeros((count, nx, N + 1))
        states[:, :, 0] = starts
        policy.reset(np.arange(count))
        to_policy, from_policy = _converters(policy)
        process, sensor = (np.stack([getattr(disturbance, name) for disturbance in disturbances]) if count else
                           np.zeros((0, 0, N)) for name in ("process", "sensor"))  # [num_envs, nw or nv, N]
        if count:
            STATES.check("the simulator returned initial states", np.stack(starts), num_envs=count, nx=nx)
            Array((count, self.model.nw, N)).check("the sampler returned process disturbances", process)
            Array((count, self.model.nv, N)).check("the sampler returned sensor disturbances", sensor)
        for t in range(N):
            observations: Observations = {}
            if observes & {"measurement", "image"}:
                measured = states[:, :, measured_step(t)].copy()
                measured[~np.isfinite(measured).all(axis=1)] = 0.0
                seen = simulator.observe(measured)
                if observer is not None:
                    for env, observation in enumerate(seen):
                        observer(env, t, observation)
                if "measurement" in observes:
                    observations["measurement"] = self.stacked(perception.measure(seen, sensor[:, :, t]), count, t)
                if "image" in observes:
                    if np.ndim(seen[0]) != 3:
                        raise ValueError("the policy observes images, but the simulator renders none")
                    IMAGE.check("the simulator returned an image", seen[0])
                    observations["image"] = np.stack(seen)
            if "state" in observes:
                observations["state"] = states[:, :, t].copy()
            inputs = from_policy(policy.act(to_policy(observations)))
            INPUTS.check("the policy returned inputs", inputs, num_envs=count, nu=nu)
            following = simulator.step(states[:, :, t], inputs, process[:, :, t])
            STATES.check("the simulator returned states", following, num_envs=count, nx=nx)
            states[:, :, t + 1] = following
        return states

    def stacked(self, measurements: Any, count: int, t: int) -> np.ndarray:
        """As one array [num_envs, ny]. A perception may also return a list, in which some are missing or incomplete."""
        ny = self.model.ny
        if isinstance(measurements, np.ndarray) and measurements.shape == (count, ny):
            return measurements
        if len(measurements) != count:
            raise ValueError(f"the perception returned {len(measurements)} measurements at step {t}, expected {count}")
        for env, value in enumerate(measurements):
            if np.size(value) != ny:
                raise ValueError(f"the perception returned {np.size(value)} values for environment {env} at step {t}, "
                                 f"expected {ny}")
        return np.stack([np.ravel(value) for value in measurements])

    def metrics(self, states: np.ndarray) -> dict[str, float]:
        """Share of the rollouts that reach the goal region without collision, and that violate any constraint."""
        outcomes = self.outcomes(states)
        return {"success_rate": float(np.mean(outcomes["success"])), "violation_rate": float(np.mean(outcomes["violation"]))}

    def definition(self) -> dict[str, Any]:
        """What the metrics mean, for the record of a run."""
        nx = self.model.nx
        return {"success": "the last position is in the goal region, and no state is inside an obstacle",
                "violation": "a state is outside its limits, the last one outside the goal region, or one inside an obstacle",
                "goal_low": np.ravel(-self.model.gf[nx:]).tolist(), "goal_high": np.ravel(self.model.gf[:nx]).tolist(),
                "position_dims": self.position_dims, "tolerance": TOLERANCE}

    def outcomes(self, states: np.ndarray) -> dict[str, np.ndarray]:
        """Of each rollout, see definition."""
        m = self.model
        nx, nu = m.nx, m.nu
        upper, lower = m.g[:nx], -m.g[nx + nu : 2 * nx + nu]
        upper_f, lower_f = m.gf[:nx], -m.gf[nx:]
        path, final = states[:, :, :-1], states[:, :, -1]
        path_ok = ((path >= lower[:, None] - TOLERANCE) & (path <= upper[:, None] + TOLERANCE)).all(axis=(1, 2))
        final_ok = (final >= lower_f - TOLERANCE) & (final <= upper_f + TOLERANCE)
        collides = np.zeros(len(states), dtype=bool)
        for center, radius in self.obstacles:
            distance2 = np.sum((states[:, :2] - np.reshape(center, (1, 2, 1))) ** 2, axis=1)
            collides |= (distance2 <= radius**2 + 1e-4).any(axis=1)
        return {"success": final_ok[:, :self.position_dims].all(axis=1) & ~collides,
                "violation": ~path_ok | ~final_ok.all(axis=1) | collides}


def _converters(policy: Policy) -> tuple[Callable[[Observations], Observations], Callable[[Any], np.ndarray]]:
    """numpy to and from the policy: torch tensors on its device, if it has one."""
    device = getattr(policy, "device", None)
    if device is None:
        return (lambda observations: observations), np.asarray
    import torch

    def to_torch(observations: Observations) -> Observations:
        if torch.device(device).type == "mps":  # Apple GPUs have no float64
            observations = {name: value.astype(np.float32) if value.dtype == np.float64 else value
                            for name, value in observations.items()}
        return {name: torch.as_tensor(value, device=device) for name, value in observations.items()}

    def to_numpy(inputs: Any) -> np.ndarray:
        return inputs.detach().cpu().numpy() if isinstance(inputs, torch.Tensor) else np.asarray(inputs)

    return to_torch, to_numpy
