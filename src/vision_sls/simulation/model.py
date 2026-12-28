"""Simulate with the equations of a robot model, possibly with other coefficients than the planner's."""

import copy
from collections.abc import Callable, Mapping
from functools import cached_property
from typing import Any

import numpy as np


def true_model(model: Any, parameters: Mapping[str, Any]) -> Any:
    """A copy of the planner's model with other values of some attributes, for the simulated robot.

    "name": value replaces an attribute, keeping its shape; "name*": factor multiplies it. The planner's model is
    not changed.
    """
    if not parameters:
        return model
    true = copy.copy(model)  # shallow: replaced attributes are new objects, the others are not changed by simulating
    for key, value in parameters.items():
        name, scale = (key[:-1], True) if key.endswith("*") else (key, False)
        if name.startswith("_") or not hasattr(model, name) or callable(getattr(model, name)):
            raise ValueError(f"{type(model).__name__} has no coefficient {name!r}")
        current = getattr(model, name)
        if not isinstance(current, (int, float, np.ndarray)) or isinstance(current, bool):
            raise ValueError(f"{type(model).__name__}.{name} is not a number or an array")
        if scale:
            new = current * float(value)
        else:
            new = np.asarray(value, dtype=float) if isinstance(current, np.ndarray) else float(value)
            if np.shape(new) != np.shape(current):
                raise ValueError(f"{type(model).__name__}.{name} has shape {np.shape(current)}, got {np.shape(new)}")
        setattr(true, name, new)
    return true


class ModelSimulator:
    """Steps the model's discretised dynamics, all environments at once. The sensor sees the states, or images if a camera
    is given, which renders one after the other. The coefficients of the model must not change after the first step."""

    def __init__(self, model: Any, camera: Callable[[np.ndarray], Any] | None = None):
        """:param camera: renders the image seen at a state, see vision_sls.simulation.pybullet"""
        self.model, self.camera = model, camera

    def initial_state(self, x0: np.ndarray, deviation: np.ndarray | None) -> np.ndarray:
        state = np.array(x0, dtype=float)
        if deviation is not None:
            state += self.model.E_init @ deviation
        return state

    @cached_property
    def dynamics(self) -> Callable[..., np.ndarray]:
        return self.model.batched_step()

    def step(self, states: np.ndarray, inputs: np.ndarray, disturbances: np.ndarray) -> np.ndarray:
        return self.dynamics(states, inputs, disturbances)

    def observe(self, states: np.ndarray) -> Any:
        return states if self.camera is None else [self.camera(state) for state in states]

    def close(self) -> None:
        close = getattr(self.camera, "close", None)
        if close is not None:
            close()
