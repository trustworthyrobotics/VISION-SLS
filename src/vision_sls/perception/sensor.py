"""The measurement equation of a robot model, as a perception."""

from collections.abc import Callable
from functools import cached_property
from typing import Any

import numpy as np


class ModelSensor:
    """y = model.measurement(state, noise), all environments at once: what the planner assumes, without images. It observes
    the states. The coefficients of the model must not change after the first measurement."""

    def __init__(self, model: Any):
        self.model = model

    @cached_property
    def equation(self) -> Callable[..., np.ndarray]:
        return self.model.batched_measurement()

    def measure(self, observations: np.ndarray, noise: np.ndarray) -> np.ndarray:
        return self.equation(observations, noise)
