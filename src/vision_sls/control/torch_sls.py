"""SLSPolicy on a GPU, for many environments at once."""

import numpy as np
import torch

from vision_sls.control.sls import SLSPolicy
from vision_sls.interfaces import Observations, Plan


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class TorchSLSPolicy(SLSPolicy):
    """The same controller, with its gain and its memory on the device: takes and returns torch tensors.

    In float64 it gives the inputs of SLSPolicy up to rounding. The GPUs of Apple only have float32.
    """

    def __init__(self, plan: Plan, C: np.ndarray, num_envs: int, device: str | None = None, dtype: torch.dtype | None = None):
        """:param dtype: float64 by default, float32 on an Apple GPU"""
        super().__init__(plan, C, num_envs)
        self.device = torch.device(device or default_device())
        self.dtype = dtype or (torch.float32 if self.device.type == "mps" else torch.float64)
        for name in ("gain", "nominal", "expected", "innovation"):
            setattr(self, name, torch.as_tensor(getattr(self, name), dtype=self.dtype, device=self.device))

    @torch.no_grad()
    def act(self, observations: Observations) -> torch.Tensor:
        measurements = observations["measurement"].to(self.device, self.dtype)
        self.check(measurements, torch.isfinite)
        return self.feedback(measurements, torch.zeros((len(self.t), self.nominal.shape[1]), dtype=self.dtype, device=self.device))
