"""Synthesis of the tube: the closed-loop response to noise, for a linear system and fixed constraint duals."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy.linalg import block_diag

from vision_sls.solver.blocks import downshift, horizon_matrix, matrix_to_tensor, tensor_to_matrix
from vision_sls.solver.parallel_riccati import contiguous, generate_observer_Phi, generate_state_Phi


@dataclass(frozen=True)
class LinearSystem:
    """x[k+1] = A[k] x[k] + B[k] u[k] + E[k+1] w[k+1],  y[k] = C[k] x[k] + F[k+1] v[k+1],  G (x, u) <= g,  Gf x[N] <= gf."""

    A: np.ndarray  # [N, nx, nx]
    B: np.ndarray  # [N, nx, nu]
    C: np.ndarray  # [N, ny, nx]
    E: np.ndarray  # [N + 1, nx, nw], E[0] for the initial state
    F: np.ndarray  # [N + 1, ny, nv]
    G: np.ndarray  # [ni, nx + nu]
    Gf: np.ndarray  # [ni_f, nx]

    @classmethod
    def stack(cls, A: np.ndarray, B: np.ndarray, C: np.ndarray, E: np.ndarray, F: np.ndarray, G: Any,
              Gf: Any) -> "LinearSystem":
        return cls(*(contiguous(matrices) for matrices in (A, B, C, E, F, G, Gf)))

    @property
    def N(self) -> int:
        return len(self.A)

    @property
    def nx(self) -> int:
        return self.B.shape[1]

    @property
    def nu(self) -> int:
        return self.B.shape[2]

    @property
    def nw(self) -> int:
        return self.E.shape[2]

    @property
    def ny(self) -> int:
        return self.C.shape[1]


@dataclass(frozen=True)
class TubeWeights:
    Q: np.ndarray
    R: np.ndarray
    Q_f: np.ndarray


@dataclass(frozen=True)
class SystemResponse:
    """Response [k, j, :, :] of the state (x) and input (u) at time k to the process (x) and sensor (y) noise j."""

    xx: np.ndarray
    ux: np.ndarray
    xy: np.ndarray
    uy: np.ndarray

    def tensors(self) -> dict[str, np.ndarray]:
        return {"Phi_xx": self.xx, "Phi_ux": self.ux, "Phi_xy": self.xy, "Phi_uy": self.uy}

    def matrices(self) -> dict[str, np.ndarray]:
        return {f"{name}_mat": tensor_to_matrix(tensor) for name, tensor in self.tensors().items()}


class TubeError(ArithmeticError):
    """The backend found no tube. The plan and the problem may still be fine."""


class TubeSolver(Protocol):
    """Backend that minimises the tube cost plus the constraint duals eta [k, j, ni] and eta_f [j, ni_f].

    Raises a TubeError, or a LinAlgError, if it finds none."""

    def solve(self, system: LinearSystem, weights: TubeWeights, eta: np.ndarray,
              eta_f: np.ndarray) -> SystemResponse: ...


@dataclass(frozen=True)
class RiccatiTube:
    """State feedback and observer from two sets of Riccati recursions, then combined."""

    parallel: bool = True

    def solve(self, system: LinearSystem, weights: TubeWeights, eta: np.ndarray, eta_f: np.ndarray) -> SystemResponse:
        s, w = system, TubeWeights(*(contiguous(W) for W in (weights.Q, weights.R, weights.Q_f)))
        Phi_x, Phi_u, _, _ = generate_state_Phi(
            s.N, s.nx, s.nu, s.A, s.B, w.Q, w.R, w.Q_f, eta, eta_f, s.G, s.Gf, parallel=self.parallel
        )
        Phi_xo, Phi_yo, _, _ = generate_observer_Phi(s.N, s.nx, s.ny, s.A, s.C, s.E, s.F, parallel=self.parallel)
        return combine(s, Phi_x, Phi_u, Phi_xo, Phi_yo)


@dataclass(frozen=True)
class MosekTube:
    """The same problem solved as one convex program. Slow, for comparison; needs a MOSEK licence."""

    def solve(self, system: LinearSystem, weights: TubeWeights, eta: np.ndarray, eta_f: np.ndarray) -> SystemResponse:
        from vision_sls.solver.controller_optimizer import optimize_tube

        s, w = system, weights
        *response, _ = optimize_tube(s, s.N, s.A, s.B, s.C, s.E, s.F, w.Q, w.R, w.Q_f, eta, eta_f)
        return SystemResponse(*response)


def combine(system: LinearSystem, Phi_x: np.ndarray, Phi_u: np.ndarray, Phi_xo: np.ndarray,
            Phi_yo: np.ndarray) -> SystemResponse:
    """Output-feedback response from the state-feedback response (Phi_x, Phi_u) and the observer one (Phi_xo, Phi_yo)."""
    N, nx, nu, ny = system.N, system.nx, system.nu, system.ny
    I_ZA = np.eye(nx * (N + 1)) - downshift(N + 1, nx) @ horizon_matrix(system.A)

    X, U, Xo, Yo = map(tensor_to_matrix, (Phi_x, Phi_u, Phi_xo, Phi_yo))
    return SystemResponse(
        xx=matrix_to_tensor(X + Xo - X @ I_ZA @ Xo, N + 1, nx, nx),
        ux=matrix_to_tensor(U - U @ I_ZA @ Xo, N + 1, nu, nx),
        xy=matrix_to_tensor(Yo - X @ I_ZA @ Yo, N + 1, nx, ny),
        uy=matrix_to_tensor(-U @ I_ZA @ Yo, N + 1, nu, ny),
    )


def tube_cost(system: LinearSystem, weights: TubeWeights, response: SystemResponse) -> float:
    N, Phi = system.N, response.matrices()
    Phi_mat = np.block([[Phi["Phi_xx_mat"], Phi["Phi_xy_mat"]], [Phi["Phi_ux_mat"], Phi["Phi_uy_mat"]]])
    sqrt_weights = block_diag(
        np.kron(np.eye(N), np.sqrt(weights.Q)), np.sqrt(weights.Q_f), np.kron(np.eye(N + 1), np.sqrt(weights.R))
    )
    return float(np.linalg.norm(sqrt_weights @ Phi_mat @ block_diag(*system.E, *system.F), ord="fro") ** 2)
