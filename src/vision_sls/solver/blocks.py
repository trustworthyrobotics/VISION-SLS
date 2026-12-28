"""Matrices over a whole horizon, which stack the blocks [k, j] of each pair of time steps, as in the papers on SLS."""

from collections.abc import Sequence

import numpy as np
from scipy.linalg import block_diag


def tensor_to_matrix(tensor: np.ndarray) -> np.ndarray:
    """From the blocks [K, J, n, m] to the matrix [K n, J m]."""
    K, J, n, m = tensor.shape
    return tensor.transpose(0, 2, 1, 3).reshape(K * n, J * m)


def matrix_to_tensor(matrix: np.ndarray, steps: int, n: int, m: int) -> np.ndarray:
    """The inverse of tensor_to_matrix for as many rows as columns of blocks: from [steps n, steps m] to [steps, steps, n, m]."""
    return matrix.reshape(steps, n, steps, m).transpose(0, 2, 1, 3)


def vectors_to_matrix(tensor: np.ndarray) -> np.ndarray:
    """From the column vectors [K, J, n] to the matrix [K n, J]."""
    K, J, n = tensor.shape
    return tensor.transpose(0, 2, 1).reshape(K * n, J)


def block_diagonal(matrices: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
    """The matrices [n, m] of each time step along the diagonal."""
    steps, (n, m) = len(matrices), np.shape(matrices[0])
    blocks = np.zeros((steps, n, steps, m))
    blocks[np.arange(steps), :, np.arange(steps), :] = matrices
    return blocks.reshape(steps * n, steps * m)


def horizon_matrix(matrices: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
    """block_diagonal of the N matrices A, B or C of the dynamics, and a block of zeros for the last state."""
    return block_diag(block_diagonal(matrices), np.zeros(np.shape(matrices[0])))


def downshift(steps: int, n: int) -> np.ndarray:
    """The matrix Z that moves each block of n rows down by one time step."""
    return np.eye(steps * n, k=-n)


def join_states_inputs(states: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    """One vector with the states [nx, N + 1] and then the inputs [nu, N] of a trajectory, row after row."""
    if states.ndim != 2 or inputs.ndim != 2 or states.shape[1] != inputs.shape[1] + 1 or not inputs.shape[1]:
        raise ValueError(f"expected states [nx, N + 1] and inputs [nu, N], got {states.shape} and {inputs.shape}")
    return np.concatenate([states.ravel(), inputs.ravel()])


def split_states_inputs(vector: np.ndarray, N: int, nx: int, nu: int) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of join_states_inputs."""
    return vector[:(N + 1) * nx].reshape(nx, N + 1), vector[(N + 1) * nx:].reshape(nu, N)
