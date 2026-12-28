
from collections.abc import Callable
from typing import Any

import casadi as ca
import numpy as np
from numba import njit, prange

fast_math = True

def contiguous(x: Any) -> np.ndarray:
    """An array, a CasADi matrix or a list of them, as the compiled functions take it."""
    if isinstance(x, (list, tuple)):
        x = np.array([contiguous(item) for item in x], dtype=float)
    return np.ascontiguousarray(x.full() if isinstance(x, ca.DM) else x, dtype=float)

def check_gains(gains: np.ndarray, name: str) -> None:
    """The recursions stop at a singular matrix, and leave the gains that they did not compute as NaN."""
    failed = np.argwhere(~np.isfinite(gains))
    if len(failed):
        raise np.linalg.LinAlgError(f"the Riccati recursion of the {name} is singular, first at {tuple(map(int, failed[0][:2]))}")

def kernel(function: Any, parallel: bool) -> Callable:
    """The compiled function, or the same code as plain Python."""
    return function if parallel else function.py_func

@njit(cache=True, fastmath=fast_math)
def solve_positive_definite(M: np.ndarray, rhs: np.ndarray) -> tuple[bool, np.ndarray]:
    """M^-1 rhs with Cholesky, for a small M, and whether M is positive definite to machine precision.

    np.linalg.solve would raise an error, which parallel code cannot: depending on the thread library, it is lost or
    crashes the caller.
    """
    n, tolerance = len(M), len(M) * np.finfo(M.dtype).eps
    L, x = np.zeros_like(M), rhs.copy()
    for j in range(n):
        pivot = M[j, j]
        for k in range(j):
            pivot -= L[j, k] * L[j, k]
        if pivot <= tolerance * abs(M[j, j]):
            return False, x
        L[j, j] = np.sqrt(pivot)
        for i in range(j + 1, n):
            entry = M[i, j]
            for k in range(j):
                entry -= L[i, k] * L[j, k]
            L[i, j] = entry / L[j, j]
    for column in range(x.shape[1]):
        for i in range(n):
            for k in range(i):
                x[i, column] -= L[i, k] * x[k, column]
            x[i, column] /= L[i, i]
        for i in range(n - 1, -1, -1):
            for k in range(i + 1, n):
                x[i, column] -= L[k, i] * x[k, column]
            x[i, column] /= L[i, i]
    return True, x

@njit(cache=True, fastmath=fast_math)
def riccati_step(A: np.ndarray, B: np.ndarray, Cx: np.ndarray, Cu: np.ndarray,
                 Sk: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray]:
    """Whether there is a gain, the gain and the next cost."""
    x = B.T @ Sk
    y = A.T @ Sk
    solved, gain = solve_positive_definite(Cu + x @ B, x @ A)
    K = -gain
    S = Cx + y @ A + y @ B @ K
    return solved, K, S

@njit(cache=True, fastmath=fast_math)
def quad_form_diag(G: Any, eta_vec: np.ndarray) -> Any:
    weighted = G * eta_vec[:, None]
    return G.T @ weighted

@njit(cache=True, parallel=True, fastmath=fast_math)
def get_state_feedback(K_feedback: np.ndarray, S_feedback: np.ndarray, N: int, A: np.ndarray, B: np.ndarray,
                       eta: np.ndarray, eta_f: np.ndarray, G: Any, G_f: np.ndarray, nx: int, Q_reg: np.ndarray,
                       R_reg: np.ndarray, Q_reg_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    for jj in prange(N + 1):
        Cost_f = quad_form_diag(G_f, eta_f[jj])
        S_feedback[N, jj, :, :] = Q_reg_f + Cost_f

    for jj in prange(N):                 
        for kk in range(N-1, jj-1, -1):   
            Cost_k = quad_form_diag(G, eta[kk, jj])
            Cost_k_xx = Cost_k[:nx, :nx] + Q_reg
            Cost_k_uu = Cost_k[nx:, nx:] + R_reg
            solved, K, S = riccati_step(A[kk], B[kk], Cost_k_xx, Cost_k_uu, S_feedback[kk+1, jj])
            if not solved:
                break
            K_feedback[kk, jj, :, :], S_feedback[kk, jj, :, :] = K, S

    return K_feedback, S_feedback

@njit(cache=True, parallel=True, fastmath=fast_math)
def state_forward_propagate(Phi_x_f: np.ndarray, Phi_u_f: np.ndarray, K_feedback: np.ndarray, A: np.ndarray,
                            B: np.ndarray, N: int, I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    for jj in prange(N + 1):
        Phi_x_f[jj, jj, :, :] = I
        for kk in range(jj, N):
            Phi_u_f[kk, jj] = K_feedback[kk, jj] @ Phi_x_f[kk, jj]

            # close loop dynamics
            A_cl = A[kk] + B[kk] @ K_feedback[kk, jj]
            Phi_x_f[kk + 1, jj] = A_cl @ Phi_x_f[kk, jj]

    return Phi_x_f, Phi_u_f

def generate_state_Phi(N: int, nx: int, nu: int, A: np.ndarray, B: np.ndarray, Q_reg: np.ndarray, R_reg: np.ndarray,
                       Q_reg_f: np.ndarray, eta_x: np.ndarray, eta_x_f: np.ndarray, G: Any, Gf: Any,
                       parallel: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    S_feedback_par = np.zeros((N + 1, N + 1, nx, nx))
    K_feedback_par = np.zeros((N, N + 1, nu, nx))
    K_feedback_par[np.tril_indices(N, m=N + 1)] = np.nan  # until computed
    
    eta_np = contiguous(eta_x)
    eta_f_np = contiguous(eta_x_f)

    Phi_x_f_par = np.zeros((N + 1, N + 1, nx, nx))
    Phi_u_f_par = np.zeros((N + 1, N + 1, nu, nx))
    I = np.eye(nx)

    K_feedback_par, S_feedback_par = kernel(get_state_feedback, parallel)(K_feedback_par, S_feedback_par, N, A, B, eta_np, eta_f_np,
                                                    G, Gf, nx, Q_reg, R_reg, Q_reg_f)
    check_gains(K_feedback_par, "state feedback")

    Phi_x_f_par, Phi_u_f_par = kernel(state_forward_propagate, parallel)(Phi_x_f_par, Phi_u_f_par, K_feedback_par, 
                                                       A, B, N, I)

    return Phi_x_f_par, Phi_u_f_par, K_feedback_par, S_feedback_par

@njit(cache=True, parallel=True, fastmath=fast_math)
def generate_observer_feedback(L_obs: np.ndarray, S_obs: np.ndarray, N: int, A: np.ndarray, C: np.ndarray,
                               E: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    E0Et = E[0] @ E[0].T
    for jj in prange(N + 1):
        S_obs[jj, 0] = E0Et 

    for jj in prange(1, N+1):
        for kk in range(1, jj+1):
            solved, L, S = riccati_step(A[kk-1].T, C[kk-1].T, E[kk]@E[kk].T, F[kk]@F[kk].T, S_obs[jj, kk-1])
            if not solved:
                break
            L_obs[jj, kk, :, :], S_obs[jj, kk, :, :] = L, S
            
    return L_obs, S_obs

@njit(cache=True, parallel=True, fastmath=fast_math)
def observer_forward_propagate(Phi_x_o: np.ndarray, Phi_y_o: np.ndarray, L_obs: np.ndarray, A: np.ndarray,
                               C: np.ndarray, N: int, I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    for jj in prange(N + 1):
        Phi_x_o[jj, jj] = I
        for kk in range(jj, 0, -1):
            A_cl = A[kk - 1] + L_obs[jj, kk].T @ C[kk - 1]
            Phi_x_o[jj, kk - 1] = Phi_x_o[jj, kk] @ A_cl
            Phi_y_o[jj, kk] = Phi_x_o[jj, kk] @ L_obs[jj, kk].T

    return Phi_x_o, Phi_y_o

def generate_observer_Phi(N: int, nx: int, ny: int, A: np.ndarray, C: np.ndarray, E: np.ndarray, F: np.ndarray,
                          parallel: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Phi_y_o_par = np.zeros((N + 1, N + 1, nx, ny))
    Phi_x_o_par = np.zeros((N + 1, N + 1, nx, nx))
    S_obs_par = np.zeros((N + 1, N + 1, nx, nx))
    L_obs_par = np.zeros((N + 1, N + 1, ny, nx))
    L_obs_par[1:, 1:][np.tril_indices(N)] = np.nan  # until computed
    I = np.eye(nx)
    
    L_obs_par, S_obs_par = kernel(generate_observer_feedback, parallel)(L_obs_par, S_obs_par, N, A, C, E, F)
    check_gains(L_obs_par, "observer")
    Phi_x_o_par, Phi_y_o_par = kernel(observer_forward_propagate, parallel)(Phi_x_o_par, Phi_y_o_par, L_obs_par, A, C, N, I)

    return Phi_x_o_par, Phi_y_o_par, L_obs_par, S_obs_par

def comp_seq_par(N: int, seq1: Any, par1: Any, seq2: Any, par2: Any) -> None:
    for jj in range(N):
        for kk in range(jj+1):
            assert np.allclose(seq1[jj,kk], par1[jj,kk], atol=1e-5)
            assert np.allclose(seq2[jj,kk], par2[jj,kk], atol=1e-5)

@njit(cache=True, parallel=True, fastmath=fast_math)
def scan_tightening(N: int, ni: int, ni_f: int, Phi_xx: np.ndarray, Phi_ux: np.ndarray, Phi_xy: np.ndarray,
                    Phi_uy: np.ndarray, E: np.ndarray, F: np.ndarray, G: Any, Gf: Any) -> tuple[np.ndarray, ...]:
    # initialize the backoff
    beta = np.zeros((N, N, ni))  # backoff
    beta_f = np.zeros((N + 1, ni_f))

    sqrt_beta = np.zeros((N, N, ni))
    sqrt_beta_f = np.zeros((N + 1, ni_f))

    sqrt_beta_x = np.zeros((N, N, ni))
    sqrt_beta_x_f = np.zeros((N + 1, ni_f))
    sqrt_beta_y = np.zeros((N, N, ni))
    sqrt_beta_y_f = np.zeros((N + 1, ni_f))

    nx = Phi_xx.shape[2]
    Gx = np.ascontiguousarray(G[:, :nx])
    Gu = np.ascontiguousarray(G[:, nx:])

    # calculate the backoff
    # column-wise
    for jj in prange(N + 1):
        Ejj = E[jj]
        Fjj = F[jj]
        # row-wise
        for kk in range(jj, N):
            # evaluate the 2-norm of each component
            mat_1 = (Gx @ Phi_xx[kk, jj] + Gu @ Phi_ux[kk, jj]) @ Ejj
            mat_2 = (Gx @ Phi_xy[kk, jj] + Gu @ Phi_uy[kk, jj]) @ Fjj

            sqrt_beta_x[kk, jj, :] = np.sqrt(np.sum(mat_1 * mat_1, axis=1))
            sqrt_beta_y[kk, jj, :] = np.sqrt(np.sum(mat_2 * mat_2, axis=1))
            beta[kk, jj, :] = sqrt_beta_x[kk, jj, :] * sqrt_beta_x[kk, jj, :] + sqrt_beta_y[kk, jj, :] * sqrt_beta_y[kk, jj, :]
            sqrt_beta[kk, jj, :] = sqrt_beta_x[kk, jj, :] + sqrt_beta_y[kk, jj, :]
        # terminal conditions
        mat_1 = Gf @ Phi_xx[N, jj] @ Ejj 
        mat_2 = Gf @ Phi_xy[N, jj] @ Fjj 
        sqrt_beta_x_f[jj, :] = np.sqrt(np.sum(mat_1 * mat_1, axis=1))
        sqrt_beta_y_f[jj, :] = np.sqrt(np.sum(mat_2 * mat_2, axis=1))
        beta_f[jj, :] = sqrt_beta_x_f[jj, :] * sqrt_beta_x_f[jj, :] + sqrt_beta_y_f[jj, :] * sqrt_beta_y_f[jj, :]
        sqrt_beta_f[jj, :] = sqrt_beta_x_f[jj, :] + sqrt_beta_y_f[jj, :]
    
    return beta, beta_f, sqrt_beta, sqrt_beta_f, \
            sqrt_beta_x, sqrt_beta_x_f, sqrt_beta_y, sqrt_beta_y_f

def generate_tightening(N: int, ni: int, ni_f: int, Phi_xx: np.ndarray, Phi_ux: np.ndarray, Phi_xy: np.ndarray,
                        Phi_uy: np.ndarray, E: np.ndarray, F: np.ndarray, G: Any, Gf: Any,
                        parallel: bool = True) -> tuple[np.ndarray, ...]:
    responses = (contiguous(Phi) for Phi in (Phi_xx, Phi_ux, Phi_xy, Phi_uy))
    return kernel(scan_tightening, parallel)(N, ni, ni_f, *responses, E, F, G, Gf)

def warmup() -> None:
    """
    compile the parallel function
    """
    print("start warming up Numba for parallel computing")
    N = 2
    nx = 1 
    nu = 1
    ny = 1
    ni = 1
    ni_f = 1
    
    Q_reg = np.eye(nx)
    R_reg = np.eye(nu)
    Q_reg_f = np.eye(nx)
    eta = np.zeros((N, N, ni))
    eta_f = np.zeros((N + 1, ni_f))
    A = np.ones((N, nx, nx))
    B = np.ones((N, nx, nu))
    C = np.ones((N, ny, nx))
    E = np.ones((N + 1, nx, nx))
    F = np.ones((N + 1, ny, ny))
    G = np.ones((ni, nx + nu))
    Gf = np.ones((ni_f, nx))

    generate_state_Phi(N, nx, nu, A, B, Q_reg, R_reg, Q_reg_f, eta, eta_f, G, Gf)
    generate_observer_Phi(N, nx, ny, A, C, E, F)

    Phi_xx = np.zeros((N+1, N+1, nx, nx))
    Phi_ux = np.zeros((N+1, N+1, nu, nx))
    Phi_xy = np.zeros((N+1, N+1, nx, ny))
    Phi_uy = np.zeros((N+1, N+1, nu, ny))
    generate_tightening(N, ni, ni_f, Phi_xx, Phi_ux, Phi_xy, Phi_uy, E, F, G, Gf)

    print("warmup finished")
    print("----------------------")
