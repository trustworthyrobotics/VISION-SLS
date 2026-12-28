import cvxpy as cp
import numpy as np
from scipy.linalg import block_diag, sqrtm

from vision_sls.solver.blocks import block_diagonal, downshift, matrix_to_tensor, tensor_to_matrix
from vision_sls.solver.ocp_of import OCP_OF


class cvxpy_OF_SLS(OCP_OF):
    """
    cvxpy_SLS class is a child of the OCP class. It is used to solve the output-feedback SLS optimal control problem using cvxpy.
    """

    def __init__(self, N, Q, R, m, Qf, delay=False):
        super().__init__(N, Q, R, m, Qf)
        """
        Constructor of the cvxpy_SLS class.
        :param N: int: The horizon length.
        :param Q: numpy array: The state cost matrix.
        :param R: numpy array: The control cost matrix.
        :param m: object: The dynamical system.
        :param Qf: numpy array: The final state cost matrix.
        """
        self.solver_name = 'CLARABEL'  # open source, so that CI can run it
        # a reference: solved far more accurately than the tolerances of the tests, the next one only if one fails
        self.attempts = [(self.solver_name, {'tol_gap_abs': tol, 'tol_gap_rel': tol, 'tol_feas': tol, 'max_iter': 500})
                         for tol in (1e-10, 1e-9)] + [(cp.SCS, {'eps': 1e-9, 'max_iters': 100000})]
        self.problem = None
        self.x0 = None
        self.Phi_xx = None
        self.Phi_ux = None
        self.Phi_xy = None
        self.Phi_uy = None
        self.x = None
        self.u = None
        self.cost = None
        self.delay = delay

        self.initialize_solver()
        # solution list
        self.solution = {}

    def initialize_solver(self):
        """
        Solve the OF SLS optimal control problem using cvxpy.
        :return:
        """
        nx = self.m.nx
        nu = self.m.nu
        ny = self.m.ny
        N = self.N

        self.initialize_list_dynamics()
        A_list = self.A_list
        B_list = self.B_list
        C_list = self.C_list

        E_list = self.E_list
        F_list = self.F_list

        # Define the decision variables
        x = cp.Variable((nx, N + 1), name='primal_x')
        u = cp.Variable((nu, N), name='primal_u')

        # initial conditions parameter
        x0 = cp.Parameter(nx, name='x0')

        Phi_xx = [[cp.Variable((nx, nx), name=f'Phi_xx_{i},{j}') for j in range(N + 1)] for i in range(N + 1)]
        Phi_ux = [[cp.Variable((nu, nx), name=f'Phi_ux_{i},{j}') for j in range(N + 1)] for i in range(N + 1)]
        Phi_xy = [[cp.Variable((nx, ny), name=f'Phi_xy_{i},{j}') for j in range(N + 1)] for i in range(N + 1)]
        Phi_uy = [[cp.Variable((nu, ny), name=f'Phi_uy_{i},{j}') for j in range(N + 1)] for i in range(N + 1)]

        Phi_xx_mat = cp.bmat([[Phi_xx[i][j] for j in range(N + 1)] for i in range(N + 1)])
        Phi_ux_mat = cp.bmat([[Phi_ux[i][j] for j in range(N + 1)] for i in range(N + 1)])
        Phi_xy_mat = cp.bmat([[Phi_xy[i][j] for j in range(N + 1)] for i in range(N + 1)])
        Phi_uy_mat = cp.bmat([[Phi_uy[i][j] for j in range(N + 1)] for i in range(N + 1)])

        Q = self.Q
        R = self.R
        Qf = self.Qf

        cost = 0
        for k in range(N):
            cost += cp.quad_form(x[:, k], Q) + cp.quad_form(u[:, k], R)
        cost += cp.quad_form(x[:, N], Qf)

        Q_reg = self.Q_reg
        R_reg = self.R_reg
        Q_reg_f = self.Q_reg_f

        Q_reg_blk = block_diag(np.kron(np.eye(N), Q_reg), Q_reg_f)
        R_reg_blk = block_diag(np.kron(np.eye(N + 1), R_reg))
        # the last block of R_reg_blk is not used

        F_blk = block_diagonal(F_list)
        E_blk = block_diagonal(E_list)

        Phi_mat = cp.hstack([cp.vstack([Phi_xx_mat, Phi_ux_mat]), cp.vstack([Phi_xy_mat, Phi_uy_mat])])

        # tube cost of the paper: || W^(1/2) Phi diag(E, F) ||_F^2, as vision_sls.solver.tube.tube_cost
        sqrt_weights = sqrtm(block_diag(Q_reg_blk, R_reg_blk)).real
        cost += cp.norm(sqrt_weights @ Phi_mat @ block_diag(E_blk, F_blk), p='fro')**2

        # Define the constraints
        constraints = []

        constraints += [x[:, 0] == x0]
        for k in range(N):
            constraints += [x[:, k + 1] == A_list[k] @ x[:, k] + B_list[k] @ u[:, k]]

        A_blk = block_diagonal(A_list)
        B_blk = block_diagonal(B_list)
        C_blk = block_diagonal(C_list)

        A_blk = block_diag(A_blk, np.zeros((nx, nx)))
        B_blk = block_diag(B_blk, np.zeros((nx, nu)))
        C_blk = block_diag(C_blk, np.zeros((ny, nx)))  # double check this dimension

        Z_downshift = downshift(N + 1, nx)
        I_blk = np.eye(nx * (N + 1))
        Zeros_blk = np.zeros((nx * (N + 1), ny * (N + 1)))

        # system response matrix constraints
        constraints += [(I_blk - Z_downshift @ A_blk) @ Phi_xx_mat - Z_downshift @ B_blk @ Phi_ux_mat == I_blk]
        constraints += [(I_blk - Z_downshift @ A_blk) @ Phi_xy_mat - Z_downshift @ B_blk @ Phi_uy_mat == Zeros_blk]
        if self.delay:
            constraints += [Phi_xx_mat @ (
                I_blk - Z_downshift @ A_blk) - Phi_xy_mat @ Z_downshift @ C_blk == I_blk]
            constraints += [Phi_ux_mat @ (
                    I_blk - Z_downshift @ A_blk) - Phi_uy_mat @ Z_downshift @ C_blk == np.zeros((nu*(N+1), nx*(N+1)))]
        else:
            constraints += [Phi_xx_mat @ (
                    I_blk - Z_downshift @ A_blk) - Phi_xy_mat @ C_blk == I_blk]
            constraints += [Phi_ux_mat @ (
                    I_blk - Z_downshift @ A_blk) - Phi_uy_mat @ C_blk == np.zeros((nu*(N+1), nx*(N+1)))]
        # last block of affine constraint are not used

        # add causal structure constraints
        for k in range(N):
            for j in range(N + 1):
                if j > k:
                    constraints += [Phi_xx[k][j] == np.zeros((nx, nx))]
                    constraints += [Phi_ux[k][j] == np.zeros((nu, nx))]
                    constraints += [Phi_xy[k][j] == np.zeros((nx, ny))]
                    constraints += [Phi_uy[k][j] == np.zeros((nu, ny))]

        # Add state and input constraints
        G = self.m.G
        g = self.m.g

        Gf = self.m.Gf
        gf = self.m.gf

        # add condition on E and F: if there are 0, then we just use the nominal constraints
        for kk in range(N):
            # concatenate state and input
            z = cp.hstack([x[:, kk], u[:, kk]])
            constraints += [G @ z <= g]  # todo check dimensions

        # add terminal constraints
        constraints += [Gf @ x[:, N] <= gf]  # todo check dimensions

        # Add robust state and input constraints
        for kk in range(N):
            z = cp.hstack([x[:, kk], u[:, kk]])
            LHS = G @ z
            for jj in range(kk + 1):
                Phi__x = cp.vstack([Phi_xx[kk][jj], Phi_ux[kk][jj]])
                Phi__y = cp.vstack([Phi_xy[kk][jj], Phi_uy[kk][jj]])
                LHS = LHS + cp.norm(G @ Phi__x @ E_list[jj], p=2, axis=1) + cp.norm(G @ Phi__y @ F_list[jj], p=2,
                                                                                    axis=1)  # todo: double check if it is really E_list[jj] and not E_list[kk]
            constraints += [LHS <= g]

        # add robust terminal constraints
        LHS = Gf @ x[:, N]
        for jj in range(N + 1):
            Phi__x = Phi_xx[N][jj]
            Phi__y = Phi_xy[N][jj]
            LHS += cp.norm(Gf @ Phi__x @ E_list[jj], p=2) + cp.norm(Gf @ Phi__y @ F_list[jj], p=2)

        constraints += [LHS <= gf]

        # Define the problem
        prob = cp.Problem(cp.Minimize(cost), constraints)

        # Define the problem
        self.problem = prob
        self.x0 = x0
        self.x = x
        self.u = u
        self.Phi_xx = Phi_xx
        self.Phi_ux = Phi_ux
        self.Phi_xy = Phi_xy
        self.Phi_uy = Phi_uy
        self.cost = cost

    def solve(self, x0):
        """
        Solve the output feedback SLS optimal control problem using cvxpy.
        :param x0:
        :return: dict: The solution of the optimal control problem. If the problem is infeasible, return False.
        """

        self.x0.value = x0
        for solver, options in self.attempts:  # which one succeeds can depend on the computer
            try:
                self.problem.solve(solver=solver, **options)
            except cp.error.SolverError as e:
                print(f"{solver} failed: {e}")
                continue
            if self.problem.status == cp.OPTIMAL:
                break
            print(f"{solver} stopped with status {self.problem.status}")
        else:
            self.solution['success'] = False
            return self.solution

        self.solution['success'] = True
        # load solution into dictionary
        self.solution_postprocessing()

        return self.solution

    def solution_postprocessing(self):
        """
        Postprocess the solution of the output-feedback SLS optimal control problem.
        :return:
        """
        nx = self.m.nx
        nu = self.m.nu
        ny = self.m.ny
        N = self.N
        self.solution['primal_x'] = self.x.value
        self.solution['primal_u'] = self.u.value
        self.solution['cost'] = self.cost.value

        self.solution['Phi_xx'] = np.array([[
            self.Phi_xx[i][j].value for j in range(self.N + 1)] for i in range(self.N + 1)])
        self.solution['Phi_ux'] = np.array([[
            self.Phi_ux[i][j].value for j in range(self.N + 1)] for i in range(self.N + 1)])
        self.solution['Phi_xy'] = np.array([[
            self.Phi_xy[i][j].value for j in range(self.N + 1)] for i in range(self.N + 1)])
        self.solution['Phi_uy'] = np.array([[
            self.Phi_uy[i][j].value for j in range(self.N + 1)] for i in range(self.N + 1)])

        Phi_xx_mat = tensor_to_matrix(self.solution['Phi_xx'])
        Phi_ux_mat = tensor_to_matrix(self.solution['Phi_ux'])
        Phi_xy_mat = tensor_to_matrix(self.solution['Phi_xy'])
        Phi_uy_mat = tensor_to_matrix(self.solution['Phi_uy'])

        A_list = self.A_list
        B_list = self.B_list
        C_list = self.C_list

        E_list = self.E_list
        F_list = self.F_list

        A_blk = block_diagonal(A_list)
        B_blk = block_diagonal(B_list)
        C_blk = block_diagonal(C_list)

        A_blk = block_diag(A_blk, np.zeros((nx, nx)))
        B_blk = block_diag(B_blk, np.zeros((nx, nu)))
        C_blk = block_diag(C_blk, np.zeros((ny, nx)))  # double check this dimension

        E_blk = block_diagonal(E_list)
        F_blk = block_diagonal(F_list)


        self.solution['Phi_xx_mat'] = Phi_xx_mat
        self.solution['Phi_ux_mat'] = Phi_ux_mat
        self.solution['Phi_xy_mat'] = Phi_xy_mat
        self.solution['Phi_uy_mat'] = Phi_uy_mat
        self.solution['E_mat'] = E_blk
        self.solution['F_mat'] = F_blk
        self.solution['A_mat'] = A_blk
        self.solution['B_mat'] = B_blk
        self.solution['C_mat'] = C_blk

        # evaluation of the backoff based on Phi
        ni = self.m.ni
        ni_f = self.m.ni_f
        # initialize the backoff
        beta_x = np.full((N, N, ni), np.nan)  # backoff
        beta_x_f = np.full((N + 1, ni_f), np.nan)

        # initialize the backoff
        beta_y = np.full((N, N, ni), np.nan)  # backoff
        beta_y_f = np.full((N + 1, ni_f), np.nan)

        # import constraints
        G = self.m.G
        Gf = self.m.Gf

        Phi_xx_mat_E = Phi_xx_mat @ E_blk
        Phi_ux_mat_E = Phi_ux_mat @ E_blk
        Phi_xy_mat_F = Phi_xy_mat @ F_blk
        Phi_uy_mat_F = Phi_uy_mat @ F_blk

        Phi_xx_E = matrix_to_tensor(Phi_xx_mat_E, N + 1, nx, nx)
        Phi_ux_E = matrix_to_tensor(Phi_ux_mat_E, N + 1, nu, nx)
        Phi_xy_F = matrix_to_tensor(Phi_xy_mat_F, N + 1, nx, ny)
        Phi_uy_F = matrix_to_tensor(Phi_uy_mat_F, N + 1, nu, ny)
        # calculate the backoff
        for jj in range(N + 1):
            for kk in range(jj, N):
                # evaluate the 2-norm of each component
                Phi__x = np.vstack([Phi_xx_E[kk, jj], Phi_ux_E[kk, jj]])
                Phi__y = np.vstack([Phi_xy_F[kk, jj], Phi_uy_F[kk, jj]])
                beta_x[kk, jj, :] = np.linalg.norm(G @ Phi__x, axis=1)
                beta_y[kk, jj, :] = np.linalg.norm(G @ Phi__y, axis=1)

            beta_x_f[jj, :] = np.linalg.norm(Gf @ Phi_xx_E[N, jj], axis=1)
            beta_y_f[jj, :] = np.linalg.norm(Gf @ Phi_xy_F[N, jj], axis=1)

        # evaluate new backoff as the sum of the contribution of each disturbance
        backoff = np.nansum(beta_x, axis=1) + np.nansum(beta_y, axis=1)
        backoff_f = np.sum(beta_x_f, axis=0).T + np.nansum(beta_y_f, axis=0).T # transpose to recover convention for time propagation

        self.solution['backoff'] = backoff
        self.solution['backoff_f'] = backoff_f

        self.solution['backoff_x'] = np.vstack((backoff[:, :nx], backoff_f[:nx]))
        self.solution['backoff_u'] = backoff[:, nx:nx + nu]


        return self.solution
