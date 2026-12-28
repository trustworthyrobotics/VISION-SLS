from typing import Any

import casadi as ca
import numpy as np

from vision_sls.solver.ocp import OCP, Obstacles


class NLP(OCP):
    def __init__(self, N: int, Q: np.ndarray, R: np.ndarray, m: Any, Qf: np.ndarray, obstacles: Obstacles = (),
                 init_guess: Any = None):
        super().__init__(N, Q, R, m, Qf)
        self.nlp_solver_name = 'ipopt'
        self.solution: dict[str, Any] = {}
        self.solver_params: dict[str, Any] = {}
        self.solver_nominal: Any = None  # the CasADi solver, from initialize_solver
        # Solver options
        self.opts_ipopt: dict[str, Any] = {
            'ipopt.print_level': 0,  # Minimal output
            'print_time': False,  # Disable timing info
            'ipopt.sb': 'yes'  # Silent barrier
        }
        self.verbose = False
        self.init_guess = init_guess

        self.initialize_solver(obstacles)

    def solve(self, x0: np.ndarray, xG: np.ndarray) -> dict[str, Any]:
        if self.init_guess is not None:
            y0 = self.init_guess
        else:
            y0 = self.solver_params['y0']
        lbg = self.solver_params['lbg']
        ubg = self.solver_params['ubg']

        return self._run(x0=y0, p=np.concatenate([x0, xG]), lbg=lbg, ubg=ubg)

    def _run(self, **problem: Any) -> dict[str, Any]:
        """Call IPOPT. Without success, the solution has only the reason."""
        try:
            sol = self.solver_nominal(**problem)
        except RuntimeError as error:  # of CasADi
            self.solution = {"success": False, "reason": f"IPOPT: {error}"}
            return self.solution
        stats = self.solver_nominal.stats()
        if stats["success"]:
            self.solution = {"success": True}
            self._post_process_solution(sol)
        else:
            self.solution = {"success": False, "reason": f"IPOPT: {stats['return_status']}"}
        return self.solution

    def _post_process_solution(self,sol: Any) -> None:
        sol_vec = np.array(sol['x'])
        primal_x, primal_u, primal_vec = self._unpack_y(sol_vec)

        self.solution['primal_vec'] = primal_vec
        self.solution['primal_x'] = primal_x
        self.solution['primal_u'] = primal_u
        self.solution['dual_vec'] = np.array(sol['lam_g'])
        self.solution['cost'] = sol['f']

    def _unpack_y(self, y: Any) -> tuple[np.ndarray, np.ndarray, Any]:
        """
        Given the stacked vector y = [ Z[:,0]; V[:,0];  … ; Z[:,N-1]; V[:,N-1]; Z[:,N] ],
        recover Z of shape (nx, N+1) and V of shape (nu, N).

        y may be a CasADi DM or a 1‑D numpy array/flat list.
        """
        # make sure it’s a flat numpy array
        nx = self.m.nx
        nu = self.m.nu
        N = self.N

        y_arr = np.array(y).flatten()

        sol_vec_x = y_arr[:nx * (N + 1)]
        sol_vec_u = y_arr[nx * (N + 1):]

        primal_x = sol_vec_x.reshape(nx, -1, order='F')
        primal_u = sol_vec_u.reshape(nu, -1, order='F')

        elems = []
        for i in range(N):
            elems.append(primal_x[:, i])
            elems.append(primal_u[:, i])
        elems.append(primal_x[:, N])  # final state

        primal_vec =  ca.vertcat(*elems)

        return primal_x, primal_u, primal_vec

    def goal_parameter(self) -> tuple[ca.MX, list[ca.MX]]:
        """The goal as a parameter of the problem, and the goal of each of the N + 1 steps."""
        goal = ca.MX.sym("goal", self.m.nx)
        return goal, [goal] * (self.N + 1)

    def initialize_solver(self, obstacles: Obstacles) -> None:
        """
        This method initializes the nlp solver for nominal trajectory optimization
        :return:
        """
        N = self.N
        m = self.m

        G = self.m.G
        Gf = self.m.Gf
        g = self.m.g
        gf = self.m.gf

        Z = ca.MX.sym('state', self.m.nx, self.N + 1)
        V = ca.MX.sym('input', self.m.nu, self.N)
        p = ca.MX.sym('p', self.m.nx)
        goal, goals = self.goal_parameter()

        g_eq = ca.vertcat()
        g_ineq = ca.vertcat()

        for i in range(N):  # Python uses 0-based indexing
            g_eq = ca.vertcat(g_eq, Z[:, i + 1] - m.ddyn(Z[:, i], V[:, i], h=self.m.dt))

        g_eq = ca.vertcat(g_eq, Z[:, 0] - p)

        for i in range(N):
            ineq = G @ ca.vertcat(Z[:, i], V[:, i]) - g
            g_ineq = ca.vertcat(g_ineq, ineq)

        ineq = Gf @ Z[:, -1] - gf
        g_ineq = ca.vertcat(g_ineq, ineq)

        # collision avoidance
        for obstacle in obstacles:
            center = ca.DM(obstacle[0])
            rad = obstacle[1]
            for t in range(1, N+1): # assume initial condition should not intersect
                ineq = -ca.sqrt(ca.sumsqr(Z[:2,t] - center) + 1e-8) + rad
                g_ineq = ca.vertcat(g_ineq, ineq)

        f = (Z[:, -1] - goals[N]).T @ self.Qf @ (Z[:, -1] - goals[N])
        for i in range(N):
            f += (Z[:, i] - goals[i]).T @ self.Q @ (Z[:, i] - goals[i]) + V[:, i].T @ self.R @ V[:, i]

        n_ineq = g_ineq.shape[0]
        lbg_ineq = [-ca.inf] * n_ineq
        ubg_ineq = np.zeros(n_ineq)

        n_eq = g_eq.shape[0]
        lbg_eq = np.zeros(n_eq)
        ubg_eq = np.zeros(n_eq)

        g = ca.vertcat(g_eq, g_ineq)
        y = ca.vertcat(ca.reshape(Z, (N + 1) * self.m.nx, 1), ca.reshape(V, N * self.m.nu, 1))

        # Define the NLP problem
        nlp = {
            'x': y,  # Decision variables
            'f': f,  # Objective function
            'p': ca.vertcat(p, goal),
            'g': g
        }

        self.solver_params['lbg'] = ca.vertcat(lbg_eq, lbg_ineq)
        self.solver_params['ubg'] = ca.vertcat(ubg_eq, ubg_ineq)
        self.solver_params['y0'] = np.zeros((self.m.nx * (N + 1) + self.m.nu * N, 1))

        self.solver_nominal = ca.nlpsol('solver', self.nlp_solver_name, nlp, self.opts_ipopt)


