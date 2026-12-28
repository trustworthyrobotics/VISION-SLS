"""Robust output-feedback planning for nonlinear systems: sequential convex programming around fast-SLS."""

from dataclasses import replace
from typing import Any

import casadi as ca
import numpy as np

from vision_sls.dyn.LTV_OF import LTV_OF
from vision_sls.solver.config import SolverConfig
from vision_sls.solver.fast_OF_SLS import fast_OF_SLS
from vision_sls.solver.iteration import SCPIteration
from vision_sls.solver.linearization import Linearizer
from vision_sls.solver.nlp import NLP
from vision_sls.solver.nlp_multi_goal import NLP as NLP_multi
from vision_sls.solver.ocp import Obstacles
from vision_sls.solver.ocp_of import OCP_OF
from vision_sls.solver.results import SCPSolution, Status
from vision_sls.solver.table import IterationTable
from vision_sls.solver.tube import TubeError, TubeSolver
from vision_sls.solver.tube_cost import TubeCostModel
from vision_sls.solver.validation import check_obstacles, check_problem, check_task


class SCP_OF_SLS(OCP_OF):
    LOOSE_TERMINAL_ITERATIONS = 5  # the first ones may violate the terminal constraints, at a cost; so may a plan that
    # converges by then: see `feasible` of the solution

    def __init__(self, N: int, Q: np.ndarray, R: np.ndarray, m: Any, Qf: np.ndarray, Q_reg: np.ndarray | None = None,
                 R_reg: np.ndarray | None = None, Q_reg_f: np.ndarray | None = None, *, obstacles: Obstacles = (),
                 init_guess: Any = None, config: SolverConfig | None = None, tube: TubeSolver | None = None,
                 **options: Any):
        """:param obstacles: (center, radius) of each circle to avoid in the first two states
        :param init_guess: first guess for IPOPT
        :param tube: how to synthesise the tube, RiccatiTube by default
        :param options: fields of SolverConfig, replacing those of config"""
        check_problem(m, N, Q, R, Qf)
        check_obstacles(obstacles)
        super().__init__(N, Q, R, m, Qf, Q_reg, R_reg, Q_reg_f)
        self.config = replace(config or SolverConfig(), **options)

        initializer = NLP_multi if self.config.multi_goal else NLP
        self.nominal_trajectory_solver = initializer(N, Q, R, m, Qf, obstacles, init_guess)
        self.linearizer = Linearizer(m, delayed_process_noise=self.config.delayed_process_noise)
        self.fast_SLS_solver = fast_OF_SLS(N, Q, R, LTV_OF(m, N), Qf, self.Q_reg, self.R_reg, self.Q_reg_f,
                                           obstacles=obstacles, config=self.config, tube=tube)
        self.H_mat = self.fast_SLS_solver.solver_forward.H_mat
        self.tube_cost_model = None
        if not self.config.certainty_equivalent:
            self.tube_cost_model = TubeCostModel(m, N, self.fast_SLS_solver.weights, self.linearizer.E_fun,
                                                 self.linearizer.F_fun, delayed_noise=self.config.delayed_noise,
                                                 delayed_process_noise=self.config.delayed_process_noise,
                                                 convex=self.config.convex_tube_cost)
        self.reset()

    def reset(self) -> None:
        self._iteration: SCPIteration | None = None
        self.it_data: dict[int, dict[str, Any]] = {}
        self.fast_SLS_solver.reset_solver_to_zeros()

    @property
    def current_iteration(self) -> SCPIteration:
        if self._iteration is None:
            raise RuntimeError("the solver has no iteration yet: call solve first")
        return self._iteration

    def solve(self, x0: np.ndarray, xG: np.ndarray | None = None, obstacles: Obstacles = ()) -> SCPSolution:
        """Plan from x0 to xG, the origin by default, or one goal per row for each time step."""
        xG = np.zeros(self.m.nx) if xG is None else xG
        check_task(x0, xG, self.m.nx, self.N)
        check_obstacles(obstacles)
        if not self.solve_nominal_trajectory(x0, xG):
            return SCPSolution(Status.NO_INITIAL_TRAJECTORY, reason=self.nominal_trajectory_solver.solution["reason"])
        self.goals = np.broadcast_to(xG, (self.N + 1, self.m.nx)).T
        self.goal_offset = self.stack_goals(xG)

        it, verbose = self.current_iteration, self.config.verbose
        table = IterationTable("it (SCP)", "primal", "dual", "cost", "traj_cost", "tube_cost") if verbose else None
        status = Status.MAX_ITERATIONS
        for i in range(self.config.max_iterations):
            it.iterations = i
            try:
                self.update_jacobian(obstacles, i)
                failure, reason = self.socp_step(obstacles), self.fast_SLS_solver.reason
            except TubeError as error:
                failure, reason = Status.NUMERICAL_FAILURE, str(error)
            if failure is not None:
                if verbose:
                    print(f"SCP-SLS: {failure.value} at iteration {i + 1}: {reason}")
                return SCPSolution(failure, i, reason, initial_x=it.initial_x, initial_u=it.initial_u,
                                   extra={"it_data": self.it_data.copy()})
            if i == 0:
                it.initial_backoff_x = it.backoff_x
            if table:
                table.row(i, np.max(it.primal_vec), np.max(it.dual_vec), it.cost, it.cost_nominal, it.cost_tube)
            if np.linalg.norm(it.delta_vec) < self.config.tolerance and it.tube_converged:
                status = Status.CONVERGED
                break
            if self.config.save_it_data:
                self.it_data[i] = it.entries()

        if verbose:
            print(f"SCP-SLS: {status.value} after {i + 1} iterations")
        return SCPSolution.from_iteration(
            status, {**it.entries(), **self.errors(x0, obstacles), **it.response.tensors(), **it.response.matrices(),
                     "it_data": self.it_data.copy()})

    def nominal_cost(self, x: np.ndarray, u: np.ndarray) -> float:
        """Of the distance to the goal, as in the QP and IPOPT."""
        e, e_f = (x - self.goals)[:, :-1], (x - self.goals)[:, -1]
        return float(np.sum(e * (self.Q @ e)) + np.sum(u * (self.R @ u)) + e_f @ self.Qf @ e_f)

    def errors(self, x0: np.ndarray, obstacles: Obstacles) -> dict[str, Any]:
        """What the plan is worth, measured on the nonlinear model and the real constraints, not on those of the QP."""
        it, m, tolerance = self.current_iteration, self.m, self.config.feasibility_tolerance
        x, u, backoff = it.primal_x, it.primal_u, it.backoff
        steps = [np.ravel(self.linearizer.offset_fun(x[:, k], u[:, k], x[:, k + 1])) for k in range(self.N)]
        dynamics_error = float(np.max(np.abs([x[:, 0] - x0, *steps])))

        stage = np.asarray(m.G) @ np.vstack([x[:, :-1], u]) + backoff.T - np.reshape(m.g, (-1, 1))
        terminal = np.asarray(m.Gf) @ x[:, -1] + it.backoff_f - np.ravel(m.gf)
        tube = np.linalg.norm(it.backoff_x[1:, :2], axis=1)
        overlaps = [radius + tube - np.linalg.norm(x[:2, 1:] - np.reshape(center, (2, 1)), axis=0)
                    for center, radius in obstacles]
        violation = float(np.max(np.concatenate([stage.ravel(), terminal, *overlaps]), initial=0.0))
        return {"dynamics_error": dynamics_error, "max_constraint_violation": violation,
                "feasible": dynamics_error <= tolerance and violation <= tolerance}

    def stack_goals(self, xG: np.ndarray) -> np.ndarray:
        """Goals in the order of the QP variables: x0, u0, x1, u1, ..., xN, terminal slacks."""
        if xG.ndim not in (1, 2):
            raise ValueError(f"xG must be one goal or one goal per row, got {xG.ndim} dimensions")
        goals = np.broadcast_to(xG, (self.N + 1, self.m.nx))
        stages = np.hstack([goals[:-1], np.zeros((self.N, self.m.nu))])
        return np.concatenate([stages.ravel(), goals[-1], np.zeros(self.m.ni_f)]).reshape(-1, 1)

    def solve_nominal_trajectory(self, x0: np.ndarray, xG: np.ndarray) -> bool:
        """Trajectory to start from, without noise: the stored one if there is, otherwise solved with IPOPT."""
        if self.config.initialization_file is not None:
            data = np.load(self.config.initialization_file)
            x, u, vec, dual, cost = (data[f"initial_{key}"] for key in ("traj", "input", "vec", "dual_vec", "cost"))
        else:
            solution = self.nominal_trajectory_solver.solve(x0, xG)
            if self.config.verbose:
                print(f"SCP-SLS: initial trajectory {'found' if solution['success'] else 'not found: ' + solution['reason']}")
            if not solution["success"]:
                return False
            x, u, vec, dual, cost = (solution[key] for key in ("primal_x", "primal_u", "primal_vec", "dual_vec", "cost"))

        slacks = np.zeros((self.m.ni_f, 1))
        self._iteration = SCPIteration(primal_x=np.copy(x), primal_u=np.copy(u), initial_x=np.copy(x), initial_u=np.copy(u),
                                       primal_vec=np.concatenate([vec, slacks]), dual_vec=np.copy(dual), cost_nominal=cost)
        return True

    def update_jacobian(self, obstacles: Obstacles = (), cur_iter: int = 0) -> None:
        """Linearise around the current plan and pass the subproblem to fast-SLS."""
        it, fast = self.current_iteration, self.fast_SLS_solver
        lists = self.linearizer.along(it.primal_x, it.primal_u)
        it.A_list, it.B_list, it.C_list = lists["A_list"], lists["B_list"], lists["C_list"]
        it.E_list, it.F_list = lists["E_list"], lists["F_list"]
        it.g_list, it.c_offset_list = lists["g_list"], lists["c_offset_list"]
        fast.update_dynamics_list(it.A_list, it.B_list, it.E_list, it.g_list, it.c_offset_list, obstacles, it.primal_x[:2],
                                  loose_terminal=cur_iter < self.LOOSE_TERMINAL_ITERATIONS)
        fast.update_observer_list(it.C_list, it.F_list)
        if cur_iter == 0:
            it.response = fast.synthesize_unconstrained_tube()

        gradient = 2 * self.H_mat @ (it.primal_vec - self.goal_offset)
        gradient[-self.m.ni_f:] = ca.DM.ones(self.m.ni_f, 1)  # price of the terminal slacks
        if self.tube_cost_model is not None:
            tube_gradient, tube_hessian = self.tube_cost_model.quadratize(it.primal_vec, it.response)
            gradient += tube_gradient
            n_slacks = self.m.ni_f
            step = ca.diagcat(ca.DM.eye(self.H_mat.shape[0] - n_slacks), ca.DM.zeros(n_slacks, n_slacks))
            fast.solver_forward.update_q_cost_quad(tube_hessian + self.config.H_reg_coef * step)
        fast.solver_forward.update_q_cost_lin(gradient)

    def socp_step(self, obstacles: Obstacles = ()) -> Status | None:
        """Solve the subproblem and move the plan. Return why it failed, if it did."""
        it, fast = self.current_iteration, self.fast_SLS_solver
        step = fast.solve(np.zeros(self.m.nx), obstacles, it.primal_x[:2])
        failure = None if step["status"] in (Status.CONVERGED, Status.MAX_ITERATIONS) else step["status"]
        if failure is None:
            it.tube_converged = step["status"] is Status.CONVERGED
            it.primal_x = it.primal_x + step["primal_x"]
            it.primal_u = it.primal_u + step["primal_u"]
            it.primal_vec = it.primal_vec + step["primal_vec"]
            it.delta_vec = np.concatenate([step["primal_x"].ravel(), step["primal_u"].ravel()])
            it.dual_eta, it.dual_eta_f = step["eta"], step["eta_f"]
            it.dual_vec, it.dual_mu, it.dual_mu_f = step["dual_vec"], step["dual_mu"], step["dual_mu_f"]
            it.response = step["response"]
            it.backoff, it.backoff_f = step["backoff"], step["backoff_f"]
            it.backoff_x, it.backoff_u = step["backoff_x"], step["backoff_u"]
            it.backoff_process, it.backoff_process_f = step["backoff_process"], step["backoff_process_f"]
            it.backoff_measurement, it.backoff_measurement_f = step["backoff_measurement"], step["backoff_measurement_f"]

            it.cost_nominal = self.nominal_cost(it.primal_x, it.primal_u)
            it.cost_tube = fast.evaluate_tube_cost()
            it.cost = it.cost_nominal + it.cost_tube
        fast.reset_solver_to_zeros()
        return failure
