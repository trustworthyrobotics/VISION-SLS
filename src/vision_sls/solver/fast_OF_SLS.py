"""Fast-SLS: plan and tube of a linear system, by alternating a QP and a tube synthesis."""

from dataclasses import replace
from typing import Any

import numpy as np

from vision_sls.solver.config import SolverConfig
from vision_sls.solver.ocp import Obstacles
from vision_sls.solver.ocp_of import OCP_OF
from vision_sls.solver.parallel_riccati import generate_tightening
from vision_sls.solver.qp import QP
from vision_sls.solver.results import Status
from vision_sls.solver.table import IterationTable
from vision_sls.solver.tube import (
    LinearSystem,
    MosekTube,
    RiccatiTube,
    SystemResponse,
    TubeError,
    TubeSolver,
    TubeWeights,
    tube_cost,
)


class fast_OF_SLS(OCP_OF):
    def __init__(self, N: int, Q: np.ndarray, R: np.ndarray, m: Any, Qf: np.ndarray, Q_reg: np.ndarray | None = None,
                 R_reg: np.ndarray | None = None, Q_reg_f: np.ndarray | None = None, *, obstacles: Obstacles = (),
                 config: SolverConfig | None = None, tube: TubeSolver | None = None, **options: Any):
        """:param tube: how to synthesise the tube, RiccatiTube by default
        :param options: fields of SolverConfig, replacing those of config"""
        super().__init__(N, Q, R, m, Qf, Q_reg, R_reg, Q_reg_f)
        self.config = replace(config or SolverConfig(), **options)
        self.tube = tube or (MosekTube() if self.config.tube == "mosek" else RiccatiTube(self.config.parallel))
        self.weights = TubeWeights(self.Q_reg, self.R_reg, self.Q_reg_f)
        self.verbose = self.config.verbose
        self.save_it_data = self.config.save_it_data

        self.initialize_list_dynamics()
        self.solver_forward = QP(N, Q, R, m, Qf, obstacles, self.config.qp_solver)
        self.nominal_lbg = self.solver_forward.lbg

        self.reason: str | None = None  # of the last failure
        self.current_iteration: dict[str, Any] = {}
        self.it_data: dict[int, dict[str, Any]] = {}
        self.reset_solver_to_zeros()

    def solve(self, x0: np.ndarray, obstacles: Obstacles = (), primal_pos: Any = ()) -> dict[str, Any]:
        """Return the last iterate. It is usable if its status is CONVERGED or MAX_ITERATIONS."""
        self.initialize_backoff()
        table = IterationTable("it (fast-SLS)", "primal", "dual", "cost") if self.verbose else None
        status, self.reason = Status.MAX_ITERATIONS, None

        for i in range(self.config.fast_max_iterations):
            failure = self.forward_solve(x0, obstacles)
            if failure is not None:
                status = failure
                break
            self.evaluate_dual_eta()
            try:
                self.backward_solve()
            except TubeError as error:
                status, self.reason = Status.NUMERICAL_FAILURE, str(error)
                break
            self.update_tightening(obstacles, primal_pos)

            if self.check_convergence_socp():
                status = Status.CONVERGED
                break
            if table:
                it = self.current_iteration
                it["cost_tube"] = self.evaluate_tube_cost()
                it["cost"] = it["cost_tube"] + it["cost_nominal"]
                table.row(i, np.max(it["primal_vec"]), np.max(np.nan_to_num(it["eta"])), it["cost"])
            if self.save_it_data:
                self.it_data[i] = self.current_iteration.copy()

        if status in (Status.CONVERGED, Status.MAX_ITERATIONS):
            it = self.current_iteration
            it["cost_tube"] = self.evaluate_tube_cost()
            it["cost"] = it["cost_tube"] + it["cost_nominal"]
        if self.verbose:
            print(f"Fast-SLS: {status.value} after {i + 1} iterations")
        solution = {**self.current_iteration, "status": status, "iterations": i, "it_data": self.it_data.copy(),
                    "reason": self.reason}
        if status is not Status.CONVERGED:
            self.reset_solver_to_zeros()
        return solution

    def reset_solver_to_zeros(self) -> None:
        """Forget the last solution, the tightening and the costs, but keep the dynamics."""
        N, ni, ni_f = self.N, self.m.ni, self.m.ni_f
        for key in ("primal_vec", "primal_x", "primal_u", "dual_vec", "dual_mu", "dual_mu_f",
                    "cost_nominal", "cost_tube", "cost"):
            self.current_iteration[key] = np.nan
        self.current_iteration["eta"] = np.zeros((N, N, ni))
        self.current_iteration["eta_f"] = np.zeros((N + 1, ni_f))
        self.initialize_backoff()

        self.solver_forward.reset_ubg()
        self.solver_forward.reset_q_cost_lin()
        self.solver_forward.reset_q_cost_quad()
        self.solver_forward.lbg = self.nominal_lbg

    def initialize_backoff(self) -> None:
        """Start from a tiny tightening."""
        N, m, beta = self.N, self.m, self.config.min_backoff
        self.current_iteration.update(
            beta=np.full((N, N, m.ni), beta),
            beta_f=np.full((N + 1, m.ni_f), beta),
            backoff=np.full((N, m.ni), N * np.sqrt(beta)),
            backoff_f=np.full(m.ni_f, (N + 1) * np.sqrt(beta)),
            backoff_x=np.zeros((N + 1, m.nx)),
            backoff_u=np.zeros((N, m.nu)),
        )

    def forward_solve(self, x0: np.ndarray, obstacles: Obstacles = ()) -> Status | None:
        """Solve the QP for the plan, with the current tightening. Return why it failed, if it did."""
        solution = self.solver_forward.solve(x0, obstacles)
        if not solution["success"]:
            self.reason = solution["reason"]
            return solution["status"]
        it = self.current_iteration
        it["previous_primal_vec"] = it["primal_vec"]
        for key in ("primal_vec", "primal_x", "primal_u", "dual_vec", "dual_mu", "dual_mu_f"):
            it[key] = solution[key]
        it["cost_nominal"] = solution["cost"]
        return None

    def update_dynamics_list(self, new_list_A: list, new_list_B: list, new_list_E: list | None = None,
                             new_list_g: list | None = None, c_offset_list: list | None = None,
                             obstacles: Obstacles = (), primal_pos: Any = (), loose_terminal: bool = False) -> None:
        self.A_list = new_list_A
        self.B_list = new_list_B
        if new_list_E is not None:
            self.E_list = new_list_E
        if new_list_g is not None:
            self.g_list = new_list_g
        self.solver_forward.update_dynamics(self.A_list, self.B_list, self.E_list, self.g_list, obstacles, primal_pos,
                                            loose_terminal)
        if c_offset_list is not None:
            self.c_offset_list = c_offset_list
            self.solver_forward.offset_constraints(np.hstack(c_offset_list), obstacles)

    def update_observer_list(self, new_list_C: list | None = None, new_list_F: list | None = None) -> None:
        if new_list_C is not None:
            self.C_list = new_list_C
        if new_list_F is not None:
            self.F_list = new_list_F

    def linear_system(self) -> LinearSystem:
        return LinearSystem.stack(self.A_list, self.B_list, self.C_list, self.E_list, self.F_list, self.m.G, self.m.Gf)

    def evaluate_dual_eta(self) -> None:
        """Constraint duals per noise term, the weights of the tube synthesis."""
        N, it = self.N, self.current_iteration
        sqrt_beta = np.sqrt(np.maximum(it["beta"], self.config.min_backoff))
        sqrt_beta_f = np.sqrt(np.maximum(it["beta_f"], self.config.min_backoff))

        eta = np.full((N, N, self.m.ni), np.nan)
        for j in range(N):
            for k in range(j, N):
                eta[k, j] = it["dual_mu"][:, k] / sqrt_beta[k, j] / 2.0
        it["eta"] = eta
        it["eta_f"] = it["dual_mu_f"] / sqrt_beta_f / 2.0

    def synthesize_unconstrained_tube(self) -> SystemResponse:
        """Tube for the current dynamics if no constraint is active. Raises a TubeError if there is none."""
        eta, eta_f = np.zeros((self.N, self.N, self.m.ni)), np.zeros((self.N + 1, self.m.ni_f))
        return self.synthesize_tube(eta, eta_f)

    def synthesize_tube(self, eta: np.ndarray, eta_f: np.ndarray) -> SystemResponse:
        """The only place that calls the backend, whichever it is: every failure becomes a TubeError."""
        try:
            response = self.tube.solve(self.linear_system(), self.weights, eta, eta_f)
        except np.linalg.LinAlgError as error:
            raise TubeError(str(error)) from error
        invalid = [name for name, tensor in response.tensors().items() if not np.isfinite(tensor).all()]
        if invalid:
            raise TubeError(f"the tube is not finite, in {', '.join(invalid)}")
        return response

    def backward_solve(self) -> None:
        """Synthesise the tube for the current duals."""
        it = self.current_iteration
        it["response"] = self.synthesize_tube(it["eta"], it["eta_f"])

    def evaluate_tube_cost(self) -> float:
        return tube_cost(self.linear_system(), self.weights, self.current_iteration["response"])

    def update_tightening(self, obstacles: Obstacles = (), primal_pos: Any = ()) -> None:
        """Tighten the constraints of the QP by the size of the tube."""
        N, nx, nu, ni, ni_f = self.N, self.m.nx, self.m.nu, self.m.ni, self.m.ni_f
        it, system, Phi = self.current_iteration, self.linear_system(), self.current_iteration["response"]

        # the 2-norm of each noise term; _x from the process, _y from the sensor, _f terminal
        beta, beta_f, sqrt_beta, sqrt_beta_f, sqrt_beta_x, sqrt_beta_x_f, sqrt_beta_y, sqrt_beta_y_f = generate_tightening(
            N, ni, ni_f, Phi.xx, Phi.ux, Phi.xy, Phi.uy, system.E, system.F, system.G, system.Gf,
            parallel=self.config.parallel)
        backoff, backoff_f = sqrt_beta.sum(axis=1), sqrt_beta_f.sum(axis=0)
        if self.config.non_robust:
            backoff, backoff_f = np.zeros_like(backoff), np.zeros_like(backoff_f)

        it["previous_backoff"] = it["backoff"]
        it.update(
            beta=beta, beta_f=beta_f, backoff=backoff, backoff_f=backoff_f,
            backoff_x=np.vstack((backoff[:, :nx], backoff_f[:nx])), backoff_u=backoff[:, nx:nx + nu],
            backoff_process=sqrt_beta_x.sum(axis=1), backoff_process_f=sqrt_beta_x_f.sum(axis=0),
            backoff_measurement=sqrt_beta_y.sum(axis=1), backoff_measurement_f=sqrt_beta_y_f.sum(axis=0),
        )

        clearance = []
        for center, radius in obstacles:
            distance = np.linalg.norm(np.asarray(primal_pos)[:, 1:] - np.reshape(center, (2, 1)), axis=0)
            tube = np.linalg.norm(it["backoff_x"][1:, :2], axis=1)
            clearance.append(distance - radius - tube)

        stage = np.vstack([-np.hstack(self.c_offset_list), (np.squeeze(self.g_list[:-1]) - backoff).T])
        terminal = np.squeeze(self.g_list[-1]) - backoff_f
        self.solver_forward.update_ubg(np.concatenate([stage.ravel(order="F"), terminal, *clearance]))

    def check_convergence_socp(self) -> bool:
        it, tolerance = self.current_iteration, self.config.fast_tolerance
        delta_primal = np.max(np.abs(it["primal_vec"] - it["previous_primal_vec"]))
        delta_backoff = np.max(np.abs(it["backoff"] - it["previous_backoff"]))
        return bool(delta_primal <= tolerance and delta_backoff <= tolerance)
