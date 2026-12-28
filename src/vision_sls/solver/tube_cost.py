"""How the cost of the tube changes with the plan, which is what makes the plan gather information."""

from typing import Any

import casadi as ca
import numpy as np

from vision_sls.solver.tube import SystemResponse, TubeWeights


class TubeCostModel:
    """Gradient and Hessian of the tube cost with respect to the plan, for a fixed response.

    :param delayed_noise: noise j of the sensor comes from the state before, as in Linearizer.along, not from state j
    :param delayed_process_noise: noise j of the process comes from the step before, as in Linearizer.along
    :param convex: drop the negative curvature of the Hessian

    If the noise does not depend on the plan, both are zero, and are not derived: that takes minutes for 150 steps."""

    MIN_CURVATURE = 0.01

    def __init__(self, m: Any, N: int, weights: TubeWeights, E_fun: ca.Function, F_fun: ca.Function, *,
                 delayed_noise: bool = True, delayed_process_noise: bool = True, convex: bool = True):
        self.convex = convex
        nx, nu, times = m.nx, m.nu, range(N + 1)
        self.stages = [slice(k * (nx + nu), k * (nx + nu) + (nx + nu if k < N else nx)) for k in times]
        plan = ca.SX.sym("plan", nx * (N + 1) + nu * N + m.ni_f)
        x = [plan[k * (nx + nu):k * (nx + nu) + nx] for k in times]
        u = [plan[k * (nx + nu) + nx:(k + 1) * (nx + nu)] for k in range(N)] + [ca.DM.zeros(nu, 1)]
        E_steps = [max(k - 1, 0) if delayed_process_noise else k for k in times]
        E = [E_fun(x[k], u[k]) for k in E_steps]
        F = [F_fun(x[max(k - 1, 0)] if delayed_noise else x[k]) for k in times]
        self.size = plan.shape[0]
        self.constant = not ca.depends_on(ca.veccat(*E, *F), plan)
        if self.constant:
            return

        Phi_xx, Phi_ux, Phi_xy, Phi_uy = (
            [[ca.SX.sym(f"{name}_{k}_{j}", *shape) for j in times] for k in times]
            for name, shape in (("xx", (nx, m.nw)), ("ux", (nu, m.nw)), ("xy", (nx, m.nv)), ("uy", (nu, m.nv)))
        )

        Q, R, Q_f = (ca.DM(np.sqrt(weight)) for weight in (weights.Q, weights.R, weights.Q_f))
        cost = ca.SX(0)
        for j in range(N):
            for k in range(j, N):
                cost += ca.sumsqr(Q @ Phi_xx[k][j] @ E[j]) + ca.sumsqr(R @ Phi_ux[k][j] @ E[j])
                cost += ca.sumsqr(Q @ Phi_xy[k][j] @ F[j]) + ca.sumsqr(R @ Phi_uy[k][j] @ F[j])
        for j in times:
            cost += ca.sumsqr(Q_f @ Phi_xx[N][j] @ E[j]) + ca.sumsqr(Q_f @ Phi_xy[N][j] @ F[j])

        blocks = [sum(Phi, []) for Phi in (Phi_xx, Phi_ux, Phi_xy, Phi_uy)]
        cost_fun = ca.Function("tube_cost", [plan, *sum(blocks, [])], [cost])

        # differentiate through MX: far smaller expressions than SX
        z = ca.MX.sym("plan", plan.shape[0])
        phi = [[ca.MX.sym("Phi", *block.shape) for block in group] for group in blocks]
        tube_cost = cost_fun(z, *sum(phi, []))
        inputs = [z] + [ca.vertcat(*map(ca.vec, group)) for group in phi]
        self.gradient_fun = ca.Function("tube_cost_gradient", inputs, [ca.jacobian(tube_cost, z).T])
        self.hessian_fun = ca.Function("tube_cost_hessian", inputs, [ca.hessian(tube_cost, z)[0]])

    def quadratize(self, plan: np.ndarray, response: SystemResponse) -> tuple[ca.DM, ca.DM]:
        if self.constant:
            return ca.DM.zeros(self.size, 1), ca.DM(self.MIN_CURVATURE * np.eye(self.size))
        # each block column by column, as CasADi stores it
        blocks = [tensor.transpose(0, 1, 3, 2).ravel().astype(float) for tensor in (response.xx, response.ux, response.xy, response.uy)]
        hessian = np.array(self.hessian_fun(plan, *blocks))
        curved = self.convexify(hessian) if self.convex else hessian + self.MIN_CURVATURE * np.eye(len(hessian))
        return self.gradient_fun(plan, *blocks), ca.DM(curved)

    def convexify(self, hessian: np.ndarray) -> np.ndarray:
        """Raise the curvature to MIN_CURVATURE: the QP solvers need a convex cost. The time steps are not coupled."""
        convex = self.MIN_CURVATURE * np.eye(len(hessian))
        for stage in self.stages:
            block = hessian[stage, stage]
            curvature, directions = np.linalg.eigh((block + block.T) / 2)
            convex[stage, stage] += directions @ np.diag(np.maximum(curvature, 0)) @ directions.T
        return convex
