"""The numerical back ends that the solvers call through CasADi."""

import casadi as ca
import numpy as np
import pytest


def test_casadi_differentiates():
    x = ca.SX.sym("x", 2)
    jacobian = ca.Function("J", [x], [ca.jacobian(ca.sin(x[0]) + ca.cos(x[1]), x)])
    np.testing.assert_allclose(np.asarray(jacobian([0.3, 0.7])), [[np.cos(0.3), -np.sin(0.7)]], atol=1e-12)


def test_ipopt_solves_a_constrained_problem():
    x = ca.SX.sym("x", 2)
    solver = ca.nlpsol("solver", "ipopt", {"x": x, "f": x.T @ x, "g": x[0] + x[1] - 1},
                       {"ipopt": {"print_level": 0}, "print_time": False})
    sol = solver(x0=[2.0, -1.0], lbg=0, ubg=0)  # min |x|^2 subject to x0 + x1 = 1
    assert solver.stats()["success"]
    np.testing.assert_allclose(np.ravel(sol["x"]), [0.5, 0.5], atol=1e-8)


@pytest.mark.parametrize("plugin", ["qpoases", "osqp"])
def test_qp_solvers_of_the_planner_are_available(plugin):
    # min x0^2 + x1^2 - x0 subject to x0 + x1 <= 0.2
    options = {"printLevel": "none"} if plugin == "qpoases" else {"osqp": {"verbose": False, "eps_abs": 1e-9, "eps_rel": 1e-9}}
    solver = ca.conic("qp", plugin, {"h": ca.DM.eye(2).sparsity(), "a": ca.DM.ones(1, 2).sparsity()}, options)
    sol = solver(h=2 * ca.DM.eye(2), g=ca.DM([-1, 0]), a=ca.DM.ones(1, 2), lba=-ca.inf, uba=0.2)
    np.testing.assert_allclose(np.ravel(sol["x"]), [0.35, -0.15], atol=1e-6)
