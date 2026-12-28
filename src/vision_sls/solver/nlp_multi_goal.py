from typing import Any

import casadi as ca
import numpy as np

from vision_sls.solver.nlp import NLP as SingleGoalNLP


class NLP(SingleGoalNLP):
    """The same problem with one goal per time step. IPOPT starts at the goals, unless there is an init_guess."""

    def goal_parameter(self) -> tuple[ca.MX, list[ca.MX]]:
        goals = ca.MX.sym("goals", self.m.nx, self.N + 1)
        return ca.vec(goals), ca.horzsplit(goals)

    def solve(self, x0: np.ndarray, goals: np.ndarray) -> dict[str, Any]:
        """:param goals: one per row, [N + 1, nx], or a single one for all steps, [nx]"""
        stacked = np.broadcast_to(goals, (self.N + 1, self.m.nx)).ravel()
        guess = self.init_guess if self.init_guess is not None else np.concatenate([stacked, np.zeros(self.N * self.m.nu)])
        return self._run(x0=guess, p=np.concatenate([x0, stacked]), lbg=self.solver_params["lbg"], ubg=self.solver_params["ubg"])
