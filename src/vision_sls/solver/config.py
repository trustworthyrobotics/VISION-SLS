"""Options of the output-feedback SLS solvers."""

import math
from dataclasses import dataclass

QP_SOLVERS = ("qpoases", "osqp")


@dataclass(frozen=True)
class SolverConfig:
    H_reg_coef: float = 2.0  # regularisation of the SCP steps
    certainty_equivalent: bool = False  # ignore how the plan changes the tube (no information gathering)
    non_robust: bool = False  # plan without tightening the constraints
    multi_goal: bool = False  # one goal per time step
    initialization_file: str | None = None  # stored initial trajectory, replaces the IPOPT solve

    max_iterations: int = 100  # SCP
    tolerance: float = 1e-3
    accept_unconverged: bool = False  # use the plan of the last iteration when max_iterations is reached
    # The settings of the paper have the next three False, see expe/configs/paper
    delayed_process_noise: bool = True  # the noise that moves the robot to a state is that of the step before
    delayed_noise: bool = True  # the gradient of the tube cost takes the sensor noise one step before, as the tube does
    convex_tube_cost: bool = True  # drop the negative curvature of the tube cost
    fast_max_iterations: int = 25  # fast-SLS, inside each SCP iteration
    fast_tolerance: float = 1e-3
    feasibility_tolerance: float = 1e-3  # largest error of the dynamics and constraints of a plan reported as feasible
    min_backoff: float = 1e-10
    qp_solver: str = "qpoases"  # exact; "osqp" is less accurate but handles large problems
    tube: str = "riccati"  # how the tube is synthesised; "mosek": one SDP, the benchmark, needs a MOSEK licence

    parallel: bool = True  # compile the recursions with Numba and run them in parallel; the first solve waits for it
    verbose: bool = True
    save_it_data: bool = True

    def __post_init__(self) -> None:
        if self.tube not in ("riccati", "mosek"):
            raise ValueError(f"tube must be riccati or mosek, got {self.tube!r}")
        if self.qp_solver not in QP_SOLVERS:
            raise ValueError(f"qp_solver must be {' or '.join(QP_SOLVERS)}, got {self.qp_solver!r}")
        for name in ("H_reg_coef", "tolerance", "fast_tolerance", "feasibility_tolerance", "min_backoff"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        for name in ("max_iterations", "fast_max_iterations"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an integer, got {getattr(self, name)!r}")
        if self.H_reg_coef < 0:
            raise ValueError(f"H_reg_coef must not be negative, got {self.H_reg_coef}")
        for name in ("max_iterations", "tolerance", "fast_max_iterations", "fast_tolerance", "feasibility_tolerance", "min_backoff"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
