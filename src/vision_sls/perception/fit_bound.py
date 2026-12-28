"""Fit the bound of the perception error that the planner uses: a polynomial of the state, at least a constant.

The paper solves a mixed-integer program, which chooses for every calibration sample whether the polynomial or the constant
covers its error, and which few samples of the polynomial part stay uncovered: the solvers mosek, gurobi and scipy, through
cvxpy. It is exact and, from about 500 samples, needs more than a few minutes. The solver lp approximates it with the
polynomial alone, in less than a second and without a licence.
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

SOLVERS = {"mosek": ("MOSEK", "MIO_MAX_TIME"), "gurobi": ("GUROBI", "TimeLimit"), "scipy": ("SCIPY", "time_limit")}


def exponents_up_to(degree: int, nx: int) -> list[tuple[int, ...]]:
    """The powers of every monomial of nx variables up to a degree, in the order of the bounds in
    vision_sls.perception.bounds: 1, x1, x1^2, ..., x0, x0 x1, ..."""
    return [powers for powers in product(range(degree + 1), repeat=nx) if sum(powers) <= degree]


def monomials(x: np.ndarray, degree: int) -> np.ndarray:
    """All monomials of the columns of x [n, nx] up to a degree, [n, terms], in the order of exponents_up_to."""
    return np.stack([np.prod(x ** np.array(powers), axis=1) for powers in exponents_up_to(degree, x.shape[1])], axis=1)


def _fit_lp(terms: np.ndarray, errors: np.ndarray, uncovered: int, theta_max: float) -> np.ndarray:
    """The polynomial alone: a quantile regression tells which samples to leave out, then the lowest one covers the others."""
    from scipy import sparse
    from scipy.optimize import linprog

    (n, k), kept = terms.shape, np.ones(len(errors), bool)
    if uncovered:
        quantile, identity = 1.0 - (uncovered + 0.5) / n, sparse.eye(n)
        cost = np.concatenate([np.zeros(k), np.full(n, quantile), np.full(n, 1.0 - quantile)])  # of errors above and below it
        fit = linprog(cost, A_eq=sparse.hstack([terms, identity, -identity]), b_eq=errors,
                      bounds=[(-theta_max, theta_max)] * k + [(0, None)] * (2 * n))
        kept[np.argsort(terms @ fit.x[:k] - errors)[:uncovered]] = False
    cover = linprog(terms.sum(axis=0), A_ub=-terms[kept], b_ub=-errors[kept], bounds=(-theta_max, theta_max))
    if cover.x is None:
        raise RuntimeError(f"no polynomial with coefficients up to {theta_max:g} covers the errors")
    return np.asarray(cover.x)


@dataclass(frozen=True)
class PolynomialBound:
    """max(polynomial, theta_bias) at the states [n, nx]."""

    theta_poly: np.ndarray  # one coefficient per monomial
    theta_bias: float
    degree: int
    nx: int

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(monomials(x, self.degree) @ self.theta_poly, self.theta_bias)

    def coverage(self, x: np.ndarray, errors: np.ndarray) -> float:
        """Share of the errors [n] within the bound."""
        return float(np.mean(errors <= self(x) + 1e-9))  # the bound touches some samples of its fit

    def save(self, path: str | Path) -> None:
        """In the format of UnicycleNoiseBound and TurtlebotNoiseBound."""
        np.savez(path, theta_poly=self.theta_poly, theta_bias=np.array([self.theta_bias]), degree=self.degree, nx=self.nx)

    def raised(self, degree: int) -> "PolynomialBound":
        """The same bound in the monomials of a higher degree, for a planner that reads a fixed number of coefficients."""
        if degree < self.degree:
            raise ValueError(f"a bound of degree {self.degree} has no form of degree {degree}")
        higher, exponents = exponents_up_to(degree, self.nx), exponents_up_to(self.degree, self.nx)
        theta = np.zeros(len(higher))
        theta[[higher.index(powers) for powers in exponents]] = self.theta_poly
        return PolynomialBound(theta, self.theta_bias, degree, self.nx)


def fit_bound(x: np.ndarray, errors: np.ndarray, degree: int = 3, coverage: float = 0.97, bias_max: float = 0.04,
              relax: bool = True, solver: str = "lp", time_limit: float = 120.0, theta_max: float = 0.5,
              verbose: bool = False, floor: float = 0.0) -> PolynomialBound:
    """The tightest bound that covers the errors.

    :param x: states [n, nx] that the bound depends on
    :param errors: size of the error at each state, [n]
    :param coverage: of the samples that the polynomial takes care of, the share it has to cover
    :param bias_max: largest constant part
    :param relax: leave exactly the allowed share uncovered, also by the constant; else the polynomial covers all of its
        samples, and only the constant leaves some out
    :param solver: lp, or a mixed-integer one: mosek and gurobi, which need a licence, or scipy (HiGHS). bias_max, relax and
        time_limit are for the mixed-integer ones
    :param time_limit: in seconds; the best bound found until then is returned
    :param theta_max: largest coefficient
    :param floor: for the solver lp, the constant part: the bound is nowhere smaller, also where the polynomial dips
        between or outside the samples
    """
    if solver != "lp" and solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}, choose from lp, {', '.join(SOLVERS)}")
    n, terms = len(errors), monomials(x, degree)
    if solver == "lp":
        return PolynomialBound(_fit_lp(terms, errors, int((1.0 - coverage) * n + 1e-9), theta_max), floor, degree, x.shape[1])
    import cvxpy as cp

    big = 1.001 * errors.max()
    theta, bias = cp.Variable(terms.shape[1]), cp.Variable()
    constant, uncovered = cp.Variable(n, boolean=True), cp.Variable(n, boolean=True)
    left_out = (1.0 - coverage) * cp.sum(constant)
    constraints = [terms @ theta >= errors - big * constant - (big * uncovered if relax else 0),
                   bias >= errors - big * (1 - constant) - big * uncovered,
                   cp.sum(uncovered) == left_out if relax else cp.sum(uncovered) <= left_out,
                   bias >= 0, bias <= bias_max, cp.abs(theta) <= theta_max]
    problem = cp.Problem(cp.Minimize(cp.sum(terms @ theta) + 5.0 * n * bias), constraints)
    name, limit = SOLVERS[solver]
    options: dict[str, Any] = {"mosek_params": {f"MSK_DPAR_{limit}": time_limit}} if solver == "mosek" else \
        {"scipy_options": {limit: time_limit}} if solver == "scipy" else {limit: time_limit}
    problem.solve(solver=name, verbose=verbose, **options)
    if theta.value is None or bias.value is None:
        raise RuntimeError(f"{solver} found no bound within {time_limit:g} s: {problem.status}")
    return PolynomialBound(np.asarray(theta.value), float(bias.value), degree, x.shape[1])
