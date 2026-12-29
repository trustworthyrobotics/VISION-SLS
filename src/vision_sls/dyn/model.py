from collections.abc import Callable
from typing import TypeAlias

import casadi as ca
import numpy as np

from vision_sls.contracts import Array, Coordinates

# A state, an input, a disturbance or a measurement: numbers from the simulator (which may come back as a ca.DM), or
# CasADi's MX symbols from the solver, which differentiates the result. Not SX: CasADi cannot mix it with MX.
Vector: TypeAlias = np.ndarray | ca.DM | ca.MX


def by_rows(function: ca.Function) -> Callable[..., np.ndarray]:
    """A CasADi function on batches with one row per robot. It computes a matrix column by column, as if called for each."""
    def batched(*arguments: np.ndarray) -> np.ndarray:
        return np.array(function(*(np.asarray(argument).T for argument in arguments))).T

    return batched


class Model:
    """A robot: x_{k+1} = ddyn(x_k, u_k, w_k), with the input u held during the step.

    Conventions of all models, unless their own docstring says otherwise. Units are SI: m, rad, s.

    - Time: a plan has states x_0 ... x_N and inputs u_0 ... u_{N-1}, dt seconds apart. The measurement available at
      step k is that of the state before: y_k = measurement(x_{k-1}, v_k).
    - Disturbances w (process) and v (sensor) have no unit and at most norm 1; the model scales them. In ode, the
      process noise E w adds to the time derivative of the state: E is in state units per second, and one step moves
      the state by about dt E w. E_init and F_init, where a model has them, scale the noise of the initial state and
      of the first measurement, in the units of the state and the measurement.
    - Constraints: G [x; u] <= g at steps 0 ... N-1, Gf x_N <= gf at the last one.
    - Arrays are float64, [nx], [nu], [nw], [nv]; ode, ddyn and measurement also take CasADi expressions. They change
      neither their arguments nor the model.
    """

    states: Coordinates  # name, unit and frame of each entry, which components compare with what they need: RobotNeeds
    inputs: Coordinates
    dt: float  # time step [s]
    nx: int  # states
    nu: int  # inputs
    nw: int  # process disturbances
    ny: int  # measurements
    nv: int  # sensor disturbances
    ni: int  # constraints of a step
    ni_f: int  # terminal constraints
    G: np.ndarray | ca.DM
    g: np.ndarray
    Gf: np.ndarray | ca.DM
    gf: np.ndarray
    E: np.ndarray
    C: np.ndarray  # y = C x without noise
    F: np.ndarray
    discretization_method: str = "rk4"  # or "euler"

    def check(self) -> None:
        """Raise ValueError unless the declared coordinates and all matrices have the sizes nx, nu, ..."""
        name = type(self).__name__
        for kind, size in (("states", self.nx), ("inputs", self.nu)):
            declared = getattr(self, kind, None)
            if declared is None:
                raise ValueError(f"{name} does not declare its {kind}: the name, unit and frame of each entry, see Model")
            if len(declared) != size:
                raise ValueError(f"{name} declares {len(declared)} {kind}, but has {size}")
        shapes = {"G": (self.ni, self.nx + self.nu), "g": (self.ni,), "Gf": (self.ni_f, self.nx), "gf": (self.ni_f,),
                  "C": (self.ny, self.nx), "E": (self.nx, self.nw), "E_init": (self.nx, self.nw), "F": (self.ny, self.nv),
                  "F_init": (self.ny, self.nv)}
        for matrix, shape in shapes.items():
            if hasattr(self, matrix):  # E and F are only there if the noise does not depend on the state
                Array(shape).check(f"{name}.{matrix}", getattr(self, matrix))

    def ode(self, x: Vector, u: Vector, w: Vector) -> Vector:
        """Time derivative of the state."""
        raise NotImplementedError(f"{type(self).__name__} has no ode")

    def ddyn(self, x: Vector, u: Vector, w: Vector | None = None, h: float | None = None) -> Vector:
        """The state after h seconds, by default the time step dt of the model; no disturbance by default."""
        ode = self.ode
        h = self.dt if h is None else h
        if w is None:
            w = np.zeros(self.nw) if isinstance(x, np.ndarray) else ca.DM.zeros(self.nw, 1)

        if self.discretization_method == 'euler':
            # Euler integration: x_k+1 = x_k + h * f(x_k, u_k, w_k)
            xdot = ode(x, u, w)
            x_p = x + h * xdot
        else:
            # Default RK4 integration
            k_1 = ode(x, u, w)
            k_2 = ode(x + 0.5 * h * k_1, u, w)
            k_3 = ode(x + 0.5 * h * k_2, u, w)
            k_4 = ode(x + h * k_3, u, w)
            x_p = x + (1 / 6) * (k_1 + 2 * k_2 + 2 * k_3 + k_4) * h
        
        return x_p

    def batched_step(self) -> Callable[..., np.ndarray]:
        """ddyn for many robots at once: from states [n, nx], inputs [n, nu] and disturbances [n, nw] to states [n, nx].

        CasADi compiles it with the present coefficients of the model: later changes have no effect.
        """
        x, u, w = ca.MX.sym("x", self.nx), ca.MX.sym("u", self.nu), ca.MX.sym("w", self.nw)
        return by_rows(ca.Function("step", [x, u, w], [self.ddyn(x, u, w, self.dt)]))

    def batched_measurement(self) -> Callable[..., np.ndarray]:
        """The measurement equation for many robots at once: from [n, nx] and noise [n, nv] to [n, ny]. See batched_step."""
        x, v = ca.MX.sym("x", self.nx), ca.MX.sym("v", self.nv)
        return by_rows(ca.Function("measurement", [x, v], [self.measurement(x, v)]))

    def measurement(self, x: Vector, v: Vector) -> Vector:
        """What the sensor measures at a state, with noise v; C x without noise."""
        raise NotImplementedError(f"{type(self).__name__} has no measurement")

    def remove_constraints(self) -> None:
        # todo add check on constraint existence
        m = self

        # remove constraints
        m.G = np.zeros((0, m.nx + m.nu))
        m.g = np.zeros((0, 1))
        m.Gf = np.zeros((0, m.nx))
        m.gf = np.zeros((0, 1))
        m.ni = 0
        m.ni_f = 0
