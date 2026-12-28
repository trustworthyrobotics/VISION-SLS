"""Learned bounds of the perception error: how large the measurement noise is at a state.

Each bound was fitted to the images of one simulator, through one perception network, and is only valid for that pair.
The robot models take one to state their measurement equation; the solver differentiates it through CasADi.
"""

from pathlib import Path

import casadi as ca
import numpy as np

from vision_sls.dyn.model import Vector

DATA = Path(__file__).parent / "data"


class UnicycleNoiseBound:
    """Parking lot: polynomial of degree 3 in the position, with x shifted by 3 m, at least theta_bias.

    Fitted on PyBullet images of the parking lot through the DINOv2 network of expe/parking_lot.
    """

    def __init__(self, path: str | Path = DATA / "unicycle_observability_bound_ppoly_097_300000_val_3_0.97_0.04.npz"):
        loaded = np.load(path, allow_pickle=True)
        self.theta_poly, self.theta_bias = loaded["theta_poly"][:, None], loaded["theta_bias"][0]

    def __call__(self, x: Vector, scale: float = 1.0) -> Vector:
        """At a state, a CasADi expression or a numpy array whose first axis is the state."""
        x0 = x[0] + 3  # shift the disturbance map to left by 3
        x1 = x[1]
        theta = self.theta_poly
        e = 1*theta[0,0] + x1*theta[1,0] + x1**2*theta[2,0] + x1**3*theta[3,0] + \
            x0*theta[4,0] + x0*x1*theta[5,0] + x0*x1**2*theta[6,0] + \
            x0**2*theta[7,0] + x0**2*x1*theta[8,0] + x0**3*theta[9,0]
        if isinstance(x, ca.MX):
            return ca.fmax(e, self.theta_bias) * scale
        return np.maximum(e, self.theta_bias) * scale


def quadrotor_monomials() -> ca.Function:
    """The 126 monomials of degree up to 4 in x, y, z and the two tilt angles, in the order of the fit."""
    x = ca.MX.sym("state", 10)
    x0, x1, x2, x3, x4 = x[0] , x[1] , x[2] , x[6], x[7]
    return ca.Function("poly", [x], [1, x4, x4**2, x4**3, x4**4,
        x3, x3 * x4, x3 * x4**2, x3 * x4**3,
        x3**2, x3**2 * x4, x3**2 * x4**2,
        x3**3, x3**3 * x4, x3**4,
        x2, x2 * x4, x2 * x4**2, x2 * x4**3,
        x2 * x3, x2 * x3 * x4, x2 * x3 * x4**2,
        x2 * x3**2, x2 * x3**2 * x4, x2 * x3**3,
        x2**2, x2**2 * x4, x2**2 * x4**2,
        x2**2 * x3, x2**2 * x3 * x4, x2**2 * x3**2,
        x2**3, x2**3 * x4, x2**3 * x3, x2**4,
        x1, x1 * x4, x1 * x4**2, x1 * x4**3,
        x1 * x3,
        x1 * x3 * x4,
        x1 * x3 * x4**2,
        x1 * x3**2,
        x1 * x3**2 * x4,
        x1 * x3**3,
        x1 * x2,
        x1 * x2 * x4,
        x1 * x2 * x4**2,
        x1 * x2 * x3,
        x1 * x2 * x3 * x4,
        x1 * x2 * x3**2,
        x1 * x2**2,
        x1 * x2**2 * x4,
        x1 * x2**2 * x3,
        x1 * x2**3,
        x1**2,
        x1**2 * x4,
        x1**2 * x4**2,
        x1**2 * x3,
        x1**2 * x3 * x4,
        x1**2 * x3**2,
        x1**2 * x2,
        x1**2 * x2 * x4,
        x1**2 * x2 * x3,
        x1**2 * x2**2,
        x1**3,
        x1**3 * x4,
        x1**3 * x3,
        x1**3 * x2,
        x1**4,
        x0,
        x0 * x4,
        x0 * x4**2,
        x0 * x4**3,
        x0 * x3,
        x0 * x3 * x4,
        x0 * x3 * x4**2,
        x0 * x3**2,
        x0 * x3**2 * x4,
        x0 * x3**3,
        x0 * x2,
        x0 * x2 * x4,
        x0 * x2 * x4**2,
        x0 * x2 * x3,
        x0 * x2 * x3 * x4,
        x0 * x2 * x3**2,
        x0 * x2**2,
        x0 * x2**2 * x4,
        x0 * x2**2 * x3,
        x0 * x2**3,
        x0 * x1,
        x0 * x1 * x4,
        x0 * x1 * x4**2,
        x0 * x1 * x3,
        x0 * x1 * x3 * x4,
        x0 * x1 * x3**2,
        x0 * x1 * x2,
        x0 * x1 * x2 * x4,
        x0 * x1 * x2 * x3,
        x0 * x1 * x2**2,
        x0 * x1**2,
        x0 * x1**2 * x4,
        x0 * x1**2 * x3,
        x0 * x1**2 * x2,
        x0 * x1**3,
        x0**2,
        x0**2 * x4,
        x0**2 * x4**2,
        x0**2 * x3,
        x0**2 * x3 * x4,
        x0**2 * x3**2,
        x0**2 * x2,
        x0**2 * x2 * x4,
        x0**2 * x2 * x3,
        x0**2 * x2**2,
        x0**2 * x1,
        x0**2 * x1 * x4,
        x0**2 * x1 * x3,
        x0**2 * x1 * x2,
        x0**2 * x1**2,
        x0**3,
        x0**3 * x4,
        x0**3 * x3,
        x0**3 * x2,
        x0**3 * x1,
        x0**4
    ])


class QuadrotorNoiseBound:
    """Quadrotor: one polynomial of degree 4 per measurement, at least theta_bias.

    The default was fitted on PyBullet images of the snowy forest through the DINOv2 network of expe/quad_perception, and
    is at least 0. expe/rendering/train_head.py fits one to the images of another computer.
    """

    def __init__(self, path: str | Path = DATA / "theta_lp_large_new2_val.npz"):
        loaded = np.load(path)
        self.theta_poly = loaded["theta_poly"]  # [monomials, measurements], float32 as fitted
        if self.theta_poly.shape != (126, 5):
            raise ValueError(f"{path} is no bound of the quadrotor: it needs 126 coefficients for each of 5 measurements")
        self.theta_bias = loaded["theta_bias"] if "theta_bias" in loaded else 0.  # one per measurement, or 0
        self.monomials = quadrotor_monomials()

    def __call__(self, x: Vector, scale: float = 1.0) -> Vector:
        """One value per measurement, at a state: a CasADi expression, a numpy vector, or states in the columns of an array."""
        mons_val = self.monomials(x)
        if isinstance(x, ca.MX):
            e = self.theta_poly.T @ mons_val
            return ca.fmax(ca.vertcat(*e), self.theta_bias) * scale
        e = self.theta_poly.T @ np.array(mons_val).squeeze()
        return np.maximum(e.T, self.theta_bias).T * scale  # also for states in columns


class TurtlebotNoiseBound:
    """TurtleBot: polynomial of degree 3 in the position and heading, at least theta_bias.

    Fitted on the images of the hardware experiment (expe/hardware). The hardware plan does not use it: its measurement
    noise is constant, see Turtlebot_OF.
    """

    def __init__(self, path: str | Path = DATA / "turtlebot_error_bound3_0.95_0.06.npz"):
        loaded = np.load(path, allow_pickle=True)
        self.theta_poly, self.theta_bias = loaded["theta_poly"][:, None], loaded["theta_bias"]

    def __call__(self, x: Vector, scale: float = 1.0) -> Vector:
        x0, x1, x2 = x[0], x[1], x[2]
        theta = self.theta_poly
        e = 1*theta[0,0] + x2*theta[1,0] + x2**2*theta[2,0] + x2**3*theta[3,0] + \
            x1*theta[4,0] + x1*x2*theta[5,0] + x1*x2**2*theta[6,0] + x1**2*theta[7,0] + \
            x1**2*x2*theta[8,0] + x1**3*theta[9,0] + x0*theta[10,0] + x0*x2*theta[11,0] + \
            x0*x2**2*theta[12,0] + x0*x1*theta[13,0] + x0*x1*x2*theta[14,0] + x0*x1**2*theta[15,0] + \
            x0**2*theta[16,0] + x0**2*x2*theta[17,0] + x0**2*x1*theta[18,0] + x0**3*theta[19,0]
        if isinstance(x, ca.MX):
            return ca.fmax(e, self.theta_bias) * scale
        return max(e, self.theta_bias) * scale
