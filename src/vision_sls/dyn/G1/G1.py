import os
import sys

import casadi as ca
import numpy as np

from vision_sls.contracts import coordinates
from vision_sls.dyn.model import Model, Vector

base_path = os.path.dirname(__file__)
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")
JOINTS = (*(f"left_{joint}" for joint in LEG), *(f"right_{joint}" for joint in LEG), "waist_yaw",
          *(f"left_{joint}" for joint in ARM), *(f"right_{joint}" for joint in ARM))

class G1(Model):
    """Unitree G1 humanoid with 23 joints, from Pinocchio (generate_ddyn.py), without contacts.

    State [59], configuration q [30] then velocity v [29]:
    - q[0:3] position of the pelvis in the world frame, z up [m];
    - q[3:7] orientation of the pelvis as a quaternion in the order x, y, z, w (scalar last, as Pinocchio and PyBullet),
      from the pelvis frame to the world frame;
    - q[7:30] joint angles [rad], in the order of the comments below;
    - v[0:3] linear [m/s] and v[3:6] angular [rad/s] velocity of the pelvis, both in the pelvis frame;
    - v[6:29] joint velocities [rad/s].
    Input [23]: joint torques [N m], in the order of the joint angles.

    The step of the compiled dynamics is fixed, COMPILED_DT. They return a unit quaternion; the process noise dt E w is
    added after it, to every state, so that the quaternion of a simulated state is not exactly a unit one.
    """

    states = (coordinates("world", x="m", y="m", z="m", qx="1", qy="1", qz="1", qw="1")
              + coordinates("joint", **{joint: "rad" for joint in JOINTS})
              + coordinates("body", vx="m/s", vy="m/s", vz="m/s", wx="rad/s", wy="rad/s", wz="rad/s")  # the pelvis
              + coordinates("joint", **{f"{joint}_rate": "rad/s" for joint in JOINTS}))
    inputs = coordinates("joint", **{f"{joint}_torque": "N m" for joint in JOINTS})

    COMPILED_DT = 0.01  # [s], in generate_ddyn.py

    def __init__(self, dt: float = COMPILED_DT, process_noise: float = 5e-2):
        self.nq = 30
        self.ndq = 29
        self.nx = self.nq + self.ndq

        self.nu = self.ndq - 6
        self.dt = dt    
        self.G = ca.vertcat(np.eye(self.nx + self.nu), -np.eye(self.nx + self.nu))
        q_min = np.array([-10., -10., -10., -1., -1., -1., -1., 
                          -2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618, # left: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
                          -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618, # right: 
                          -2.618, # waist_yaw
                          -3.0892, -1.5882, -2.618, -1.0472, -1.97222205, # left: shoulder_pitch, shoulder_roll, shoulder_yaw, left_elbow, left_wirst
                          -3.0892, -2.2515, -2.618, -1.0472, -1.97222205  # right: 
                          ])
        q_max = np.array([10., 10., 10., 1., 1., 1., 1.,
                          2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
                          2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
                          2.618, 
                          2.6704, 2.2515, 2.618, 2.0944, 1.97222205,
                          2.6704, 1.5882, 2.618, 2.0944, 1.97222205
                          ]) 

        lin_vel_lb = -30.0 * np.ones(3)
        lin_vel_ub = 30.0 * np.ones(3)
        ang_vel_lb = -np.pi * 2 * 20 * np.ones(3)
        ang_vel_ub = np.pi * 2 * 20 * np.ones(3)
        joint_vel_limit = np.pi * 2 * 10 * np.ones(self.ndq - 6)
        joint_vel_lb = -joint_vel_limit
        joint_vel_ub = joint_vel_limit
        v_max = np.concatenate([lin_vel_ub, ang_vel_ub, joint_vel_ub])
        v_min = np.concatenate([lin_vel_lb, ang_vel_lb, joint_vel_lb])

        x_max = np.concatenate([q_max, v_max])
        x_min = np.concatenate([q_min, v_min])
        u_max = 500 * np.ones(self.nu)
        u_min = -u_max

        self.g = np.concatenate((x_max, u_max, -x_min, -u_min))
        self.ni = 2 * (self.nx + self.nu)
        self.Gf = ca.vertcat(np.eye(self.nx), -np.eye(self.nx))
        self.gf = np.concatenate((x_max, -x_min))
        self.ni_f = 2 * self.nx
        self.E = process_noise * np.eye(self.nx)
        self.nw = self.nx
        
        lib = "G1_ddyn.dylib" if sys.platform == "darwin" else "G1_ddyn.so"
        self.ddyn_fun = ca.external("G1_ddyn", os.path.join(base_path, lib), 
                                    {"enable_forward": True, "enable_reverse": True})

    def ddyn(self, x: Vector, u: Vector, w: Vector | None = None, h: float | None = None) -> Vector:
        h = self.dt if h is None else h
        if not np.isclose(h, self.COMPILED_DT):
            raise ValueError(f"the G1 dynamics are compiled for steps of {self.COMPILED_DT} s, got {h}")
        if w is None:
            w = np.zeros(self.nw) if isinstance(x, np.ndarray) else ca.DM.zeros(self.nw, 1)

        return self.ddyn_fun(x, u) + h * self.E @ w
