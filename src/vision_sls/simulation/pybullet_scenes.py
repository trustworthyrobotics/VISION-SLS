"""PyBullet scenes as cameras: they render the image that the robot sees at a state. Need pybullet.

The robot is placed at each state rather than simulated: the dynamics come from the model, see ModelSimulator.
The perception networks were trained on these images, with the hardware OpenGL renderer that needs the GUI.

They were rendered on an NVIDIA GPU. Those of Apple differ in two details, small to the eye but not to the networks; on a Mac,
ParkingLotCamera makes up for them, while the images of QuadrotorCamera agree as they are. We found both by comparing with the
camera image in the figure of the paper, pixel by pixel:

- textures are one row lower and shrunk differently, see as_on_nvidia;
- NVIDIA rounds the colour and opacity of a transparent body to 8 bits before blending, see ROOF.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data
from pybullet_utils import bullet_client as bc

IMAGE_SIZE = 8 * 64  # pixels, width and height


APPLE = sys.platform == "darwin"
# colour and opacity of the roof of the parking lot, [0.2, 0.2, 0.2, 0.97] in the paper. With the light, NVIDIA blends 45 / 255
# with an opacity of 247 / 255; these are the values that give the same on Apple
ROOF = (0.198, 0.198, 0.198, 247 / 255) if APPLE else (0.2, 0.2, 0.2, 0.97)


def as_on_nvidia(texture: np.ndarray) -> np.ndarray:
    """A texture [height, width, 3] of uint8 that Apple's OpenGL draws as NVIDIA's draws the given one, where it appears at less
    than half its size.

    It is one row higher, and made of blocks of 2 x 2 equal pixels: halved, as OpenGL does for small textures, they give the
    area averages of NVIDIA, also if the size is odd.
    """
    shifted = np.concatenate([texture[1:], texture[-1:]]).astype(float)
    half = _shrink(_shrink(shifted, len(shifted) // 2).swapaxes(0, 1), shifted.shape[1] // 2).swapaxes(0, 1)
    return np.round(half).astype(np.uint8).repeat(2, axis=0).repeat(2, axis=1)


def _shrink(rows: np.ndarray, count: int) -> np.ndarray:
    """count averages of equal, possibly fractional, numbers of rows"""
    total = np.concatenate([np.zeros_like(rows[:1]), np.cumsum(rows, axis=0)])
    ends = np.arange(count + 1) * len(rows) / count
    whole = np.minimum(ends.astype(int), len(rows) - 1)
    return np.diff(total[whole] + (ends - whole)[:, None, None] * rows[whole], axis=0) * count / len(rows)


def _load_texture(env: bc.BulletClient, texture: np.ndarray) -> int:
    from PIL import Image

    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "texture.png"
        Image.fromarray(texture).save(file)
        return env.loadTexture(str(file))


def _connect(gui: bool) -> bc.BulletClient:
    env = bc.BulletClient(connection_mode=p.GUI if gui else p.DIRECT)
    for option in (p.COV_ENABLE_GUI, p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
                   p.COV_ENABLE_RGB_BUFFER_PREVIEW):
        env.configureDebugVisualizer(option, 0)
    env.resetSimulation()
    return env


def _settle(env: bc.BulletClient, steps: int = 1000) -> None:
    for _ in range(steps):
        env.stepSimulation()


def _render(env: bc.BulletClient, view_matrix, projection_matrix) -> np.ndarray:
    if not env.isConnected():
        raise RuntimeError("the PyBullet window was closed: it renders the camera images, so leave it open during a run")
    width, height, rgb, _, _ = env.getCameraImage(IMAGE_SIZE, IMAGE_SIZE, view_matrix, projection_matrix, shadow=True,
                                                  renderer=p.ER_BULLET_HARDWARE_OPENGL)
    return np.array(rgb, dtype=np.uint8).reshape((width, height, 4))[:, :, :-1]


class ParkingLotCamera:
    """A racecar in the parking lot, seen from above. The scene is 3 m further along x than the planner's coordinates."""

    def __init__(self, assets: Path, offset: np.ndarray, gui: bool = True):
        self.offset = np.asarray(offset)
        self.env = env = _connect(gui)
        env.setTimeStep(0.001)
        plane = env.loadURDF(str(assets / "plane_v2/plane_v2.urdf"))
        if APPLE:
            from PIL import Image

            ground = np.asarray(Image.open(assets / "plane_v2/background_v4.png").convert("RGB"))
            env.changeVisualShape(plane, -1, textureUniqueId=_load_texture(env, as_on_nvidia(ground)))
        env.setGravity(0, 0, -10)
        from pybullet_envs.bullet import racecar

        self.robot = racecar.Racecar(env, urdfRootPath=pybullet_data.getDataPath(), timeStep=0.001).racecarUniqueId
        roof = env.createMultiBody(0, env.createCollisionShape(p.GEOM_BOX, halfExtents=[1., 0.75, 0.01]),
                                   env.createVisualShape(p.GEOM_BOX, halfExtents=[1., 0.75, 0.01],
                                                         rgbaColor=ROOF),
                                   basePosition=[1.75, 0, 0.55], baseOrientation=p.getQuaternionFromEuler([0., 0., 0.]))
        env.changeDynamics(roof, -1, lateralFriction=0.7)
        _settle(env)
        self.position, self.orientation = env.getBasePositionAndOrientation(self.robot)
        self.view_matrix = env.computeViewMatrix(cameraEyePosition=[1.6, 0, 2.25], cameraTargetPosition=[1.6, 0, 0],
                                                 cameraUpVector=[0, 1., 0.0])
        self.projection_matrix = env.computeProjectionMatrixFOV(fov=90, aspect=1., nearVal=0.02, farVal=25.5)

    def __call__(self, state: np.ndarray) -> np.ndarray:
        x = state + self.offset
        position = list(self.position)
        position[:2] = x[:2]
        orientation = list(p.getEulerFromQuaternion(self.orientation))
        orientation[-1] = x[2]
        self.env.resetBasePositionAndOrientation(self.robot, position, p.getQuaternionFromEuler(orientation))
        return _render(self.env, self.view_matrix, self.projection_matrix)

    def close(self) -> None:
        if self.env.isConnected():
            self.env.disconnect()


# radius, height, position, colour of the trees
FOREST = (
    (0.1, 2., [1., 1., 1.], [0.5, 0.0, 0.0, 1]), (0.1, 2.5, [-1.5, 4., 1.25], [0.0, 0.5, 0.0, 1]),
    (0.1, 3., [0.5, 3., 1.5], [0.0, 0.0, 0.5, 1]), (0.1, 1., [-0.5, 1., 0.5], [0.8, 0.7, 0.3, 1]),
    (0.1, 1.5, [-1, 2.5, 0.75], [0.0, 0.7, 0.7, 1]), (0.1, 2.25, [2.25, 4.5, 1.125], [0.75, 0.2, 0.0, 1]),
    (0.1, 2.75, [0.25, 4.5, 1.375], [0.25, 0.75, 0.0, 1]), (0.1, 3.25, [2.3, 3., 1.625], [0.75, 0.75, 0.75, 1]),
    (0.1, 3.25, [-2.3, 0.5, 1.625], [0.2, 0.0, 0.0, 1]), (0.1, 1.75, [1.5, 4.5, 0.875], [0.2, 0.3, 0.7, 1]),
    (0.1, 3.5, [-2.25, 1.5, 1.75], [1, 0.5, 0, 1]), (0.1, 3.5, [-2.25, 3.5, 1.75], [0.5, 0.1, 0.7, 1]),
    (0.1, 3.5, [2.25, 1.5, 1.75], [0., 1, 0.3, 1]), (0.1, 3.5, [2.25, -0.5, 1.75], [0.93, 0, 1, 1]),
    (0.1, 3.5, [-2.25, -0.5, 1.75], [0.1, 0.8, 0.0, 1]), (0.1, 3.5, [-1, 4.5, 1.75], [1, 0.35, 0, 1]),
    (0.1, 3.5, [1, 4.5, 1.75], [1, 1, 0.0, 1]), (0.1, 3.5, [2.25, 0.5, 1.75], [1, 0.35, 0.4, 1]),
    (0.1, 3.5, [-2.25, 2.5, 1.75], [1, 1, 1, 1]), (0.1, 1.75, [-0.5, 4.5, 0.875], [0., 0.2, 0., 1]),
    (0.1, 3.5, [-2, -0.75, 1.75], [1, 0.35, 0, 1]), (0.1, 3.5, [-1, -0.75, 1.75], [1, 0.8, 0.0, 1]),
    (0.1, 3.5, [0, -0.75, 1.75], [0.4, 0.35, 1, 1]), (0.1, 3.5, [1, -0.75, 1.75], [0.3, 0.3, 0.3, 1]),
    (0.1, 1.75, [2, -0.75, 0.875], [0.5, 0.2, 0., 1]),
)


class QuadrotorCamera:
    """The front camera of a quadrotor in a snowy forest, looking along the y axis of its body.

    The tilt angles theta_x and theta_y of the state are rendered as rotations about the y and z axes.
    """

    def __init__(self, assets: Path, gui: bool = True):
        self.env = env = _connect(gui)
        env.setTimeStep(0.001)
        self.robot = env.loadURDF(str(assets / "cf2p/cf2p.urdf"), globalScaling=0.04)
        for urdf in ("plane_v4_snow/plane_v4_snow.urdf", "wall/snow_left.urdf", "wall/snow_right.urdf",
                     "wall/snow_center.urdf"):
            env.loadURDF(str(assets / urdf))
        env.setGravity(0, 0, -10)
        for radius, height, position, color in FOREST:
            tree = env.createMultiBody(0., env.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height),
                                       env.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=color),
                                       basePosition=position, baseOrientation=p.getQuaternionFromEuler([0, 0., 0.]))
            env.changeDynamics(tree, -1, lateralFriction=1.5, spinningFriction=0.1)
        _settle(env)
        self.position = env.getBasePositionAndOrientation(self.robot)[0]
        self.projection_matrix = env.computeProjectionMatrixFOV(fov=90, aspect=1., nearVal=0.02, farVal=15.5)

    def __call__(self, state: np.ndarray) -> np.ndarray:
        x = state[[0, 1, 2, 6, 7]]  # position, then the two tilt angles
        position = list(self.position)
        position[:3] = x[:3]
        self.env.resetBasePositionAndOrientation(self.robot, position, p.getQuaternionFromEuler([0., x[3], x[4]]))
        pos, orn = self.env.getBasePositionAndOrientation(self.robot)
        rotation = np.array(self.env.getMatrixFromQuaternion(orn)).reshape(3, 3)
        camera, up = rotation.dot(np.array([0, 1, 0])), rotation.dot(np.array([0, 0, 1]))
        eye = np.array(pos) + rotation.dot(np.array([0, 0., -0.]))
        view_matrix = self.env.computeViewMatrix(eye, eye + 0.1 * camera, up)
        return _render(self.env, view_matrix, self.projection_matrix)

    def close(self) -> None:
        if self.env.isConnected():
            self.env.disconnect()


G1_JOINTS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30)  # in the URDF, by state


class G1Camera:
    """The humanoid seen from the front, for videos only: its measurements do not come from images."""

    def __init__(self, gui: bool = True):
        from vision_sls.dyn import G1

        self.env = env = _connect(gui)
        env.setTimeStep(1 / 240)
        env.loadURDF(str(Path(pybullet_data.getDataPath()) / "plane.urdf"))
        env.setGravity(0, 0, 0)
        self.robot = env.loadURDF(str(Path(G1.__path__[0]) / "g1_23dof.urdf"), globalScaling=0.5)
        _settle(env)
        self.view_matrix = None  # looks at where the first image is taken
        self.projection_matrix = env.computeProjectionMatrixFOV(fov=90, aspect=1., nearVal=0.02, farVal=25.5)

    def __call__(self, state: np.ndarray) -> np.ndarray:
        base = np.array(state[:3], dtype=float)
        base[2] -= 0.4
        self.env.resetBasePositionAndOrientation(self.robot, base, state[3:7] / np.linalg.norm(state[3:7]))
        for i, joint in enumerate(G1_JOINTS):
            self.env.resetJointState(self.robot, joint, state[i + 7])
        if self.view_matrix is None:
            target = np.array(self.env.getBasePositionAndOrientation(self.robot)[0])
            self.view_matrix = self.env.computeViewMatrix(cameraEyePosition=list(target + np.array([1., 0., 0.5])),
                                                          cameraTargetPosition=list(target), cameraUpVector=[0, 0, 1.0])
        return _render(self.env, self.view_matrix, self.projection_matrix)

    def close(self) -> None:
        if self.env.isConnected():
            self.env.disconnect()
