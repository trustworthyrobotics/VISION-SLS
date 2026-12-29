"""The baseline on the F1/10 car: a safety filter whose margin covers the error of the estimated state.

Written after the article of Yang, Pappas, Mangharam and Lindemann, "Safe perception-based control under stochastic sensor
uncertainty using conformal prediction" (2023, https://arxiv.org/abs/2304.00194), without its code. The article does not
give the nominal controller's gains and reference, nor the function beta: those here are our choice.
"""

import numpy as np

from vision_sls.contracts import RobotNeeds, coordinates
from vision_sls.interfaces import Information, Observations


class RobustCBFPolicy:
    """Drives towards a target, and keeps the estimated position away from the walls beside the hallway.

    The barrier of each wall is the distance h to it, and the velocity is the input. The measurement-robust barrier
    condition of the article is then: velocity towards the wall <= decay * (h(estimate) - margin). It holds for the true
    position while the estimate is less than the margin away from it, from one estimate to the next. A margin of zero is
    the usual barrier function, which trusts the estimate.

    It measures the state of the car itself, in the coordinates of the model.
    """

    information = Information(observes=frozenset({"measurement"}), knows=frozenset({"model"}), measures="state")
    needs = RobotNeeds(coordinates(None, x="m", y="m"), coordinates(None, vx="m/s", vy="m/s"))  # all in one frame

    def __init__(self, walls: tuple[float, float], target: np.ndarray, max_speed: np.ndarray, margin: float = 0.35,
                 decay: float = 1.0, gain: float = 1.0):
        """
        :param walls: x of the left and of the right one [m]
        :param target: position [2], that a proportional controller drives to
        :param max_speed: along x and y [m/s]
        :param margin: Delta of the article [m]
        :param decay: beta(h) = decay * h [1/s]
        :param gain: of the proportional controller [1/s]
        """
        self.walls, self.target, self.max_speed = walls, np.asarray(target), np.asarray(max_speed)
        self.margin, self.decay, self.gain = margin, decay, gain

    def reset(self, env_ids: np.ndarray) -> None:
        pass  # it only uses the last measurement

    def act(self, observations: Observations) -> np.ndarray:
        position = np.asarray(observations["measurement"], dtype=float)[:, :2]
        velocity = self.gain * (self.target - position)
        left, right = self.walls
        lowest = -self.decay * (position[:, 0] - left - self.margin)
        highest = self.decay * (right - position[:, 0] - self.margin)
        velocity[:, 0] = np.clip(velocity[:, 0], lowest, highest)
        return np.clip(velocity, -self.max_speed, self.max_speed)
