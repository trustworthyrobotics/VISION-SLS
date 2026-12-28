"""The LiDAR of the F1/10 car in its hallway: distances to the walls, by intersecting rays with them."""

import numpy as np

# Of the hallway, from (x, y) to (x, y) [m]. It is 1.5 m wide and leads along y; at its end, another one leads to the right.
WALLS = np.array([[-0.75, -10.0, -0.75, 10.0], [-0.75, 10.0, 20.0, 10.0],
                  [0.75, -10.0, 0.75, 8.5], [0.75, 8.5, 20.0, 8.5]])


class HallwayLidar:
    """The distances [rays] seen at a state (x, y, heading), without noise. A ray that meets no wall in range gives RANGE.

    The rays go from 135 degrees to the right of the heading to 135 degrees to its left.
    """

    RANGE = 5.0  # m
    ANGLES = np.deg2rad(np.linspace(-135.0, 135.0, 64))

    def __call__(self, state: np.ndarray) -> np.ndarray:
        return self.scan(np.asarray(state)[None])[0]

    def scan(self, states: np.ndarray) -> np.ndarray:
        """At many states [n, 3]: [n, rays]."""
        angles = states[:, 2, None] + self.ANGLES
        ray = np.stack([np.cos(angles), np.sin(angles)], axis=-1)[:, :, None]  # [n, rays, 1, 2]
        to_wall = WALLS[:, :2] - states[:, None, None, :2]  # to its first end
        wall = WALLS[:, 2:] - WALLS[:, :2]
        with np.errstate(divide="ignore", invalid="ignore"):  # parallel to the wall
            area = _cross(ray, wall)
            distance, along = _cross(to_wall, wall) / area, _cross(to_wall, ray) / area
        hits = (distance >= 0) & (along >= 0) & (along <= 1)
        return np.minimum(np.where(hits, distance, np.inf).min(axis=-1), self.RANGE)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
