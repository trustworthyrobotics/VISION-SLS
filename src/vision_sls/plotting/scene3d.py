"""Plans in three dimensions, between vertical cylinders."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4))  # bottom, top, -y, +y, +x, -x
CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])


def box_faces(center: np.ndarray, half: np.ndarray) -> list[list[tuple[float, ...]]]:
    """The corners of each face of a box along the axes."""
    corners = [tuple(corner) for corner in np.asarray(center) + CORNERS * np.abs(half)]
    return [[corners[i] for i in face] for face in FACES]


def draw_boxes_3d(ax: Any, centers: np.ndarray, sizes: np.ndarray, color: str) -> None:
    """The tube of a position, as one box per step.

    :param centers: [3, steps]
    :param sizes: to each side, [3, steps]
    """
    for center, size in zip(centers.T, sizes.T, strict=True):
        ax.add_collection3d(Poly3DCollection(box_faces(center, size), facecolors=color, edgecolors="none", alpha=0.18))


def draw_cylinders(ax: Any, circles: Sequence[tuple[Any, float]], z: tuple[float, float], floor: float, points: int = 40) -> None:
    """Vertical cylinders, and their circles on the floor.

    :param circles: (centre, radius) each, such as obstacles
    :param z: lowest and highest point
    """
    angles, heights = np.meshgrid(np.linspace(0, 2 * np.pi, points), np.linspace(*z, points))
    around = np.linspace(0, 2 * np.pi, 200)
    for (x, y), radius in circles:
        ax.plot_surface(x + radius * np.cos(angles), y + radius * np.sin(angles), heights, color="red", alpha=0.15, linewidth=0)
        ax.plot(x + radius * np.cos(around), y + radius * np.sin(around), floor, color="red", linewidth=1.6, alpha=0.9)
