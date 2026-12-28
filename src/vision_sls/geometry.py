"""Shapes in the plane, and rotations: Minkowski sums of polygons and ellipses, rectangles, Euler angles."""

from collections.abc import Sequence
from itertools import product
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import triangulate, unary_union

FLAT = 1e-6  # m^2, a polygon with less area counts as a point


def minkowski_sum_polygons(first: Any, second: Any) -> Any:
    """The set of all sums of a point of each polygon, which need not be convex. After a MATLAB code of John D'Errico (2022).

    :param first: a shapely polygon or its corners [n, 2]; the sum with an empty or flat one is the other one
    """
    first, second = (shape if isinstance(shape, Polygon) else Polygon(shape) for shape in (first, second))
    if first.is_empty or np.isclose(first.area, 0, atol=FLAT):
        return second
    if second.is_empty or np.isclose(second.area, 0, atol=FLAT):
        return first
    corners = [[np.array(piece.exterior.coords)[:-1] for piece in convex_pieces(shape)] for shape in (first, second)]
    # the sum of two convex polygons is the convex hull of the sums of their corners
    return unary_union([MultiPoint((a[:, None] + b[None]).reshape(-1, 2)).convex_hull for a, b in product(*corners)])


def convex_pieces(polygon: Polygon) -> list[Polygon]:
    """Triangles, or what is left of them inside a polygon that is not convex."""
    triangles = triangulate(polygon)  # of the convex hull
    if np.isclose(polygon.area, polygon.convex_hull.area):
        return triangles
    # no corner of the polygon is inside a triangle, so its edges cut each triangle from side to side, into convex pieces
    inside = [triangle.intersection(polygon) for triangle in triangles]
    return [piece for shape in inside for piece in getattr(shape, "geoms", [shape])
            if isinstance(piece, Polygon) and not piece.is_empty]


def ellipse(A: np.ndarray, points: int = 100) -> Polygon:
    """The set A x with |x| <= 1, as a polygon.

    :param A: [2, m], also for a ball with more than two dimensions
    """
    if A.ndim != 2 or len(A) != 2:
        raise ValueError(f"A must have shape [2, m], got {A.shape}")
    angles = np.linspace(0, 2 * np.pi, points)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    if A.shape[1] == 2:
        return Polygon(circle @ A.T)
    # the point of the ellipse furthest in each direction d is A A^T d / |A^T d|
    projected = circle @ A
    return Polygon(projected / np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-12) @ A.T)


def resample(corners: np.ndarray, count: int) -> tuple[Polygon, np.ndarray]:
    """A polygon with about count of the corners, evenly spread among them."""
    vertices = np.array(Polygon(corners).exterior.coords)
    kept = vertices[np.round(np.linspace(0, len(vertices) - 1, count)).astype(int)]
    return Polygon(kept), kept


def minkowski_sum_ellipsoids(matrices: np.ndarray, num_points: int = 100, resample_points: int = 100) -> tuple[Polygon, np.ndarray]:
    """The sum of the ellipses A x with |x| <= 1, for each A of the matrices [N, 2, m].

    :param num_points: of the polygon of each ellipse
    :param resample_points: of the polygon after each sum
    :return: the polygon and its corners [n, 2]
    """
    matrices = matrices + 1e-6  # so that none is a point or a segment
    total = ellipse(matrices[0], num_points)
    corners = np.array(total.exterior.coords)
    for matrix in matrices[1:]:
        total = minkowski_sum_polygons(total, ellipse(matrix, num_points))
        total, corners = resample(np.array(total.exterior.coords), resample_points)
    return total, corners


def rectangle_corners(center: Sequence[float], half_width: float, half_height: float) -> np.ndarray:
    """[4, 2]: bottom left, bottom right, top right, top left."""
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    return np.asarray(center) + signs * [half_width, half_height]


def quaternion_to_euler(quaternion: Sequence[float]) -> np.ndarray:
    """Roll, pitch and yaw, in rad, of the rotation Rz(yaw) Ry(pitch) Rx(roll).

    :param quaternion: (w, x, y, z), of length 1
    """
    w, x, y, z = quaternion
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x**2 + y**2))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))  # rounding can take it out of the range
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2))
    return np.array([roll, pitch, yaw])
