"""Minkowski sums of the tubes, and rotations."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from shapely.geometry import Point, Polygon

from vision_sls.geometry import (
    ellipse,
    minkowski_sum_ellipsoids,
    minkowski_sum_polygons,
    quaternion_to_euler,
    rectangle_corners,
)


def test_minkowski_sum_of_overlapping_squares():
    square1 = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])
    square2 = Polygon([(1, 1), (3, 1), (3, 3), (1, 3)])
    assert minkowski_sum_polygons(square1, square2).equals(Polygon([(1, 1), (5, 1), (5, 5), (1, 5)]))


def test_minkowski_sum_with_an_empty_or_flat_polygon_is_the_other_polygon():
    square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    triangle = Polygon([(0, 0), (1, 0), (0.5, 1)])
    assert minkowski_sum_polygons(Polygon(), square).equals(square)
    assert minkowski_sum_polygons(Polygon([(0, 0), (1, 0), (0.5, 0)]), triangle).equals(triangle)


def test_two_unit_disks_sum_to_a_disk_of_radius_two():
    result, points = minkowski_sum_ellipsoids(np.array([np.eye(2), np.eye(2)]))
    assert points.shape[1] == 2
    assert result.contains(Point(1.95, 0)) and result.contains(Point(0, -1.95))
    assert not result.contains(Point(2.05, 0)) and not result.contains(Point(1.45, 1.45))
    np.testing.assert_allclose(result.area, 4 * np.pi, rtol=1e-2)


def test_sum_of_ellipsoids_adds_their_semi_axes():
    result, _ = minkowski_sum_ellipsoids(np.array([[[1, 0.], [0., 0.001]], [[0.001, 0], [0, 2]]]))
    assert result.contains(Point(0.9, 1.9)) and not result.contains(Point(1.1, 2.1))

    result, _ = minkowski_sum_ellipsoids(np.array([np.eye(2), np.eye(2), np.diag([1., 2.])]))
    assert result.contains(Point(2.5, 0)) and not result.contains(Point(3.5, 0))
    assert result.contains(Point(0, 3.5)) and not result.contains(Point(0, 4.5))


def test_degenerate_ellipsoids_are_segments_or_points():
    # segments of half-length 3 along x and 2 along y, a unit disk and two points: a rectangle with rounded corners
    shapes = np.array([np.zeros((2, 2)), np.diag([3, 1e-4]), np.diag([1e-4, 2]), np.eye(2), np.zeros((2, 2))])
    result, _ = minkowski_sum_ellipsoids(shapes)
    assert result.contains(Point(3.9, 0)) and result.contains(Point(0, 2.9)) and result.contains(Point(3.5, 2.5))
    assert not result.contains(Point(4.1, 0)) and not result.contains(Point(0, 3.1))
    assert not result.contains(Point(3.9, 2.9))  # the corner is rounded


def test_minkowski_sum_of_a_polygon_that_is_not_convex():
    corner = Polygon([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)])  # an L
    square = [(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)]
    total = minkowski_sum_polygons(corner, square)
    assert total.area == pytest.approx(2.5**2 - 1), "its notch stays"


def test_ellipse_of_a_ball_with_more_dimensions():
    """The shadow of a ball: with an orthonormal basis Q, A Q x is the ellipse of A."""
    A = np.array([[2.0, 0.3], [0.0, 0.5]])
    basis = np.linalg.qr(np.random.default_rng(0).normal(size=(4, 2)))[0].T
    flat, shadow = ellipse(A, 400), ellipse(A @ basis, 400)
    assert flat.symmetric_difference(shadow).area < 1e-3 * flat.area
    with pytest.raises(ValueError, match="shape"):
        ellipse(np.eye(3))


def test_corners_of_a_rectangle():
    np.testing.assert_allclose(rectangle_corners((3, 4), 2, 1.5), [[1, 2.5], [5, 2.5], [5, 5.5], [1, 5.5]])


def test_euler_angles_of_a_quaternion():
    for x, y, z, w in Rotation.random(20, random_state=0).as_quat():
        np.testing.assert_allclose(quaternion_to_euler((w, x, y, z)), Rotation.from_quat([x, y, z, w]).as_euler("xyz"), atol=1e-9)
    straight_up = np.sqrt(0.5) * np.array([1 + 1e-15, 0, 1 + 1e-15, 0])  # rounded to slightly more than 90 degrees
    assert quaternion_to_euler(straight_up)[1] == pytest.approx(np.pi / 2)
