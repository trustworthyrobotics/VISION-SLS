"""What the figures share."""

import numpy as np
import pytest
from matplotlib import pyplot as plt

from vision_sls.plotting.plans import DrawnPlan, DrawnRollouts, draw_boxes, draw_state
from vision_sls.plotting.scene3d import box_faces, draw_boxes_3d, draw_cylinders
from vision_sls.plotting.trajectories import plot_rollouts_in_tube, plot_trajectory, plot_tube, tube_excess


@pytest.fixture(autouse=True)
def no_window():
    plt.switch_backend("Agg")
    yield
    plt.close("all")


CENTER = np.array([[0.0, 1, 2], [3, 3, 3]])
SIZE = np.array([[0.1, 0.1, 0.2], [0.5, 0.5, 0.5]])


def test_trajectory_and_its_tube_have_the_same_colours():
    ax = plot_tube(CENTER, SIZE, 0.5, plot_trajectory(CENTER, 0.5))
    for line, row in zip(ax.lines, CENTER, strict=True):
        np.testing.assert_allclose(line.get_data(), [[0, 0.5, 1], row])
    for line, area, row, size in zip(ax.lines, ax.collections, CENTER, SIZE, strict=True):
        np.testing.assert_allclose(area.get_facecolor()[0][:3], line.get_color()[:3])
        heights = area.get_paths()[0].vertices[:, 1]
        assert heights.min() == pytest.approx((row - size).min()) and heights.max() == pytest.approx((row + size).max())
    with pytest.raises(ValueError, match="shape"):
        plot_tube(CENTER, SIZE.T, 0.5)


def test_rollouts_that_leave_the_tube():
    inside = CENTER + 0.9 * SIZE * np.array([-1, 1])[:, None, None]
    assert tube_excess(CENTER, SIZE, inside) == pytest.approx(-0.01)
    outside = inside.copy()
    outside[1, 0, 2] = 2.5
    assert tube_excess(CENTER, SIZE, outside) == pytest.approx(0.3)
    assert len(plot_rollouts_in_tube(CENTER, SIZE, outside, 0.5).axes) == 2


def test_faces_of_a_box():
    faces = np.array(box_faces(np.array([1.0, 2, 3]), np.array([0.5, -1, 2])))
    assert faces.shape == (6, 4, 3)
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 1])
    assert sorted(np.abs(normals).max(axis=1)) == [2, 2, 4, 4, 8, 8], "the area of each side, twice"
    np.testing.assert_allclose([faces.min(axis=(0, 1)), faces.max(axis=(0, 1))], [[0.5, 1, 1], [1.5, 3, 5]])


def test_boxes_and_cylinders_in_three_dimensions():
    ax = plt.figure().add_subplot(projection="3d")
    draw_boxes_3d(ax, np.zeros((3, 5)), np.full((3, 5), 0.1), "tab:green")
    assert len(ax.collections) == 5
    draw_cylinders(ax, [((0.5, 0.2), 0.1)], (0, 1), floor=-0.5)
    x, y, z = ax.lines[0].get_data_3d()
    np.testing.assert_allclose(np.hypot(x - 0.5, y - 0.2), 0.1)
    np.testing.assert_allclose(z, -0.5)
    ax.figure.canvas.draw()


def test_stored_plan(tmp_path):
    np.savez(tmp_path / "plan.npz", nominal_traj=CENTER, backoff_x=SIZE.T)
    (tmp_path / "plan.json").write_text('{"cost_tube": 2707.59}')
    plan = DrawnPlan.load(tmp_path / "plan.npz")
    np.testing.assert_array_equal(plan.tube, SIZE)
    assert plan.cost_label == "2710"
    np.savez(tmp_path / "rollouts.npz", rollout_states=np.zeros((12, 2, 3)), rollout_states_open=np.ones((12, 2, 3)))
    rollouts = DrawnRollouts.load(tmp_path / "rollouts.npz")
    assert rollouts.closed_loop.shape == rollouts.open_loop.shape == (10, 2, 3) and rollouts.open_loop.all()

    ax = plt.figure().add_subplot()
    draw_state(ax, plan, 1, rollouts.closed_loop, rollouts.open_loop)
    names = ["closed-loop rollout", "open-loop rollout", "reachable set", "optimal trajectory"]
    assert set(ax.get_legend_handles_labels()[1]) == set(names)
    heights = ax.collections[0].get_paths()[0].vertices[:, 1]
    assert (heights.min(), heights.max()) == (2.5, 3.5)


def test_boxes_of_a_tube():
    ax = plt.figure().add_subplot()
    draw_boxes(ax, CENTER, SIZE, color="green")
    box = ax.patches[2]
    np.testing.assert_allclose([*box.get_xy(), box.get_width(), box.get_height()], [1.8, 2.5, 0.4, 1])
