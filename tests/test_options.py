"""The settings that used to be commented-out lines."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from vision_sls.dyn.LTI import LTI
from vision_sls.dyn.turtlebot_of import Turtlebot_OF
from vision_sls.dyn.unicycle_of_perception import Unicycle_OF
from vision_sls.plotting.figures import save
from vision_sls.solver import ocp_of


@pytest.mark.parametrize("model", [Unicycle_OF, Turtlebot_OF])
def test_final_state_can_be_limited(model):
    m = model()
    free = np.asarray(m.gf).ravel()
    m.limit_final_state(position=0.3, speed=0.2)
    limited = np.asarray(m.gf).ravel()
    assert limited.shape == free.shape and (limited <= free).all()
    at = np.zeros(m.nx)
    assert (np.asarray(m.Gf) @ at <= limited).all()
    at[0] = -0.31
    assert not (np.asarray(m.Gf) @ at <= limited).all()


def test_lqr_of_a_linear_model():
    model = LTI()
    model.A, model.B = np.array([[1.0, 0.1], [0, 1.0]]), np.array([[0.0], [0.1]])
    K = model.build_controller(np.eye(2), np.eye(1))
    assert K is model.Kf and np.abs(np.linalg.eigvals(model.A - model.B @ K)).max() < 1


def test_kalman_filter_converges_to_the_riccati_solution():
    A, C, Q, R = np.array([[1.0, 0.1], [0, 1.0]]), np.array([[1.0, 0.0]]), 0.01 * np.eye(2), 0.1 * np.eye(1)
    kalman_step = next(vars(c)["kalman_step"].__func__ for c in vars(ocp_of).values() if "kalman_step" in getattr(c, "__dict__", {}))
    S = np.eye(2)
    for _ in range(500):
        L, S = kalman_step(A, C, Q, R, S)
    predicted = solve_discrete_are(A.T, C.T, Q, R)
    np.testing.assert_allclose(A @ S @ A.T + Q, predicted, atol=1e-8)
    np.testing.assert_allclose(L, predicted @ C.T @ np.linalg.inv(C @ predicted @ C.T + R), atol=1e-8)


def test_figures_are_saved_as_pdf_on_request(tmp_path):
    files = []
    figure = SimpleNamespace(savefig=lambda path, **options: files.append(path.name))
    save(figure, tmp_path / "imgs/a.png")
    save(figure, tmp_path / "imgs/b.png", pdf=True)
    assert files == ["a.png", "b.png", "b.pdf"] and (tmp_path / "imgs").is_dir()
