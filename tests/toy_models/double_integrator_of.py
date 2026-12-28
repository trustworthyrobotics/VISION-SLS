import matplotlib.pyplot as plt
import numpy as np

from toy_models.double_integrator import DoubleIntegrator
from vision_sls.dyn.LTI_OF import LTI_OF
from vision_sls.geometry import minkowski_sum_polygons


class DoubleIntegrator_OF(LTI_OF):

    def __init__(self):
        super().__init__()
        m = DoubleIntegrator()
        self.A = m.A
        self.B = m.B
        self.E = m.E
        self.dt = m.dt

        self.C = np.eye(4)
        self.F = 0.1 * np.eye(4)
        # self.C = np.eye(4)[:2]
        # self.F = 0.1 * np.eye(4)[:2]

        self.G = m.G
        self.g = m.g
        self.Gf = m.Gf
        self.gf = m.gf

        self.assign_dimensions()

    def replace_constraints(self, x_max, x_min, v_max, v_min, u_max, u_min, x_max_f, x_min_f, v_max_f, v_min_f):
        self.g = np.array([x_max, x_max, v_max, v_max, u_max, u_max, -x_min, -x_min, -v_min, -v_min, -u_min, -u_min])
        self.gf = np.array([x_max_f, x_max_f, v_max_f, v_max_f, -x_min_f, -x_min_f, -v_min_f, -v_min_f])

    def plot_nominal_trajectory(self, X, ax=None):
        """
        :param X: nominal trajectory
        :return: plot the nominal trajectory
        """
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 10))

        x_max = self.g[0]
        x_min = self.g[1]
        # plot horizontal line
        ax.axhline(y=x_min, color='k')
        ax.axhline(y=x_max, color='k')
        # plot vertical line
        ax.axvline(x=x_min, color='k')
        ax.axvline(x=x_max, color='k')

        # plot the nominal trajectory
        ax.plot(X[0, :], X[1, :], 'k.-')

        # plot the initial conditions
        ax.plot(X[0, 0], X[1, 0], 'bo')

        # plot the final conditions
        ax.plot(X[0, -1], X[1, -1], 'go')

    @staticmethod
    def get_tubes_x(Phi_x, density=100):
        #todo: should include E or F
        return DoubleIntegrator.get_tubes_x(Phi_x, density=density)

    @staticmethod
    def plot_tube(points, ax=None, alternative=True):
        return DoubleIntegrator.plot_tube(points, ax=ax, alternative=alternative)

    @staticmethod
    def combine_tubes(tubes_x, tubes_y):
        length = len(tubes_x)
        tubes = []
        for i in range(length):
            polygon_x, points_x = tubes_x[i]
            polygon_y, points_y = tubes_y[i]
            tube = minkowski_sum_polygons(points_x, points_y)
            points = np.array(tube.exterior.coords.xy).T
            # create a tuple of polygon and points
            combined_tube = (tube, points)
            tubes.append(combined_tube)

        return tubes

    @staticmethod
    def plot_tube_as_rectangle(backoff, x, ax=None):
        return DoubleIntegrator.plot_tube_as_rectangle(backoff, x, ax=ax)