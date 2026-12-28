import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MatplotlibPolygon
from matplotlib.patches import Rectangle as MatplotlibRectangle

from vision_sls.dyn.LTI import LTI
from vision_sls.geometry import minkowski_sum_ellipsoids


class DoubleIntegrator(LTI):
    def __init__(self):
        super().__init__()
        self.dt = 1.
        self.E = 0.05 * np.eye(4)
        self.A = np.array([[1,0,1,0],
                           [0,1,0,1],
                           [0,0,1,0],
                           [0,0,0,1]])
        self.B = np.array([[0,0],
                           [0,0],
                           [1,0],
                           [0,1]])
        self.G = np.vstack((np.eye(6), -np.eye(6)))

        x_max = 10.
        x_min = -10.
        v_max = 2.
        v_min = -2.
        u_max = 1.
        u_min = -1.
        x_max_f = 1.
        x_min_f = -1.
        v_max_f = 0.5
        v_min_f = -0.5
        self.g = np.array([x_max, x_max, v_max, v_max, u_max, u_max, 
                           -x_min, -x_min, -v_min, -v_min, -u_min, -u_min])

        self.Gf = np.vstack((np.eye(4), -np.eye(4)))
        self.gf = np.array([x_max_f, x_max_f, v_max_f, v_max_f, 
                            -x_min_f, -x_min_f, -v_min_f, -v_min_f])

        self.assign_dimensions()

    def replace_constraints(self, x_max, x_min, v_max, v_min, u_max, u_min, x_max_f, x_min_f, v_max_f, v_min_f):
        self.g = np.array([x_max, x_max, v_max, v_max, u_max, u_max, -x_min, -x_min, -v_min, -v_min, -u_min, -u_min])
        self.gf = np.array([x_max_f, x_max_f, v_max_f, v_max_f, -x_min_f, -x_min_f, -v_min_f, -v_min_f])

    @staticmethod
    def get_tubes_x(Phi_x, density=100):
        """
        :param Phi_x:
        :return:
        """
        tubes = []
        for i in range(Phi_x.shape[1]):
            tubes += [minkowski_sum_ellipsoids(Phi_x[i], num_points=density, resample_points=density)]
        return tubes

    def get_constraints(self):
        """
        :return: an array of points that represent the constraints defined by self.G and self.g
        """
        raise NotImplementedError
    @staticmethod
    def plot_tube(tube, ax=None, alternative=False):
        """
        :param ax:
        :param alternative:
        :param tube: a tuple of ellipsoids
        :return: plot the tube
        """
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        if alternative:
            polygon = MatplotlibPolygon(
                tube,
                edgecolor='none',  # No edge color
                facecolor='plum',  # Filled blue background
                alpha=0.5  # Transparency of the background
            )
        else:
            polygon = MatplotlibPolygon(
                tube,
                edgecolor='none',  # No edge color
                facecolor='blue',  # Filled blue background
                alpha=0.5  # Transparency of the background
            )

        ax.add_patch(polygon)

        return ax

    @staticmethod
    def plot_tube_as_rectangle(backoff, center, ax=None):
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(10, 10))

        # Unpack backoff and center
        width, height = 2*backoff[0], 2*backoff[1]
        x_center, y_center = center[0], center[1]

        # Calculate bottom-left corner based on center
        bottom_left_x = x_center - width / 2
        bottom_left_y = y_center - height / 2

        # Create a rectangle with the specified attributes
        rectangle = MatplotlibRectangle(
            (bottom_left_x, bottom_left_y),  # Bottom-left corner
            width,  # Width
            height,  # Height
            facecolor='lightgreen',  # Light green background
            edgecolor='green',  # Green edges
            linewidth=2,  # Edge line width
            alpha=0.3  # Transparency
        )

        ax.add_patch(rectangle)

        return ax
