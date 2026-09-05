import numpy as np
from .core import Block

__all__ = ["DifferentialDrive", "PurePursuit"]

# `DCMotor` used to live here. It was a permanent-magnet DC machine, and
# `khimsim.electrical.DCMachine` is the same model with the field made
# explicit -- hold its field current at one and set `Laf` to the torque
# constant and the two are identical. Two blocks for one machine is one
# too many, so this one went.


class DifferentialDrive(Block):
    """
    Continuous-time Kinematic Differential Drive chassis model.
    States:
      [0]: x position (m)
      [1]: y position (m)
      [2]: theta heading (rad)
    Inputs:
      [0]: omega_R (right wheel speed, rad/s)
      [1]: omega_L (left wheel speed, rad/s)
    Outputs:
      [0]: x (m)
      [1]: y (m)
      [2]: theta (rad)
    """

    def __init__(self, radius=0.1, width=0.5, x0=None, name=None):
        self.radius = float(radius)
        self.width = float(width)
        super().__init__(
            num_inputs=2,
            num_outputs=3,
            num_states=3,
            name=name,
            inputs=[("omega_R", "rad/s"), ("omega_L", "rad/s")],
            outputs=[("x", "m"), ("y", "m"), ("theta", "rad")],
            states=[("x", "m"), ("y", "m"), ("theta", "rad")],
        )
        self.x0 = (
            np.zeros(3, dtype=float)
            if x0 is None
            else np.asarray(x0, dtype=float).copy()
        )

    def derivative(self, t, x, u):
        theta = x[2]
        w_r, w_l = u[0], u[1]

        v = (self.radius / 2.0) * (w_r + w_l)
        omega = (self.radius / self.width) * (w_r - w_l)

        dx = v * np.cos(theta)
        dy = v * np.sin(theta)
        dtheta = omega
        return np.array([dx, dy, dtheta])

    def output(self, t, x):
        return x


class PurePursuit(Block):
    """
    Path tracking Pure Pursuit guidance controller.
    Inputs:
      [0:3]: pose [x, y, theta]
    Outputs:
      [0]: v (linear velocity command)
      [1]: omega (angular velocity command)
    """

    def __init__(self, path, lookahead=1.0, v_const=1.0, name=None):
        self.path = np.asarray(path, dtype=float)
        self.lookahead = float(lookahead)
        self.v_const = float(v_const)

        super().__init__(
            num_inputs=3,
            num_outputs=2,
            name=name,
            inputs=[("x", "m"), ("y", "m"), ("theta", "rad")],
            outputs=[("v_cmd", "m/s"), ("omega_cmd", "rad/s")],
        )

    def output(self, u):
        x, y, theta = u[0], u[1], u[2]

        # 1. Find target waypoint on the path
        dists = np.linalg.norm(self.path - np.array([x, y]), axis=1)

        # Select target waypoint
        idx = np.where(dists >= self.lookahead)[0]
        if len(idx) > 0:
            target = self.path[idx[0]]
        else:
            target = self.path[-1]

        # 2. Transform target to local robot coordinates
        dx = target[0] - x
        dy = target[1] - y

        # local y is perpendicular to robot heading
        y_local = -dx * np.sin(theta) + dy * np.cos(theta)

        # Curvature: gamma = 2 * y_local / Ld^2
        gamma = 2.0 * y_local / (self.lookahead**2)
        omega_cmd = self.v_const * gamma

        return np.array([self.v_const, omega_cmd])
