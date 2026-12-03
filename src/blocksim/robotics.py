"""
Mobile robots: a wheeled platform and a path tracker.

`DifferentialDrive` is the kinematic two-wheel platform -- the model
behind most indoor robots and every line-following exercise -- and
`PurePursuit` is the classical geometric path tracker that steers one
toward a point a fixed distance ahead on the path.

Kinematic, not dynamic
----------------------
`DifferentialDrive` integrates pose from commanded wheel speeds. There is
no mass, no wheel slip and no motor: a speed command is achieved
instantly. That is the right model for planning and for path-tracking
geometry, and the wrong one for anything where traction or motor
bandwidth matters. For those, drive the wheels with
`blocksim.electrical.DCMachine` and put the vehicle dynamics in
`blocksim.vehicle`.

Pure pursuit is geometry, not control
-------------------------------------
The tracker has one tuning parameter, the lookahead distance, and its
behaviour is entirely set by it: short lookahead cuts corners tightly and
oscillates, long lookahead is smooth and cuts them wide. It has no notion
of the vehicle's dynamics and no integral action, so a steady crosswind
or a wheel-speed bias produces a standing offset it will never remove.
It also assumes the path is ahead: a vehicle that starts behind or
alongside its path can latch onto the wrong segment.

Manipulators are elsewhere: `blocksim.manipulator` has the articulated
rigid-body chain, and `blocksim.mechanics` the constrained multibody form.
"""

import numpy as np
from .core import Block

__all__ = ["DifferentialDrive", "PurePursuit"]

# `DCMotor` used to live here. It was a permanent-magnet DC machine, and
# `blocksim.electrical.DCMachine` is the same model with the field made
# explicit -- hold its field current at one and set `Laf` to the torque
# constant and the two are identical. Two blocks for one machine is one
# too many, so this one went.


class DifferentialDrive(Block):
    """Continuous-time Kinematic Differential Drive chassis model.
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
    """Path tracking Pure Pursuit guidance controller.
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

        # 1. the goal point: the first point at least `lookahead` away
        #    SEARCHING FORWARD FROM THE NEAREST ONE.
        #
        #    Searching the whole path in array order instead is the
        #    classic way to get this wrong, and it used to be what this
        #    did: once the robot has driven past a waypoint, that
        #    waypoint is again further than the lookahead, so it wins the
        #    scan and the tracker steers backwards. On a straight path
        #    the robot turned around after the first waypoint and
        #    circled. The only place the bug was invisible was standing
        #    at the path start, which is exactly where the test stood.
        #
        #    The search stays STATELESS on purpose. Carrying a progress
        #    index on `self` would be the other standard fix, but this
        #    block has no declared state and the solver evaluates it at
        #    trial times it may later reject -- so hidden progress would
        #    make the output depend on the integrator's step pattern.
        dists = np.linalg.norm(self.path - np.array([x, y]), axis=1)
        nearest = int(np.argmin(dists))

        idx = np.where(dists[nearest:] >= self.lookahead)[0]
        if len(idx) > 0:
            target = self.path[nearest + idx[0]]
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
