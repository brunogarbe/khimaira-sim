"""
Estimation and limiting, for the parts a diagram cannot express directly.

Two blocks that did not fit anywhere else. `KalmanFilter` is a
discrete-time linear estimator; `SaturationDynamic` is a clamp whose
limits are themselves signals.

Most control lives elsewhere
----------------------------
This is not where controllers are. `blocksim.continuous.PIDController`
and `discrete.DiscretePIDController` are the regulators;
`blocksim.analysis` has `trim`, `linearize`, `lqr`, `lqe` and the margins,
which is where a control design starts; and the interconnection algebra
there builds a closed loop out of pieces. `examples/control` shows the
whole route, including handing the linearized model to an external
optimiser and testing the result on the nonlinear plant.

`SaturationDynamic` exists because `discontinuities.Saturation` fixes its
limits at construction. When the limit is itself computed -- a rate
limit that depends on speed, an authority that shrinks with dynamic
pressure -- it has to arrive as a signal, which is what this block takes.
The same warning applies to both: clamping an output does nothing about
an upstream integrator winding up behind it.

`KalmanFilter` is the standard predict-correct recursion on a fixed
linear model, updated on a clock tick. It is the textbook filter and not
a robust one: the model is assumed exact, the noise covariances constant,
and there is no joseph-form update or square-root factorisation, so a
long run with an ill-conditioned covariance can lose symmetry. For a
nonlinear plant, linearize about the current estimate yourself, or reach
for a library built for it.
"""

import numpy as np
from .core import Block

__all__ = ["KalmanFilter", "SaturationDynamic"]


class SaturationDynamic(Block):
    """Limits the input signal between dynamically changing minimum and maximum limits.
    Inputs:
    
      [0]: u (input signal)
      [1]: limit_min
      [2]: limit_max
    """

    def __init__(self, name=None):
        super().__init__(
            num_inputs=3,
            num_outputs=1,
            name=name,
            inputs=[("u", None), ("limit_min", None), ("limit_max", None)],
            outputs=[("y", None)],
        )

    def output(self, u):
        return np.clip(u[0], u[1], u[2])


class KalmanFilter(Block):
    """
    The discrete-time Kalman filter: predict, then correct.

        x[k+1] = A x[k] + B u[k] + w[k]      w ~ N(0, Q)
        y[k]   = C x[k] + v[k]               v ~ N(0, R)

    Inputs  : u0..u{m-1} then y_meas0..y_meas{p-1}
    Outputs : the state estimate, held between ticks
    Discrete: the estimate; the covariance `P` lives on `self`

    `Q` and `R` are the design, and they are a RATIO more than two
    numbers: `Q/R` says how much you trust the model against the
    measurement. Too small a `Q` and the filter believes its model, and
    lags or diverges when the model is wrong; too large and it chases
    the noise and you have an expensive low-pass filter.

    This is the textbook filter, not a robust one. The model is assumed
    exact, the covariances constant, and there is no Joseph-form update
    or square-root factorisation, so a long run with an
    ill-conditioned `P` can lose symmetry. For a nonlinear plant,
    linearize about the current estimate yourself.

    This block owns its estimate on `self` and `output()` takes no `u`,
    so it has no direct feedthrough and can close a loop. It used to be
    written against an API the engine does not offer -- an `xd`
    argument that arrives as `None`, an `update()` whose return value is
    discarded, and no `clock.bind()` -- and so produced NaN for a whole
    run. See `Block`'s docstring for the contract.
    """

    def __init__(self, A, B, C, Q, R, clock, x0=None, P0=None, name=None):
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.C = np.asarray(C, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.clock = clock

        self.n_states = self.A.shape[0]
        self.n_inputs = self.B.shape[1]
        self.n_measurements = self.C.shape[0]

        self.initial_x = (
            np.zeros(self.n_states, dtype=float)
            if x0 is None
            else np.asarray(x0, dtype=float).copy()
        )
        self.initial_P = (
            np.eye(self.n_states, dtype=float)
            if P0 is None
            else np.asarray(P0, dtype=float).copy()
        )

        super().__init__(
            num_inputs=self.n_inputs + self.n_measurements,
            num_outputs=self.n_states,
            num_discrete=self.n_states,
            clock=clock,
            name=name,
            inputs=[(f"u{i}", None) for i in range(self.n_inputs)]
            + [(f"y_meas{i}", None) for i in range(self.n_measurements)],
            outputs=[(f"x_est{i}", None) for i in range(self.n_states)],
            discrete=[(f"xd_est{i}", None) for i in range(self.n_states)],
        )
        # declaring a clock records it; binding is what makes the tick
        # actually reach update()
        self.clock.bind(self)
        self.xd0 = self.initial_x.copy()
        self.xd = self.xd0.copy()
        self.P = self.initial_P.copy()

    def initialize(self):
        super().initialize()
        self.xd = self.xd0.copy()
        self.P = self.initial_P.copy()

    def update(self, t, u):
        control = u[: self.n_inputs]
        measurement = u[self.n_inputs :]

        # 1. predict: where the model says we should be, and how much
        #    less we know for having propagated
        predicted = self.A @ self.xd + self.B @ control
        covariance = self.A @ self.P @ self.A.T + self.Q

        # 2. correct: weigh the innovation by how much the measurement
        #    is worth against what we already believed
        innovation_cov = self.C @ covariance @ self.C.T + self.R
        gain = covariance @ self.C.T @ np.linalg.inv(innovation_cov)

        # the engine DISCARDS what update() returns, so the estimate has
        # to be assigned on self
        self.xd = predicted + gain @ (measurement - self.C @ predicted)
        self.P = (np.eye(self.n_states) - gain @ self.C) @ covariance

    def output(self, t):
        return np.copy(self.xd)
