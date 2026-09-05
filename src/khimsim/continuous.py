import numpy as np

# scipy is imported inside the constructors that use it: importing it
# here would make every khimsim script that touches this module pay
# ~0.9 s for scipy.signal, which only the tf/zpk conversions need.
from .core import Block

__all__ = [
    "Derivative",
    "Integrator",
    "IntegratorLimited",
    "PIDController",
    "SecondOrderIntegrator",
    "SecondOrderIntegratorLimited",
    "StateSpace",
    "TransferFunction",
    "TransportDelay",
    "ZeroPole",
]


class Derivative(Block):
    """
    Approximates the derivative of the input signal using a first-order filter.
    G(s) = s / (tau * s + 1)
    """

    def __init__(self, tau=0.01, initial_value=0.0, name=None):
        self.tau = tau
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            num_states=1,
            name=name,
            inputs=[("u", None)],
            outputs=[("y", None)],
            states=[("x_filt", None)],
        )
        # x(0) = -tau^2 * y(0) + tau * u(0). Assuming u(0) = 0.0:
        self.x0 = np.array([-tau * tau * initial_value], dtype=float)

    def derivative(self, t, x, u):
        return -1.0 / self.tau * x + u[0]

    def output(self, t, x, u):
        return (u[0] - x[0] / self.tau) / self.tau


class Integrator(Block):
    """
    Integrator block.
    y = integral(u) dt
    """

    def __init__(self, initial_value=0.0, name=None):
        self.initial_value = np.atleast_1d(initial_value).astype(float)
        n = len(self.initial_value)
        super().__init__(
            num_inputs=n,
            num_outputs=n,
            num_states=n,
            name=name,
            inputs=[(f"u{i}", None) for i in range(n)],
            outputs=[(f"y{i}", None) for i in range(n)],
            states=[(f"x{i}", None) for i in range(n)],
        )
        self.x0 = np.copy(self.initial_value)

    def derivative(self, t, x, u):
        return u

    def output(self, t, x):
        return x

    # channel i integrates input i and nothing else -- without this the
    # sparsity pass would read `x` in the derivative signature and
    # couple every channel to every other
    def derivative_pattern(self):
        n = self.num_states
        return np.zeros((n, n), dtype=bool), np.eye(n, dtype=bool)

    def output_pattern(self):
        n = self.num_states
        return np.eye(n, dtype=bool), np.zeros((n, n), dtype=bool)


class IntegratorLimited(Block):
    """
    Integrator block with saturation limits on the state and output.
    Prevents windup by zeroing out the derivative when pushing against the limits.
    """

    def __init__(self, initial_value=0.0, limit_min=-1.0, limit_max=1.0, name=None):
        self.initial_value = np.atleast_1d(initial_value).astype(float)
        self.limit_min = np.atleast_1d(limit_min).astype(float)
        self.limit_max = np.atleast_1d(limit_max).astype(float)
        n = len(self.initial_value)

        if len(self.limit_min) == 1 and n > 1:
            self.limit_min = np.repeat(self.limit_min, n)
        if len(self.limit_max) == 1 and n > 1:
            self.limit_max = np.repeat(self.limit_max, n)

        super().__init__(
            num_inputs=n,
            num_outputs=n,
            num_states=n,
            name=name,
            inputs=[(f"u{i}", None) for i in range(n)],
            outputs=[(f"y{i}", None) for i in range(n)],
            states=[(f"x{i}", None) for i in range(n)],
        )
        self.x0 = np.clip(self.initial_value, self.limit_min, self.limit_max)

    def derivative(self, t, x, u):
        dx = np.copy(u)
        for i in range(len(x)):
            if x[i] <= self.limit_min[i] and u[i] < 0:
                dx[i] = 0.0
            elif x[i] >= self.limit_max[i] and u[i] > 0:
                dx[i] = 0.0
        return dx

    def output(self, t, x):
        return np.clip(x, self.limit_min, self.limit_max)


class PIDController(Block):
    """
    Continuous PID controller with a first-order filtered derivative term.
    G(s) = Kp + Ki/s + (Kd * s) / (tau * s + 1)
    """

    def __init__(
        self, Kp=1.0, Ki=0.0, Kd=0.0, tau=0.01, initial_value_int=0.0, name=None
    ):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.tau = tau
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            num_states=2,
            name=name,
            inputs=[("error", None)],
            outputs=[("control", None)],
            states=[("x_int", None), ("x_der", None)],
        )
        self.x0 = np.array([float(initial_value_int), 0.0])

    def derivative(self, t, x, u):
        dx = np.zeros(2)
        dx[0] = u[0]  # Integral of error
        dx[1] = -1.0 / self.tau * x[1] + u[0]  # Derivative filter state
        return dx

    def output(self, t, x, u):
        y_der = self.Kd * (u[0] - x[1] / self.tau) / self.tau
        return np.array([self.Kp * u[0] + self.Ki * x[0] + y_der], dtype=float)


class SecondOrderIntegrator(Block):
    """
    Second-order integrator: y = double_integral(u) dt^2
    Outputs both position and velocity.
    """

    def __init__(self, initial_position=0.0, initial_velocity=0.0, name=None):
        self.initial_position = float(initial_position)
        self.initial_velocity = float(initial_velocity)
        super().__init__(
            num_inputs=1,
            num_outputs=2,
            num_states=2,
            name=name,
            inputs=[("accel", None)],
            outputs=[("pos", None), ("vel", None)],
            states=[("pos", None), ("vel", None)],
        )
        self.x0 = np.array([self.initial_position, self.initial_velocity])

    def derivative(self, t, x, u):
        return np.array([x[1], u[0]])

    def output(self, t, x):
        return x


class SecondOrderIntegratorLimited(Block):
    """
    Second-order integrator with saturation limits on the position state.
    Clamps both position and velocity to zero when hitting a limit.
    """

    def __init__(
        self,
        initial_position=0.0,
        initial_velocity=0.0,
        limit_min=-1.0,
        limit_max=1.0,
        name=None,
    ):
        self.initial_position = float(initial_position)
        self.initial_velocity = float(initial_velocity)
        self.limit_min = float(limit_min)
        self.limit_max = float(limit_max)
        super().__init__(
            num_inputs=1,
            num_outputs=2,
            num_states=2,
            name=name,
            inputs=[("accel", None)],
            outputs=[("pos", None), ("vel", None)],
            states=[("pos", None), ("vel", None)],
        )
        self.x0 = np.array(
            [
                np.clip(self.initial_position, self.limit_min, self.limit_max),
                self.initial_velocity,
            ]
        )

    def derivative(self, t, x, u):
        dx = np.zeros(2)
        dx[0] = x[1]
        dx[1] = u[0]

        if x[0] >= self.limit_max:
            if x[1] > 0:
                dx[0] = 0.0
                dx[1] = min(0.0, u[0])
            elif x[1] == 0 and u[0] > 0:
                dx[1] = 0.0
        elif x[0] <= self.limit_min:
            if x[1] < 0:
                dx[0] = 0.0
                dx[1] = max(0.0, u[0])
            elif x[1] == 0 and u[0] < 0:
                dx[1] = 0.0
        return dx

    def output(self, t, x):
        pos = np.clip(x[0], self.limit_min, self.limit_max)
        vel = (
            0.0
            if (x[0] >= self.limit_max and x[1] > 0)
            or (x[0] <= self.limit_min and x[1] < 0)
            else x[1]
        )
        return np.array([pos, vel])


class StateSpace(Block):
    """
    Linear state-space system.
    dx/dt = A*x + B*u
    y     = C*x + D*u
    """

    def __init__(self, A, B, C, D=None, x0=None, name=None):
        self.A = np.atleast_2d(A).astype(float)
        self.B = np.atleast_2d(B).astype(float)
        self.C = np.atleast_2d(C).astype(float)

        n_states = self.A.shape[0]
        n_inputs = self.B.shape[1]
        n_outputs = self.C.shape[0]

        if D is None:
            self.D = np.zeros((n_outputs, n_inputs), dtype=float)
        else:
            self.D = np.atleast_2d(D).astype(float)

        super().__init__(
            num_inputs=n_inputs,
            num_outputs=n_outputs,
            num_states=n_states,
            name=name,
            inputs=[(f"u{i}", None) for i in range(n_inputs)],
            outputs=[(f"y{i}", None) for i in range(n_outputs)],
            states=[(f"x{i}", None) for i in range(n_states)],
        )
        self.x0 = np.zeros(n_states) if x0 is None else np.asarray(x0, dtype=float)

    def derivative(self, t, x, u):
        return self.A @ x + self.B @ u

    def output(self, t, x, u):
        return self.C @ x + self.D @ u

    # the four matrices are the structure -- a companion-form
    # TransferFunction, say, has a nearly empty A
    def derivative_pattern(self):
        return self.A != 0, self.B != 0

    def output_pattern(self):
        return self.C != 0, self.D != 0

    @property
    def has_direct_feedthrough(self) -> bool:
        return np.any(self.D != 0)


class TransferFunction(StateSpace):
    """
    Linear Transfer Function block.
    G(s) = num(s) / den(s)
    """

    def __init__(self, num, den, x0=None, name=None):
        from scipy.signal import tf2ss

        A, B, C, D = tf2ss(num, den)
        super().__init__(A, B, C, D, x0=x0, name=name)


class ZeroPole(StateSpace):
    """
    Linear Zero-Pole-Gain block.
    G(s) = K * prod(s - z) / prod(s - p)
    """

    def __init__(self, zeros, poles, gain, x0=None, name=None):
        from scipy.signal import zpk2ss

        A, B, C, D = zpk2ss(zeros, poles, gain)
        super().__init__(A, B, C, D, x0=x0, name=name)


class TransportDelay(Block):
    """
    Continuously delays the input signal by a specified time delay.
    y(t) = u(t - delay_time)
    Uses linear interpolation over history.
    """

    def __init__(self, delay_time=1.0, initial_value=0.0, name=None):
        self.delay_time = delay_time
        self.initial_value = np.atleast_1d(initial_value).astype(float)

        super().__init__(
            num_inputs=len(self.initial_value),
            num_outputs=len(self.initial_value),
            name=name,
            inputs=[(f"u{i}", None) for i in range(len(self.initial_value))],
            outputs=[(f"y{i}", None) for i in range(len(self.initial_value))],
        )
        self.history_t = []
        self.history_u = []

    def initialize(self):
        super().initialize()
        self.history_t = []
        self.history_u = []

    def output(self, t, u):
        # 1. Backtracking cleanup
        while self.history_t and self.history_t[-1] > t:
            self.history_t.pop()
            self.history_u.pop()

        # 2. Append current point
        self.history_t.append(t)
        self.history_u.append(np.copy(u))

        # 3. Find delayed value
        t_target = t - self.delay_time
        if t_target <= self.history_t[0]:
            return np.copy(self.initial_value)

        idx = np.searchsorted(self.history_t, t_target)
        t0 = self.history_t[idx - 1]
        t1 = self.history_t[idx]
        u0 = self.history_u[idx - 1]
        u1 = self.history_u[idx]

        fraction = (t_target - t0) / (t1 - t0) if t1 != t0 else 0.0
        y = u0 + fraction * (u1 - u0)

        # 4. Prune old history
        while len(self.history_t) > 2 and self.history_t[1] < t_target:
            self.history_t.pop(0)
            self.history_u.pop(0)

        return y

    @property
    def has_direct_feedthrough(self) -> bool:
        return self.delay_time <= 0
