import numpy as np

# scipy is imported inside the constructors that use it: importing it
# here would make every khimsim script that touches this module pay
# ~0.9 s for scipy.signal, which only the tf/zpk conversions need.
from .core import Block, PeriodicClock

__all__ = [
    "Delay",
    "Difference",
    "DiscreteDerivative",
    "DiscreteFIRFilter",
    "DiscreteFilter",
    "DiscretePIDController",
    "DiscreteSpaceState",
    "DiscreteTimeIntegrator",
    "DiscreteTransferFunction",
    "DiscreteZeroPole",
    "TappedDelay",
    "UnitDelay",
    "VariableIntegerDelay",
    "ZeroOrderHolder",
]


class DiscreteSpaceState(Block):
    """
    Discrete-time state-space block.
    xd(k+1) = Ad * xd(k) + Bd * u(k)
    y(k)    = Cd * xd(k) + Dd * u(k)
    """

    def __init__(self, Ad, Bd, Cd, Dd, period=0.1, clock=None, xd0=None, name=None):
        self.Ad = np.atleast_2d(Ad).astype(float)
        self.Bd = np.atleast_2d(Bd).astype(float)
        self.Cd = np.atleast_2d(Cd).astype(float)
        self.Dd = np.atleast_2d(Dd).astype(float)
        self.period = period

        num_discrete = self.Ad.shape[0]
        num_in = self.Bd.shape[1]
        num_out = self.Cd.shape[0]

        super().__init__(
            num_inputs=num_in,
            num_outputs=num_out,
            num_discrete=num_discrete,
            clock=clock,
            name=name,
            inputs=[(f"u{i}", None) for i in range(num_in)],
            outputs=[(f"y{i}", None) for i in range(num_out)],
            discrete=[(f"xd{i}", None) for i in range(num_discrete)],
        )

        if self.clock is None:
            self.clock = PeriodicClock(
                period=self.period, start=0.0, name=f"{self.name}_clock"
            )
        self.clock.bind(self)

        self.xd0 = (
            np.zeros(num_discrete) if xd0 is None else np.asarray(xd0, dtype=float)
        )
        self.xd = np.copy(self.xd0)
        self.y_hold = self.Cd @ self.xd

    def initialize(self):
        super().initialize()
        self.xd = np.copy(self.xd0)
        self.y_hold = self.Cd @ self.xd

    def output(self, t):
        return self.y_hold

    def update(self, t, u):
        self.y_hold = self.Cd @ self.xd + self.Dd @ u
        self.xd = self.Ad @ self.xd + self.Bd @ u


class DiscreteTransferFunction(DiscreteSpaceState):
    """
    Discrete-time transfer function block.
    H(z) = num(z) / den(z)
    """

    def __init__(self, num, den, period=0.1, clock=None, xd0=None, name=None):
        from scipy.signal import tf2ss

        Ad, Bd, Cd, Dd = tf2ss(num, den)
        super().__init__(Ad, Bd, Cd, Dd, period=period, clock=clock, xd0=xd0, name=name)


class DiscreteFilter(DiscreteTransferFunction):
    """
    Discrete filter block (alias/subclass of DiscreteTransferFunction).
    """

    pass


class DiscreteZeroPole(DiscreteSpaceState):
    """
    Discrete Zero-Pole-Gain block.
    H(z) = K * prod(z - z_i) / prod(z - p_i)
    """

    def __init__(self, zeros, poles, gain, period=0.1, clock=None, xd0=None, name=None):
        from scipy.signal import zpk2ss

        Ad, Bd, Cd, Dd = zpk2ss(zeros, poles, gain)
        super().__init__(Ad, Bd, Cd, Dd, period=period, clock=clock, xd0=xd0, name=name)


class Delay(Block):
    """
    Delays the input by N sample periods.
    y(k) = u(k - N)
    """

    def __init__(self, n_delay=1, period=0.1, clock=None, initial_value=0.0, name=None):
        self.n_delay = n_delay
        self.period = period
        self.initial_value = np.atleast_1d(initial_value).astype(float)
        n = len(self.initial_value)

        super().__init__(
            num_inputs=n,
            num_outputs=n,
            num_discrete=n_delay * n,
            clock=clock,
            name=name,
            inputs=[(f"u{i}", None) for i in range(n)],
            outputs=[(f"y{i}", None) for i in range(n)],
        )

        if self.clock is None:
            self.clock = PeriodicClock(
                period=self.period, start=0.0, name=f"{self.name}_clock"
            )
        self.clock.bind(self)

        self.buffer = [np.copy(self.initial_value) for _ in range(self.n_delay)]
        self.y_hold = np.copy(self.initial_value)

    def initialize(self):
        super().initialize()
        self.buffer = [np.copy(self.initial_value) for _ in range(self.n_delay)]
        self.y_hold = np.copy(self.initial_value)

    def output(self, t):
        return self.y_hold

    def update(self, t, u):
        self.y_hold = np.copy(self.buffer[0])
        self.buffer = self.buffer[1:] + [np.copy(u)]


class UnitDelay(Delay):
    """
    Special case of Delay where the delay is 1 sample period.
    y(k) = u(k - 1)
    """

    def __init__(self, period=0.1, clock=None, initial_value=0.0, name=None):
        super().__init__(
            n_delay=1,
            period=period,
            clock=clock,
            initial_value=initial_value,
            name=name,
        )


class Difference(Block):
    """
    Outputs the difference between the current input and the previous input.
    y(k) = u(k) - u(k-1)
    """

    def __init__(self, period=0.1, clock=None, initial_value=0.0, name=None):
        self.period = period
        self.initial_value = np.atleast_1d(initial_value).astype(float)
        n = len(self.initial_value)

        super().__init__(
            num_inputs=n,
            num_outputs=n,
            num_discrete=n,
            clock=clock,
            name=name,
            inputs=[(f"u{i}", None) for i in range(n)],
            outputs=[(f"y{i}", None) for i in range(n)],
        )

        if self.clock is None:
            self.clock = PeriodicClock(
                period=self.period, start=0.0, name=f"{self.name}_clock"
            )
        self.clock.bind(self)

        self.u_prev = np.copy(self.initial_value)
        self.y_hold = np.zeros_like(self.initial_value)

    def initialize(self):
        super().initialize()
        self.u_prev = np.copy(self.initial_value)
        self.y_hold = np.zeros_like(self.initial_value)

    def output(self, t):
        return self.y_hold

    def update(self, t, u):
        self.y_hold = u - self.u_prev
        self.u_prev = np.copy(u)


class DiscreteDerivative(Block):
    """
    Approximates derivative of the input in discrete time.
    y(k) = (u(k) - u(k-1)) / Ts
    """

    def __init__(self, period=0.1, clock=None, initial_value=0.0, name=None):
        self.period = period
        self.initial_value = np.atleast_1d(initial_value).astype(float)
        n = len(self.initial_value)

        super().__init__(
            num_inputs=n,
            num_outputs=n,
            num_discrete=n,
            clock=clock,
            name=name,
            inputs=[(f"u{i}", None) for i in range(n)],
            outputs=[(f"y{i}", None) for i in range(n)],
        )

        if self.clock is None:
            self.clock = PeriodicClock(
                period=self.period, start=0.0, name=f"{self.name}_clock"
            )
        self.clock.bind(self)

        self.u_prev = np.copy(self.initial_value)
        self.y_hold = np.zeros_like(self.initial_value)

    def initialize(self):
        super().initialize()
        self.u_prev = np.copy(self.initial_value)
        self.y_hold = np.zeros_like(self.initial_value)

    def output(self, t):
        return self.y_hold

    def update(self, t, u):
        self.y_hold = (u - self.u_prev) / self.period
        self.u_prev = np.copy(u)


class DiscreteFIRFilter(Block):
    """
    Discrete FIR Filter block.
    y(k) = b[0]*u(k) + b[1]*u(k-1) + ... + b[m]*u(k-m)
    """

    def __init__(self, b, period=0.1, clock=None, initial_value=0.0, name=None):
        self.b = np.atleast_1d(b).astype(float)
        self.period = period
        self.initial_value = np.atleast_1d(initial_value).astype(float)
        n = len(self.initial_value)

        super().__init__(
            num_inputs=n,
            num_outputs=n,
            num_discrete=len(self.b) * n,
            clock=clock,
            name=name,
            inputs=[(f"u{i}", None) for i in range(n)],
            outputs=[(f"y{i}", None) for i in range(n)],
        )

        if self.clock is None:
            self.clock = PeriodicClock(
                period=self.period, start=0.0, name=f"{self.name}_clock"
            )
        self.clock.bind(self)

        self.buffer = [np.copy(self.initial_value) for _ in range(len(self.b))]
        self.y_hold = np.zeros_like(self.initial_value)

    def initialize(self):
        super().initialize()
        self.buffer = [np.copy(self.initial_value) for _ in range(len(self.b))]
        self.y_hold = np.zeros_like(self.initial_value)

    def output(self, t):
        return self.y_hold

    def update(self, t, u):
        self.buffer = [np.copy(u)] + self.buffer[:-1]
        val = np.zeros_like(self.initial_value)
        for i, coeff in enumerate(self.b):
            val += coeff * self.buffer[i]
        self.y_hold = val


class DiscretePIDController(Block):
    """
    Discrete-time PID controller.
    Uses trapezoidal integration for the integral term and backward Euler for the filtered derivative.
    """

    def __init__(
        self,
        Kp=1.0,
        Ki=0.0,
        Kd=0.0,
        tau=0.01,
        period=0.1,
        clock=None,
        initial_value_int=0.0,
        name=None,
    ):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.tau = tau
        self.period = period
        self.initial_value_int = float(initial_value_int)

        super().__init__(
            num_inputs=1,
            num_outputs=1,
            num_discrete=3,
            clock=clock,
            name=name,
            inputs=[("error", None)],
            outputs=[("control", None)],
        )

        if self.clock is None:
            self.clock = PeriodicClock(
                period=self.period, start=0.0, name=f"{self.name}_clock"
            )
        self.clock.bind(self)

        self.i_state = self.initial_value_int
        self.d_state = 0.0
        self.e_prev = 0.0
        self.y_hold = np.zeros(1)

    def initialize(self):
        super().initialize()
        self.i_state = self.initial_value_int
        self.d_state = 0.0
        self.e_prev = 0.0
        self.y_hold = np.zeros(1)

    def output(self, t):
        return self.y_hold

    def update(self, t, u):
        e = u[0]
        self.i_state += self.Ki * self.period * 0.5 * (e + self.e_prev)

        denom = self.tau + self.period
        if denom > 0:
            self.d_state = (
                self.tau * self.d_state + self.Kd * (e - self.e_prev)
            ) / denom
        else:
            self.d_state = 0.0

        self.y_hold = np.array([self.Kp * e + self.i_state + self.d_state])
        self.e_prev = e


class DiscreteTimeIntegrator(Block):
    """
    Discrete-time integrator supporting Forward Euler, Backward Euler, and Trapezoidal integration.
    """

    def __init__(
        self,
        method="ForwardEuler",
        period=0.1,
        clock=None,
        initial_value=0.0,
        name=None,
    ):
        self.method = method
        self.period = period
        self.initial_value = np.atleast_1d(initial_value).astype(float)
        n = len(self.initial_value)

        super().__init__(
            num_inputs=n,
            num_outputs=n,
            num_discrete=n,
            clock=clock,
            name=name,
            inputs=[(f"u{i}", None) for i in range(n)],
            outputs=[(f"y{i}", None) for i in range(n)],
        )

        if self.clock is None:
            self.clock = PeriodicClock(
                period=self.period, start=0.0, name=f"{self.name}_clock"
            )
        self.clock.bind(self)

        self.x_state = np.copy(self.initial_value)
        self.u_prev = np.zeros_like(self.initial_value)
        self.y_hold = np.copy(self.initial_value)

    def initialize(self):
        super().initialize()
        self.x_state = np.copy(self.initial_value)
        self.u_prev = np.zeros_like(self.initial_value)
        self.y_hold = np.copy(self.initial_value)

    def output(self, t):
        return self.y_hold

    def update(self, t, u):
        if self.method == "ForwardEuler":
            self.y_hold = np.copy(self.x_state)
            self.x_state += self.period * u
        elif self.method == "BackwardEuler":
            self.x_state += self.period * u
            self.y_hold = np.copy(self.x_state)
        elif self.method == "Trapezoidal":
            self.x_state += 0.5 * self.period * (u + self.u_prev)
            self.y_hold = np.copy(self.x_state)
            self.u_prev = np.copy(u)
        else:
            raise ValueError(f"Unknown integration method: {self.method}")


class TappedDelay(Block):
    """
    Outputs a vector of the current and past N-1 inputs.
    include_current: if True, output is [u(k), u(k-1), ..., u(k-N+1)]
                     if False, output is [u(k-1), u(k-2), ..., u(k-N)]
    """

    def __init__(
        self,
        n_delay=1,
        include_current=True,
        period=0.1,
        clock=None,
        initial_value=0.0,
        name=None,
    ):
        self.n_delay = n_delay
        self.include_current = include_current
        self.initial_value = float(initial_value)

        super().__init__(
            num_inputs=1,
            num_outputs=n_delay,
            num_discrete=n_delay,
            clock=clock,
            name=name,
            inputs=[("u", None)],
            outputs=[(f"y{i}", None) for i in range(n_delay)],
        )

        if self.clock is None:
            self.clock = PeriodicClock(
                period=period, start=0.0, name=f"{self.name}_clock"
            )
        self.clock.bind(self)

        self.buffer = [self.initial_value] * n_delay
        self.y_hold = np.array(self.buffer, dtype=float)

    def initialize(self):
        super().initialize()
        self.buffer = [self.initial_value] * self.n_delay
        self.y_hold = np.array(self.buffer, dtype=float)

    def output(self, t):
        return self.y_hold

    def update(self, t, u):
        val = u[0]
        self.buffer = [val] + self.buffer[:-1]
        if self.include_current:
            self.y_hold = np.array(self.buffer, dtype=float)
        else:
            # We output the old buffer (which holds [u(k-1), ..., u(k-N)])
            # then we've already pushed val into self.buffer so we copy the old state
            pass

    # Overriding evaluate_update is needed for include_current=False timing:
    # We must compute output y(k) using the old buffer BEFORE we update the buffer with u(k)
    def evaluate_update(self, t, x, xd, u):
        if not self.include_current:
            self.y_hold = np.array(self.buffer, dtype=float)
            self.buffer = [u[0]] + self.buffer[:-1]
        else:
            super().evaluate_update(t, x, xd, u)


class VariableIntegerDelay(Block):
    """
    Delays input signal u[0] by a variable integer number of clock periods u[1] (clamped to max_delay).
    """

    def __init__(
        self, max_delay=10, period=0.1, clock=None, initial_value=0.0, name=None
    ):
        self.max_delay = max_delay
        self.period = period
        self.initial_value = float(initial_value)

        super().__init__(
            num_inputs=2,
            num_outputs=1,
            num_discrete=max_delay + 1,
            clock=clock,
            name=name,
            inputs=[("u_sig", None), ("u_delay", None)],
            outputs=[("y", None)],
        )

        if self.clock is None:
            self.clock = PeriodicClock(
                period=self.period, start=0.0, name=f"{self.name}_clock"
            )
        self.clock.bind(self)

        self.buffer = [self.initial_value] * (self.max_delay + 1)
        self.y_hold = np.array([self.initial_value], dtype=float)

    def initialize(self):
        super().initialize()
        self.buffer = [self.initial_value] * (self.max_delay + 1)
        self.y_hold = np.array([self.initial_value], dtype=float)

    def output(self, t):
        return self.y_hold

    def update(self, t, u):
        val = u[0]
        delay_val = int(np.clip(round(u[1]), 0, self.max_delay))
        self.buffer = [val] + self.buffer[:-1]
        self.y_hold = np.array([self.buffer[delay_val]], dtype=float)


class ZeroOrderHolder(Block):
    """
    Zero-Order Holder. Samples the input at clock ticks and holds it.
    """

    def __init__(self, period=0.1, clock=None, initial_value=0.0, name=None):
        self.period = period
        self.initial_value = np.atleast_1d(initial_value).astype(float)
        n = len(self.initial_value)

        super().__init__(
            num_inputs=n,
            num_outputs=n,
            num_discrete=n,
            clock=clock,
            name=name,
            inputs=[(f"u{i}", None) for i in range(n)],
            outputs=[(f"y{i}", None) for i in range(n)],
        )

        if self.clock is None:
            self.clock = PeriodicClock(
                period=self.period, start=0.0, name=f"{self.name}_clock"
            )
        self.clock.bind(self)

        self.y_hold = np.copy(self.initial_value)

    def initialize(self):
        super().initialize()
        self.y_hold = np.copy(self.initial_value)

    def output(self, t):
        return self.y_hold

    def update(self, t, u):
        self.y_hold = np.copy(u)
