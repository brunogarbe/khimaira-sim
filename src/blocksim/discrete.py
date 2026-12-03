"""
Sampled-data blocks: what a digital controller actually does.

Every block here wakes on a clock tick, reads its inputs once, updates
its state, and holds its output constant until the next tick. That is
what a controller running on a processor does, and modelling it any other
way -- as a continuous approximation of itself -- hides exactly the
effects that make digital control different: the half-sample delay, the
aliasing, the fact that a gain which is stable at 100 Hz is not at 10.

How the engine runs them
------------------------
The `Scheduler` cuts the timeline at every tick and integrates the
continuous part between the cuts. Inside a region the sampled block's
output is a constant, so `solve_ivp` integrates a genuinely constant
input rather than chasing a staircase it cannot see. **The zero-order
hold is exact here, not approximated**, and that is worth knowing when
comparing against a tool that simply evaluates a discrete controller at
whatever times its integrator happened to choose.

Two consequences of the design, both easy to trip over:

* **The block owns its state.** The engine calls `update()` at a tick and
  discards the return value; it does not thread a discrete state through
  the system vector. So these blocks keep theirs on `self` -- see
  `DiscreteSpaceState`, which assigns `self.xd` in `update()`, reads it
  in `output()`, and resets it in `initialize()`. Anything you write
  should do the same. `Block`'s own docstring says this too, because it
  is the thing people get wrong first.

* **Declaring a clock is not enough; it must be bound.** Every
  constructor here ends with `self.clock.bind(self)`. Without it the tick
  never reaches the block, `update()` is never called, and the output
  holds its initial value for the whole run -- which looks like a
  plausible flat trajectory rather than an error.

Feedthrough, and why sampled blocks break loops
-----------------------------------------------
`output(self, t)` takes no `u`. The held value was computed at the last
tick, so it cannot depend on the input in the present instant, and the
compiler knows it: a sampled block in a feedback path breaks the
algebraic loop the same way an integrator does. That is not a trick, it
is what sampling means.

Where the discretization comes from
-----------------------------------
It does not come from here. `DiscreteSpaceState` takes `Ad, Bd, Cd, Dd`
that are ALREADY discrete, and `DiscreteTransferFunction` takes
coefficients in `z`, not in `s`. There is no `c2d` in this module -- use
`scipy.signal.cont2discrete` and choose the method deliberately, because
zero-order hold, Tustin and matched-pole all give different answers and
the difference matters near the Nyquist frequency.

Sharing a clock
---------------
Passing `period=` gives a block its own `PeriodicClock`. Passing
`clock=` a shared one makes several blocks sample together, on the same
cut of the timeline. Prefer the shared clock whenever the blocks are
meant to be one controller: separate clocks at the same nominal period
are still separate clocks, and they multiply the number of regions the
scheduler has to integrate.
"""

import numpy as np

# scipy is imported inside the constructors that use it: importing it
# here would make every blocksim script that touches this module pay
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
    """A discrete linear system as its four matrices.

        xd(k+1) = Ad xd(k) + Bd u(k)
        y(k)    = Cd xd(k) + Dd u(k)

    **The matrices must already be discrete.** This block does not
    discretize anything: `Ad` is not `A`. Convert with
    `scipy.signal.cont2discrete`, choosing the method on purpose -- zero
    order hold for something driven by a real ZOH, Tustin when the
    frequency response matters more than the step response.

    The `Dd` term is honoured, but at sample instants only: the output
    computed at tick `k` uses `u(k)`, and is then held. So a non-zero
    `Dd` does not give this block direct feedthrough in the continuous
    sense, and it still breaks algebraic loops.

    Stability is `|eigenvalue(Ad)| < 1`, not a left half-plane -- the
    discrete condition, which is worth restating because a matrix
    discretized with too large a `Ts` will fail it while the continuous
    system it came from was perfectly stable.

    Inputs  : u0..un     Outputs : y0..ym     Discrete : xd0..xdk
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
    """`H(z) = num(z) / den(z)`, realized as a discrete state space.

    Coefficients are in DESCENDING powers of **z**, not of `s`. That is
    the whole warning: passing a continuous transfer function's
    coefficients here produces a block that runs, is stable, and models
    nothing. Discretize first with `scipy.signal.cont2discrete` or
    `bilinear`.

    The realization is `scipy.signal.tf2ss`'s companion form, so the
    discrete states are an artefact of that choice rather than anything
    physical, and `xd0` should normally be left at zero.

    Everything else -- ports, holding, stability condition -- is
    `DiscreteSpaceState`.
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
    """`H(z) = K prod(z - z_i) / prod(z - p_i)`, as a discrete state space.

    Zeros and poles are in the **z** plane, not the `s` plane. The
    stability condition is `|p_i| < 1` -- inside the unit circle, not in
    a left half-plane -- and a continuous design's poles pasted here
    unconverted will describe something else entirely. Map them first,
    with `z = exp(s Ts)` or through `scipy.signal.cont2discrete`.

    Complex zeros and poles must come in conjugate pairs for the
    realization to be real. The states belong to
    `scipy.signal.zpk2ss`'s companion form rather than to anything
    physical.

    Everything else is `DiscreteSpaceState`.
    """

    def __init__(self, zeros, poles, gain, period=0.1, clock=None, xd0=None, name=None):
        from scipy.signal import zpk2ss

        Ad, Bd, Cd, Dd = zpk2ss(zeros, poles, gain)
        super().__init__(Ad, Bd, Cd, Dd, period=period, clock=clock, xd0=xd0, name=name)


class Delay(Block):
    """`y(k) = u(k - N)`: N whole sample periods of delay.

    A transport lag measured in samples rather than seconds -- a
    communication latency, a pipeline stage, a sensor that reports late.
    For a lag in seconds that is not a whole number of samples, use
    `continuous.TransportDelay`, which interpolates.

    The delay is fixed at construction. `VariableIntegerDelay` takes it
    as an input instead.

    Inputs  : u        Outputs : y = u delayed by N ticks
    Discrete: the N held samples

    No direct feedthrough.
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
    """`y(k) = u(k - 1)`: one sample of delay, the `z^-1` of a block
    diagram.

    The elementary memory of any discrete system, and the thing that
    makes a difference equation causal -- a controller cannot use an
    output it has not computed yet, and a loop of discrete blocks needs
    at least one of these in it to be solvable at all.

    A special case of `Delay` with `n_delay = 1`.

    Inputs  : u        Outputs : y = previous sample
    Discrete: the one held sample

    No direct feedthrough.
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
    """`y(k) = (u(k) - u(k-1)) / Ts`: the backward difference.

    The simplest discrete derivative, and the one to be careful with.
    Its gain at the Nyquist frequency is `2/Ts`, so with `Ts = 0.01`
    a one-bit wobble on the input comes out two hundred times larger.
    Sampling faster makes it worse, not better -- which is the opposite
    of most numerical intuition and the reason a raw difference is
    almost never what a controller should use.

    For a real signal with real noise, filter it: `DiscreteFilter` in
    front of this, or `DiscretePIDController`, whose derivative term is
    filtered for exactly this reason.

    Inputs  : u        Outputs : the difference, held
    Discrete: the previous sample

    No direct feedthrough.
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
    """A PID as it is actually implemented on a processor.

    The integral term uses the trapezoidal rule on the error, and the
    derivative is a filtered backward difference,

        i(k) = i(k-1) + Ki Ts (e(k) + e(k-1)) / 2
        d(k) = (tau d(k-1) + Kd (e(k) - e(k-1))) / (tau + Ts)
        y(k) = Kp e(k) + i(k) + d(k)

    which is the discrete counterpart of
    `continuous.PIDController`'s `Kd s / (tau s + 1)`. The filter is not
    optional in practice: an unfiltered difference multiplies noise by
    `2/Ts`, so `tau` is chosen from the measurement noise, not the
    desired bandwidth.

    **No anti-windup and no output limit**, exactly as in the continuous
    version and for the same reason -- the block cannot see the
    actuator's limits. Against a saturating actuator the integral term
    keeps accumulating and the loop overshoots on the way back. Clamp
    `i_state` yourself, or feed the saturation error back.

    Choosing `Ts` is a design decision this block does not make for you.
    A rule of thumb is twenty to forty samples per closed-loop rise
    time; slower than that and the half-sample hold delay eats the phase
    margin the continuous design assumed.

    Inputs  : error       Outputs : control, held
    Discrete: integral accumulator, derivative filter, previous error

    No direct feedthrough: the output is the value from the last tick.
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
    """A discrete integrator, in whichever of the three standard forms.

    =================  =========================================
    `method=`          update
    =================  =========================================
    "ForwardEuler"     `x(k+1) = x(k) + Ts u(k)`     (the default)
    "BackwardEuler"    `x(k+1) = x(k) + Ts u(k+1)`
    "Trapezoidal"      `x(k+1) = x(k) + Ts (u(k) + u(k-1)) / 2`
    =================  =========================================

    The strings are matched exactly and anything else raises.

    The choice is not cosmetic. Forward Euler maps the stable half-plane
    onto a disc of radius 1 centred at `1 - ...`, so a continuous system
    that is comfortably stable can be discretized into an unstable one if
    `Ts` is too large; backward Euler is unconditionally stable but adds
    damping that is not in the plant; trapezoidal (Tustin) preserves the
    stability boundary exactly and is the usual default, at the cost of
    warping frequencies near Nyquist.

    Inputs  : u        Outputs : the integral, held
    Discrete: the accumulator

    No direct feedthrough. Nothing here limits the state -- for an
    integrator that stops at a bound, clamp it yourself or use
    `continuous.IntegratorLimited` in the continuous part of the loop.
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
    """The last N samples as a vector, for building filters by hand.

    Output is `[u(k), u(k-1), ..., u(k-N+1)]` with `include_current=True`,
    or `[u(k-1), ..., u(k-N)]` with it False. That flag changes the
    timing by one whole sample, which is the difference between an FIR
    filter that is causal and one that is not, so it is worth being
    deliberate about: `DiscreteFIRFilter` includes the current sample
    because `b[0] u(k)` is a real term.

    Getting the `include_current=False` case right needs the output to be
    computed from the OLD buffer before the new sample is pushed in,
    which is why this block overrides `evaluate_update` rather than doing
    the work in `update`.

    Inputs  : u        Outputs : N taps, most recent first
    Discrete: the tap buffer

    No direct feedthrough in either mode.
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
    """A delay whose length is itself an input.

    Port 0 is the signal; port 1 is the delay, in whole clock periods,
    rounded and clamped to `[0, max_delay]`. A queue of `max_delay + 1`
    samples is always kept, and the requested one is read out -- so the
    cost does not depend on the delay commanded, only on the maximum
    allowed.

    Useful where the lag is part of the model rather than a constant: a
    conveyor whose speed varies, a network path that congests, a
    transport delay through a pipe whose flow rate is a state.

    **The delay changes in whole samples, so it steps.** Commanding a
    smoothly varying delay produces an output that jumps as the index
    changes, and a signal that has been delayed by a shrinking amount can
    repeat a sample or skip one. That is a real property of any integer
    delay line and not an artefact here; if the lag must vary smoothly,
    interpolate between two taps or use `continuous.TransportDelay`,
    which works in seconds and interpolates.

    Inputs  : u, delay (in periods)
    Outputs : the delayed signal, held
    Discrete: the sample queue

    No direct feedthrough, even at a commanded delay of zero: the output
    is still the value assembled at the last tick.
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
    """Samples the input at each tick and holds it until the next.

    The bare sampler: an analogue signal in, a staircase out. On its own
    it is how a measurement enters a digital loop, and it is the block to
    reach for when the question is "what does sampling this cost me".

    A zero-order hold delays a signal by half a sample period on average,
    which is a phase lag of `omega Ts / 2` and the reason a loop that was
    comfortable in continuous time can be marginal once sampled. That lag
    is not modelled or approximated here -- it emerges, because the
    engine really does hold the value across the region.

    Inputs  : one per channel of `initial_value`
    Outputs : the held samples, same width
    Discrete: the held value

    No direct feedthrough: the output is the value from the last tick, so
    this block breaks algebraic loops.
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
