"""
Continuous-time blocks: the linear core of a signal-flow diagram.

Everything here has a continuous state vector that `solve_ivp` advances,
and between them they cover the shapes most diagrams are built from --
integration, differentiation, a PID, and a linear system written as
matrices, a transfer function or a zero-pole-gain.

Three things are worth knowing before reaching for one.

**Direct feedthrough decides the evaluation order.** A block whose output
reads its input in the same instant can close an algebraic loop; one
whose output is a pure function of its state cannot. `Integrator` and
`StateSpace` with `D = 0` break loops; `Derivative`, `PIDController` and
`StateSpace` with a `D` term do not. `StateSpace` reports this from `D`
itself rather than assuming the worst, which is why a strictly proper
plant in a feedback loop needs no algebraic solve.

**Structure hooks feed the sparsity pass.** `Integrator` and `StateSpace`
implement `derivative_pattern()` and `output_pattern()`, so
`System.jacobian_sparsity()` knows that channel `i` of a vector
integrator has nothing to do with channel `j`, and that a companion-form
transfer function has an almost empty `A`. Without them the compiler has
to assume every state couples to every other, and a stiff solve pays for
it.

**Limiting is not free.** `IntegratorLimited` and
`SecondOrderIntegratorLimited` stop by switching their derivative to
zero at the bound. That is the correct anti-windup behaviour and it is
also a discontinuity in the right-hand side, which an adaptive solver
will step over and then reject. Neither block declares an event, so the
limit is enforced but not located exactly; for a hard mechanical stop
where the instant matters, `blocksim.discontinuities` and an event are the
better tool.

SI is assumed nowhere here: these blocks carry whatever units are wired
into them, and their ports are declared without units for that reason.
"""

import numpy as np

# scipy is imported inside the constructors that use it: importing it
# here would make every blocksim script that touches this module pay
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
    """A filtered derivative: `G(s) = s / (tau s + 1)`.

    A true differentiator is not realizable and would be a poor idea if
    it were, because its gain grows without bound with frequency. This is
    the usual compromise -- exact at low frequency, rolling off to a
    gain of `1/tau` above `1/tau` rad/s.

    That ceiling is the number to design with. `tau = 0.01` means
    broadband noise on the input comes out multiplied by 100, so `tau` is
    chosen from the noise you have, not from the bandwidth you want.

    The single state is the filter, not the derivative: with
    `dx/dt = -x/tau + u`, the output `(u - x/tau)/tau` reduces to
    `u s /(tau s + 1)`. `initial_value` is the output wanted at `t = 0`,
    and the state is set to `-tau^2 y0` to produce it, which assumes the
    input starts at zero.

    Inputs  : u
    Outputs : y, the filtered derivative of u
    States  : the filter state (NOT the derivative)

    Has direct feedthrough: the output reads `u` at the current instant.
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
    """`y = integral(u) dt`, one channel per element of `initial_value`.

    The block every diagram has. Passing a vector `initial_value` makes
    it a bank of independent integrators, which is how a state vector is
    carried without wiring `n` separate blocks.

    Independent is meant literally, and the block says so: channel `i`
    integrates input `i` and nothing else, declared through
    `derivative_pattern()` and `output_pattern()`. Without those the
    sparsity pass would see `x` in the signature and assume every channel
    couples to every other, which turns a diagonal Jacobian into a dense
    one and costs an implicit solver real time on a large model.

    No direct feedthrough -- the output is the state -- so an integrator
    is what breaks an algebraic loop in a feedback path.

    Inputs  : u0..un
    Outputs : y0..yn
    States  : x0..xn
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
    """An integrator that stops at a bound instead of winding past it.

    `y = clip(integral(u) dt, limit_min, limit_max)`, with the derivative
    forced to zero when the state is at a limit and the input would push
    it further out. That is the difference between clamping the output
    and clamping the state: a plain `Saturation` on an integrator's
    output leaves the state free to run away, so when the input reverses,
    nothing happens for as long as it takes to unwind. This block comes
    off the limit on the first sample of the opposite sign.

    Limits may be scalars or per channel; a scalar is broadcast.

    **The derivative is discontinuous at the bound.** An adaptive solver
    will step across it, notice the error, and reject the step -- correct
    but not free, and the crossing instant is only located to the
    solver's tolerance. Nothing here declares an event. If the moment of
    contact matters (a mechanical stop, a valve seating), put an event on
    it or use `blocksim.discontinuities`.

    Inputs  : u0..un
    Outputs : y0..yn, clipped
    States  : x0..xn, held inside the limits by the derivative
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
    """`G(s) = Kp + Ki/s + Kd s / (tau s + 1)`.

    Textbook parallel form, with the derivative term filtered by the same
    first-order roll-off `Derivative` uses -- see there for how to pick
    `tau`, which is set by measurement noise rather than by taste.

    Two states: the integral of the error, and the derivative filter.

    **There is no anti-windup and no output limit here.** If the plant
    saturates, this block's integrator keeps integrating and the loop
    will overshoot on the way back. That is deliberate -- clamping needs
    to know the actuator's limits, which this block cannot see -- but it
    means a PID in front of a real actuator wants either
    `IntegratorLimited` wired by hand or a saturation model in the loop.
    `examples/control` shows both.

    Inputs  : error
    Outputs : control
    States  : x_int (integral of the error), x_der (derivative filter)

    Has direct feedthrough through the proportional and derivative paths.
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
    """Acceleration in, position and velocity out.

    `d(pos)/dt = vel`, `d(vel)/dt = u` -- a double integrator, which is
    Newton's second law once the mass has been divided out, and the
    reason it turns up in nearly every mechanical model.

    Inputs  : accel
    Outputs : pos, vel
    States  : pos, vel

    No direct feedthrough.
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
    """A double integrator against a hard stop.

    Position is clamped to `[limit_min, limit_max]`, and on contact the
    velocity is taken to zero rather than reversed: this is a stop that
    absorbs, not one that bounces. Acceleration that would push further
    into the stop is dropped; acceleration that pulls away is passed
    through immediately, so the mass leaves the stop on the first sample
    of the opposite sign.

    **This is an inelastic stop with no restitution and no contact
    force.** For an impact that rebounds, or where the contact force
    matters, model the stop as a stiff spring and damper, or use an event
    -- `examples/discontinuous/ex01_bouncing_ball.py` does the latter.

    As with `IntegratorLimited`, the switching is a discontinuity in the
    derivative that no event locates, so the instant of contact is only
    as accurate as the solver's step.

    Inputs  : accel
    Outputs : pos (clipped), vel (zeroed while pressed into a stop)
    States  : pos, vel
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
    """A linear system as its four matrices.

        dx/dt = A x + B u
        y     = C x + D u

    Sizes come from the matrices: `A` fixes the state count, `B` the
    inputs, `C` the outputs. `D` defaults to zero, which makes the system
    strictly proper.

    Two things this block tells the compiler that it would otherwise have
    to guess:

    * **feedthrough is read from `D`**, not assumed. `D = 0` means the
      output cannot depend on the input in the same instant, so the block
      breaks algebraic loops -- which is what lets a strictly proper
      plant sit in a feedback loop with no algebraic solve.
    * **the sparsity patterns are the matrices themselves.** A companion
      realization from `TransferFunction` has an almost empty `A`, and
      `jacobian_sparsity()` uses that rather than assuming a dense
      coupling.

    Inputs  : u0..un      Outputs : y0..ym      States : x0..xk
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
    """`G(s) = num(s) / den(s)`, realized as a state space.

    `num` and `den` are coefficient sequences in DESCENDING powers of
    `s`, the numpy convention: `[1, 3]` is `s + 3`. The conversion is
    `scipy.signal.tf2ss`, which produces the controllable companion form
    -- so the states are not physically meaningful, they are whatever
    that realization makes them, and `x0` should usually be left at zero
    unless you know which realization you are initialising.

    A transfer function with `len(num) == len(den)` is proper but not
    strictly proper and gets a non-zero `D`, which means it has direct
    feedthrough and can close an algebraic loop. Add a pole to avoid it.

    Everything else -- ports, patterns, feedthrough -- is `StateSpace`.
    """

    def __init__(self, num, den, x0=None, name=None):
        from scipy.signal import tf2ss

        A, B, C, D = tf2ss(num, den)
        super().__init__(A, B, C, D, x0=x0, name=name)


class ZeroPole(StateSpace):
    """`G(s) = K prod(s - z) / prod(s - p)`, realized as a state space.

    The same object as `TransferFunction` entered a different way, which
    is the more natural one when the design was done by placing poles.
    Conversion is `scipy.signal.zpk2ss`; complex zeros and poles must
    appear in conjugate pairs for the realization to come out real.

    As with `TransferFunction`, the states belong to the realization
    rather than to anything physical.
    """

    def __init__(self, zeros, poles, gain, x0=None, name=None):
        from scipy.signal import zpk2ss

        A, B, C, D = zpk2ss(zeros, poles, gain)
        super().__init__(A, B, C, D, x0=x0, name=name)


class TransportDelay(Block):
    """A pure time delay: `y(t) = u(t - delay_time)`.

    A dead time, as produced by a pipe, a conveyor, a transmission link
    or a measurement pipeline. Unlike a Pade approximation this is the
    real thing -- no phase error, no non-minimum-phase zero -- and it is
    what makes a loop with transport lag hard to stabilise honestly.

    **It works by keeping a history and interpolating.** `output()`
    appends `(t, u)` on every call, looks back `delay_time`, and
    interpolates linearly between the two samples that straddle it. Three
    consequences follow, and all three matter:

    * the solver calls `output()` at trial points it may later reject, so
      the history is pruned backwards whenever time moves back. That
      keeps it consistent, but it means the stored history is the
      solver's step pattern and not a uniform grid.
    * **accuracy is the solver's step size**, not a parameter of this
      block. Linear interpolation over steps that the solver chose for a
      different reason can smear a sharp edge; if the delayed signal has
      one, cap `dt_max`.
    * before `t = delay_time` there is nothing to look back at, and the
      block outputs `initial_value`.

    With a positive delay the output cannot depend on the present input,
    so the block has no direct feedthrough and breaks algebraic loops. A
    delay of zero or less is a pass-through, and does have feedthrough.

    Inputs  : u0..un       Outputs : y0..yn       States : none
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
