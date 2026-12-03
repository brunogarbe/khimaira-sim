"""
Discontinuous blocks, and what a solver does when it meets one.

A saturation, a dead zone, a relay, a friction reversal: models a
diagram cannot do without, and all of them break the one assumption an
adaptive integrator is built on. `solve_ivp` estimates its error by
comparing two approximations of a smooth Taylor series. Across a kink or
a jump neither is right, the estimate explodes, the step is rejected and
halved, and the process repeats until the step is small enough that the
discontinuity is inside the round-off. The run finishes and the answer is
usually fine; it just cost fifty times what it should, and the crossing
instant is only located to the solver's tolerance.

Three remedies, in descending order of how well they work:

1. **An event.** Tell the solver where the switch is and it stops
   exactly there, restarts cleanly on the other side, and keeps its
   order throughout. `PWM`, `Relay` and `CoulombAndViscousFriction` all
   do this, and their docstrings are worth reading before writing a
   fourth -- the naive `event = u[0]` re-triggers forever at the root,
   and each of them shows a different way out.

2. **Smooth it.** `tanh(u/eps)` instead of `sign(u)`, a regularised
   square root instead of a bare one. Cheap, and it changes the model:
   `blocksim.hydraulics.orifice_flow` is the honest version, where the
   smoothing parameter is a documented argument rather than a fudge.

3. **Leave it, and cap `dt_max`.** Sometimes right for a saturation that
   is rarely active, and always right to measure before assuming.

The blocks here that carry an event say so. `Saturation` and `DeadZone`
do not: they are continuous, only their slopes jump, and that is usually
survivable.
"""

import numpy as np
from .core import Block, PeriodicClock

__all__ = [
    "CoulombAndViscousFriction",
    "CoulombViscousFriction",
    "DeadZone",
    "PWM",
    "Relay",
    "Saturation",
]


class PWM(Block):
    """
    Pulse Width Modulation (PWM) block.
    Generates a pulse train with a duty cycle defined by the input signal.

    The output is a hard step function of t (discontinuous at every rising
    and falling edge), so an adaptive ODE solver stepping through it blind
    would blur/miss the transitions. A PeriodicClock forces solve_ivp to
    stop exactly at every rising edge (its time is known in advance from
    `period` alone), and a zero-crossing event locates the falling edge
    (its time depends on the live duty_cycle input, so it cannot be
    scheduled ahead of time and must be found by root-finding). Both only
    sharpen *when* the solver stops -- output() itself is unchanged and
    still gives the exact value for any (t, u).

    The falling event is gated by an `_armed` flag, re-set at every rising
    edge and cleared once the falling edge fires: after solve_ivp stops
    exactly ON the root, restarting integration from that same instant
    would otherwise see the event value at (approximately) zero again and
    re-trigger with no time progress -- the Zeno guard in simulate_scipy
    exists for exactly this failure mode. Gating by mode (as Relay does
    via its hysteresis band) instead of by value keeps the event silent
    for the remainder of the period.
    """

    def __init__(self, period=1.0, amplitude=1.0, name=None):
        self.period = period
        self.amplitude = amplitude
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            name=name,
            inputs=[("duty_cycle", None)],
            outputs=[("y", None)],
        )
        self.clock = PeriodicClock(
            period=self.period, start=0.0, name=f"{self.name}_clock"
        )
        self.clock.bind(self)
        self._armed = True
        self.add_event(self.falling_event, self.falling_handler, direction=+1)

    def initialize(self):
        super().initialize()
        self._armed = True

    def update(self, t):
        self._armed = (
            True  # rising edge: re-arm the falling-edge detector for the new period
        )

    def falling_event(self, t, u):
        if not self._armed:
            return 1.0  # already fired this period; hold a constant sign so it can't re-trigger
        duty = np.clip(u[0], 0.0, 1.0)
        return (t % self.period) - self.period * duty

    def falling_handler(self, t, u):
        self._armed = False
        return None  # no other state to change; stopping here is the whole point

    def output(self, t, u):
        duty = np.clip(u[0], 0.0, 1.0)
        t_mod = t % self.period
        val = self.amplitude if t_mod < self.period * duty else 0.0
        return np.array([val], dtype=float)


class Relay(Block):
    """
    Relay block with hysteresis.
    Switches between on_output and off_output when thresholds are crossed.
    Uses zero-crossing event handlers for high precision in continuous
    simulation; in state-free (sampled) simulations the same events are
    detected on the sampling grid by the engine. The on/off mode is
    committed exclusively by the event handler -- output() never resolves
    the thresholds itself (see the comment in output()).
    """

    def __init__(
        self,
        switch_on=0.5,
        switch_off=-0.5,
        on_output=1.0,
        off_output=0.0,
        initial_state=False,
        name=None,
    ):
        self.switch_on = switch_on
        self.switch_off = switch_off
        self.on_output = on_output
        self.off_output = off_output
        self.initial_state = bool(initial_state)

        super().__init__(
            num_inputs=1,
            num_outputs=1,
            name=name,
            inputs=[("u", None)],
            outputs=[("y", None)],
        )

        self.current_state = self.initial_state
        # Register zero-crossing events:
        # Fired when crossing switch_on (rising/both) or switch_off (falling/both)
        self.add_event(self.relay_event, self.relay_handler, direction=0)

    def initialize(self):
        super().initialize()
        self.current_state = self.initial_state

    def relay_event(self, t, u):
        # Return distance to threshold
        if self.current_state:
            # We are ON, watching for falling below switch_off
            return u[0] - self.switch_off
        else:
            # We are OFF, watching for rising above switch_on
            return u[0] - self.switch_on

    def relay_handler(self, t, u):
        if self.current_state:
            if u[0] <= self.switch_off + 1e-9:
                self.current_state = False
        else:
            if u[0] >= self.switch_on - 1e-9:
                self.current_state = True
        return None

    def output(self, t):
        # Frozen to the committed mode: current_state changes ONLY in
        # relay_handler, at solver-located crossings. Resolving the
        # thresholds here instead (mutating or not) breaks the integration:
        # a mutation flips the event function's branch between brentq's
        # bracket evaluations, and even a pure instantaneous resolution
        # creates a sliding mode at an attractive switching surface (the
        # trial trajectory chatters on the threshold and the zero-crossing
        # never registers at step endpoints, stalling the solver).
        val = self.on_output if self.current_state else self.off_output
        return np.array([val], dtype=float)


class Saturation(Block):
    """Clamps the input to `[limit_min, limit_max]`.

    An actuator that cannot be commanded past its stops, a signal that a
    sensor cannot report beyond, a rate that a valve cannot exceed.

    Continuous, with a slope that jumps from 1 to 0 at each limit. That
    is the mild end of the discontinuity spectrum -- the value does not
    jump, only its derivative -- so no event is registered here and an
    adaptive solver will usually cross it at modest extra cost.

    **What it does not do is anti-windup.** Saturating the OUTPUT of a
    controller leaves that controller's integrator free to keep
    integrating against a limit it cannot see, so on reversal nothing
    happens until the accumulated state unwinds. If the block upstream
    integrates, clamp the state as well -- `continuous.IntegratorLimited`
    is exactly that -- or feed the saturation error back.

    Scalar in, scalar out. Stateless, with direct feedthrough.
    """

    def __init__(self, limit_min=-0.5, limit_max=0.5, name=None):
        self.limit_min = limit_min
        self.limit_max = limit_max
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            name=name,
            inputs=[("u", None)],
            outputs=[("y", None)],
        )

    def output(self, t, u):
        return np.clip(u, self.limit_min, self.limit_max)


class DeadZone(Block):
    """Zero inside `[limit_min, limit_max]`, and offset outside it.

    Above the upper limit the output is `u - limit_max`; below the lower,
    `u - limit_min`. So the response is shifted rather than merely
    gated: the output is continuous through both edges, starting from
    zero, which is what makes this a backlash or a valve overlap rather
    than a threshold detector. A block that passed `u` unchanged outside
    the band would jump by `limit_max` at the edge.

    Common uses: mechanical backlash, spool overlap in a hydraulic
    valve, a sensor threshold, a controller deliberately made
    insensitive near its setpoint.

    Continuous with a slope that jumps between 0 and 1 at each edge. No
    event is registered. A system that sits near an edge and dithers
    across it will cost the solver more than one that passes straight
    through.

    Scalar in, scalar out. Stateless, with direct feedthrough.
    """

    def __init__(self, limit_min=-0.5, limit_max=0.5, name=None):
        self.limit_min = limit_min
        self.limit_max = limit_max
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            name=name,
            inputs=[("u", None)],
            outputs=[("y", None)],
        )

    def output(self, t, u):
        val = u[0]
        if val > self.limit_max:
            return np.array([val - self.limit_max], dtype=float)
        elif val < self.limit_min:
            return np.array([val - self.limit_min], dtype=float)
        else:
            return np.zeros(1, dtype=float)


class CoulombAndViscousFriction(Block):
    """
    Coulomb and Viscous Friction block.
    y = coulomb * sign(u) + viscous * u

    sign(u) jumps by 2*coulomb whenever u crosses zero (the classic
    stick-slip discontinuity), and this feeds straight into derivative()
    in typical use, so an unguarded crossing costs the integrator its
    order right at that instant. A zero-crossing event is registered
    purely to force solve_ivp to stop exactly at the crossing, so it never
    has to fit a smooth step across the kink.

    Unlike PWM's falling edge, there is no clock to re-arm the detector
    on -- u can cross zero at any time, driven by whatever upstream
    dynamics feed it. A bare `event = u[0]` has the same restart-on-root
    problem noted on PWM: solve_ivp resumes exactly AT u==0, sees the
    event value at ~0 again, and re-triggers with no time progress until
    the Zeno guard aborts the run. The fix is the same one Relay uses --
    gate by mode, not by raw value -- implemented here as a Schmitt
    trigger with a tiny deadband (`event_deadband`): once triggered, the
    watched threshold flips to the *other* side of zero, so immediately
    after the handler runs the event value is a safely nonzero
    (~2*event_deadband) instead of ~0. output() is unaffected -- it still
    computes the exact sign(u) at whatever u the solver reports -- so this
    only introduces a numerically negligible (default 1e-9) delay in
    *when* a crossing is detected, not an error in the output value.
    """

    def __init__(self, coulomb=1.0, viscous=1.0, name=None, event_deadband=1e-9):
        self.coulomb = coulomb
        self.viscous = viscous
        self.event_deadband = event_deadband
        self._side = 0  # -1/+1 once known; 0 = undetermined (set on first evaluation)
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            name=name,
            inputs=[("u", None)],
            outputs=[("y", None)],
        )
        self.add_event(self.zero_cross_event, self.zero_cross_handler, direction=0)

    def initialize(self):
        super().initialize()
        self._side = 0

    def zero_cross_event(self, t, u):
        if self._side == 0:
            self._side = 1 if u[0] >= 0 else -1
        # side > 0: watch for u falling through -deadband (confirmed negative crossing)
        # side < 0: watch for u rising through +deadband (confirmed positive crossing)
        return u[0] + self._side * self.event_deadband

    def zero_cross_handler(self, t, u):
        self._side = -self._side
        return None

    def output(self, t, u):
        return np.array(
            [self.coulomb * np.sign(u[0]) + self.viscous * u[0]], dtype=float
        )


# Alias for ease of import
CoulombViscousFriction = CoulombAndViscousFriction
