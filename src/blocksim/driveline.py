"""
Driveline and powertrain: rotating inertias, gearing, clutches,
differentials and the compliance between them.

A driveline is a chain of inertias connected by things that are either
*stiff* -- a gear, a locked clutch -- or *compliant* -- a halfshaft, a
damper spring. Which one you write decides the causality, and getting
that choice right is most of the modelling:

* An **inertia** integrates torque into speed. It is the state.
* A **compliance** integrates a speed difference into a torque. It is
  also a state, and it is what lets two inertias be connected without an
  algebraic constraint between them.
* A **gear** is a static ratio, torque one way and speed the other. It
  has no state and adds no constraint as long as it sits between an
  inertia and a compliance rather than between two inertias.

Wired inertia-compliance-inertia, a driveline is causal by construction
with no algebraic loop -- the same pattern as `blocksim.hydraulics`, and
for the same reason. Wiring two inertias straight together through a
rigid gear *is* an algebraic constraint, and blocksim will tell you so by
finding a loop; either put a `TorsionalSpring` between them, or lump
them into one inertia with the gear ratio squared folded in, which is
what `reflect_inertia` is for.

This used to say that a *damped* `TorsionalSpring` reached through a
`Gear` still closed a loop -- the damper needs the current speeds, the
gear passes speed back the other way. That was wrong, and the way it was
wrong is worth keeping. The compiler was asking each block one question:
"do you have direct feedthrough?" A gear answers yes, and from one bit
it has to assume every output needs every input -- so the torque path
and the speed path looked joined, and a cycle appeared that does not
exist. `Gear.output_pattern()` now says which output needs which input,
and the loop is gone.

Angles are radians, speeds rad/s, torques N m, inertias kg m^2.
"""

import numpy as np

from .core import Block
from .table import LookupTable1D

__all__ = [
    "Clutch",
    "Differential",
    "EngineMap",
    "FinalDrive",
    "Gear",
    "RotationalInertia",
    "TorqueConverter",
    "TorsionalSpring",
    "reflect_inertia",
]


def reflect_inertia(inertia, ratio):
    """An inertia seen through a gear of `ratio = omega_in / omega_out`.

    Scales by `ratio^2`, because kinetic energy is what has to be
    preserved and speed scales by `ratio`. Use it to lump two inertias
    that a rigid gear would otherwise constrain together.
    """
    return float(inertia) * float(ratio) ** 2


# ==============================================================================
# states
# ==============================================================================
class RotationalInertia(Block):
    """A rotating mass: the speed state of a driveline node.

    Inputs  : n torques (N m)
    Outputs : [omega (rad/s), angle (rad), omega (rpm)]

        J domega/dt = sum(torques) - b omega

    Every torque port adds; wire a load in with a negative sign (a `Sum`
    with `signs="-"`, or a negative gain) rather than giving the block a
    sign convention to remember.
    """

    def __init__(
        self, inertia=0.1, damping=0.0, omega0=0.0, theta0=0.0, n_ports=2, name=None
    ):
        if inertia <= 0.0:
            raise ValueError(f"inertia must be positive, got {inertia}")
        self.inertia = float(inertia)
        self.damping = float(damping)
        self.n_ports = int(n_ports)
        super().__init__(
            num_inputs=self.n_ports,
            num_outputs=3,
            num_states=2,
            name=name,
            inputs=[(f"tau{i}", "N*m") for i in range(self.n_ports)],
            outputs=[("omega", "rad/s"), ("theta", "rad"), ("rpm", "rpm")],
            states=[("omega", "rad/s"), ("theta", "rad")],
        )
        self.x0 = np.array([float(omega0), float(theta0)])

    def derivative(self, t, x, u):
        net = float(np.sum(u)) - self.damping * x[0]
        return np.array([net / self.inertia, x[0]])

    def output(self, t, x):
        return np.array([x[0], x[1], x[0] * 30.0 / np.pi])


class TorsionalSpring(Block):
    """A compliant shaft: the torque state between two inertias.

    Inputs  : [omega_a, omega_b]
    Outputs : [torque (N m, a on b), wind-up angle (rad)]

        dphi/dt = omega_a - omega_b
        tau     = k phi + c (omega_a - omega_b)

    The wind-up angle is the state, which is exactly what makes two
    inertias connectable without constraining them. A halfshaft, a dual
    mass flywheel and a rubber coupling are all this block with different
    numbers; so, at very high stiffness, is a "rigid" shaft -- at the
    cost of a fast pole that wants an implicit solver.
    """

    def __init__(self, stiffness=1e4, damping=10.0, phi0=0.0, name=None):
        if stiffness <= 0.0:
            raise ValueError("stiffness must be positive")
        self.stiffness = float(stiffness)
        self.damping = float(damping)
        super().__init__(
            num_inputs=2,
            num_outputs=2,
            num_states=1,
            name=name,
            inputs=[("omega_a", "rad/s"), ("omega_b", "rad/s")],
            outputs=[("torque", "N*m"), ("phi", "rad")],
            states=[("phi", "rad")],
        )
        self.x0 = np.array([float(phi0)])

    def derivative(self, t, x, u):
        return np.array([u[0] - u[1]])

    def output(self, t, x, u):
        return np.array([self.stiffness * x[0] + self.damping * (u[0] - u[1]), x[0]])

    @property
    def has_direct_feedthrough(self):
        """Only when it is damped.

        Undamped, the torque is `k phi` -- a function of the state alone,
        which breaks any cycle running through this shaft. The damper
        term needs the current speeds, and that is what can close a loop
        when the shaft is also reached through a gear. Same test
        `StateSpace` makes on its D matrix.
        """
        return self.damping != 0.0

    def output_pattern(self):
        """The torque needs both speeds, through the damper; the wind-up
        angle is the state and needs neither."""
        return (
            np.array([[True], [True]]),
            np.array([[True, True], [False, False]]),
        )

    def natural_frequency(self, inertia_a, inertia_b):
        """The free-free torsional mode of two inertias on this shaft."""
        reduced = inertia_a * inertia_b / (inertia_a + inertia_b)
        return np.sqrt(self.stiffness / reduced)


# ==============================================================================
# ratios
# ==============================================================================
class Gear(Block):
    """An ideal-ratio gear pair, torque one way and speed the other.

    Inputs  : [torque in (N m), omega out (rad/s)]
    Outputs : [torque out (N m), omega in (rad/s)]

        omega_in  = ratio * omega_out
        torque_out = ratio * torque_in * efficiency

    The mixed causality is deliberate: it is what a gear *is* as a
    transformer, and it is what keeps the block free of state. Torque
    flows in with the input side, speed flows back from the output side,
    so put an inertia on one side and a compliance on the other.

    `ratio` is input speed over output speed, so a reduction has
    `ratio > 1`. Efficiency is applied to the torque in whichever
    direction power is flowing, so coasting is lossy too rather than
    quietly regenerating.
    """

    def __init__(self, ratio=3.0, efficiency=1.0, name=None):
        if ratio == 0.0:
            raise ValueError("ratio cannot be zero")
        if not 0.0 < efficiency <= 1.0:
            raise ValueError("efficiency must be in (0, 1]")
        self.ratio = float(ratio)
        self.efficiency = float(efficiency)
        super().__init__(
            num_inputs=2,
            num_outputs=2,
            name=name,
            inputs=[("tau_in", "N*m"), ("omega_out", "rad/s")],
            outputs=[("tau_out", "N*m"), ("omega_in", "rad/s")],
        )

    def output_pattern(self):
        """The identity, and that is the whole point of a transformer.

        Torque crosses one way, speed the other, and neither output
        touches the other input. Without this the compiler assumes both
        outputs need both inputs and finds an algebraic loop through a
        gear that closes nothing.
        """
        return (
            np.zeros((2, 0), dtype=bool),
            np.eye(2, dtype=bool),
        )

    def output(self, t, u):
        torque_in, omega_out = float(u[0]), float(u[1])
        omega_in = self.ratio * omega_out
        ideal = self.ratio * torque_in
        power_in = torque_in * omega_in
        # losses always subtract: driving or coasting, the gear takes its cut
        loss = self.efficiency if power_in >= 0.0 else 1.0 / self.efficiency
        return np.array([ideal * loss, omega_in])


class FinalDrive(Gear):
    """A `Gear` named for where it sits. Same equations."""


class Differential(Block):
    """An open differential: torque split, speeds averaged.
    
    Inputs
        [input torque (N m), omega_left, omega_right]
    
    Outputs
        [torque_left, torque_right, omega_in (rad/s), speed
        difference]
    
    ::
    
        omega_in    = ratio * (omega_l + omega_r) / 2
        tau_l = tau_r = ratio * tau_in * efficiency / 2
    
    An *open* differential, which is the honest default: it can only send
    equal torque to both sides, so one wheel on ice takes the other with
    it. `bias` above 1 makes it limited-slip by letting the slower side
    take more, up to that torque bias ratio.
    """

    def __init__(self, ratio=3.5, efficiency=0.97, bias=1.0, name=None):
        if bias < 1.0:
            raise ValueError("torque bias ratio cannot be below 1")
        self.ratio = float(ratio)
        self.efficiency = float(efficiency)
        self.bias = float(bias)
        super().__init__(
            num_inputs=3,
            num_outputs=4,
            name=name,
            inputs=[("tau_in", "N*m"), ("omega_l", "rad/s"), ("omega_r", "rad/s")],
            outputs=[
                ("tau_l", "N*m"),
                ("tau_r", "N*m"),
                ("omega_in", "rad/s"),
                ("delta_omega", "rad/s"),
            ],
        )

    def output_pattern(self):
        """Input speed and the speed difference come from the wheels
        alone -- no torque reaches them. The side torques need the input
        torque, and the wheel speeds too only once the differential is
        limited-slip."""
        biased = self.bias > 1.0
        return (
            np.zeros((4, 0), dtype=bool),
            np.array(
                [
                    [True, biased, biased],
                    [True, biased, biased],
                    [False, True, True],
                    [False, True, True],
                ]
            ),
        )

    def output(self, t, u):
        torque_in, omega_l, omega_r = (float(v) for v in u)
        omega_in = self.ratio * 0.5 * (omega_l + omega_r)
        total = self.ratio * torque_in * self.efficiency
        slip = omega_r - omega_l

        share = 0.5
        if self.bias > 1.0 and slip != 0.0:
            # the slower side takes more, up to the bias ratio
            extra = np.tanh(slip / 0.1) * (self.bias - 1.0) / (2.0 * (self.bias + 1.0))
            share = float(np.clip(0.5 + extra, 0.0, 1.0))

        return np.array([total * share, total * (1.0 - share), omega_in, slip])


# ==============================================================================
# couplings
# ==============================================================================
class Clutch(Block):
    """A friction clutch: capacity torque, regularized through lock-up.

    Inputs  : [engagement 0..1, omega_in, omega_out]
    Outputs : [transmitted torque (N m), slip speed (rad/s), locked?]

        tau = engagement * capacity * tanh(slip / slip_tol)

    A true stick-slip clutch is a constraint that changes the number of
    degrees of freedom when it locks, which means either an index switch
    or a complementarity solve. The `tanh` is the standard alternative:
    it is a very stiff viscous coupling near zero slip -- so the two
    sides track each other to within `slip_tol` -- and saturates at the
    capacity beyond. The reported `locked` flag is that comparison, so a
    controller can act on it, but the dynamics never actually change
    order.

    `slip_tol` trades fidelity for conditioning: smaller locks harder and
    integrates worse.
    """

    def __init__(self, capacity=200.0, slip_tol=0.5, name=None):
        if capacity <= 0.0 or slip_tol <= 0.0:
            raise ValueError("capacity and slip tolerance must be positive")
        self.capacity = float(capacity)
        self.slip_tol = float(slip_tol)
        super().__init__(
            num_inputs=3,
            num_outputs=3,
            name=name,
            inputs=[
                ("engagement", None),
                ("omega_in", "rad/s"),
                ("omega_out", "rad/s"),
            ],
            outputs=[("torque", "N*m"), ("slip", "rad/s"), ("locked", None)],
        )

    def output_pattern(self):
        """Slip and the lock flag are about the two speeds; only the
        transmitted torque cares whether the clutch is engaged."""
        return (
            np.zeros((3, 0), dtype=bool),
            np.array(
                [
                    [True, True, True],
                    [False, True, True],
                    [False, True, True],
                ]
            ),
        )

    def output(self, t, u):
        engagement = float(np.clip(u[0], 0.0, 1.0))
        slip = float(u[1] - u[2])
        torque = engagement * self.capacity * np.tanh(slip / self.slip_tol)
        return np.array([torque, slip, float(abs(slip) < self.slip_tol)])


class TorqueConverter(Block):
    """A fluid coupling with a stator: the thing that lets an engine idle
    against a stopped car.
    
    Inputs
        [omega_pump (rad/s), omega_turbine (rad/s)]
    
    Outputs
        [pump torque (N m), turbine torque (N m), speed ratio,
        torque ratio]
    
    ::
    
        tau_pump    = K(sr) * omega_pump^2
        tau_turbine = TR(sr) * tau_pump,   sr = omega_t / omega_p
    
    Both curves are functions of the speed ratio and both come from the
    manufacturer, so they are ``LookupTable1D`` objects here rather than fitted
    formulas. The defaults are a generic single-stage converter: about
    2:1 torque multiplication at stall, falling to 1:1 at the coupling
    point around sr = 0.9, past which the stator freewheels.
    
    Above the coupling point it becomes a fluid coupling and the torque
    ratio stays at 1; the capacity factor keeps falling, which is why a
    converter without a lock-up clutch always slips a little.
    """

    #: speed ratio -> capacity factor K, N m / (rad/s)^2
    DEFAULT_CAPACITY = (
        [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0],
        [3.2e-4, 3.1e-4, 2.9e-4, 2.6e-4, 2.0e-4, 1.4e-4, 8.0e-5, 0.0],
    )
    #: speed ratio -> torque ratio
    DEFAULT_TORQUE_RATIO = (
        [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0],
        [2.0, 1.8, 1.55, 1.33, 1.12, 1.0, 1.0, 1.0],
    )

    def __init__(self, capacity=None, torque_ratio=None, name=None):
        cap = capacity or self.DEFAULT_CAPACITY
        ratio = torque_ratio or self.DEFAULT_TORQUE_RATIO
        self.capacity = LookupTable1D(cap[0], cap[1], name="K")
        self.torque_ratio = LookupTable1D(ratio[0], ratio[1], name="TR")
        super().__init__(
            num_inputs=2,
            num_outputs=4,
            name=name,
            inputs=[("omega_p", "rad/s"), ("omega_t", "rad/s")],
            outputs=[
                ("tau_p", "N*m"),
                ("tau_t", "N*m"),
                ("speed_ratio", None),
                ("torque_ratio", None),
            ],
        )

    def _lookup(self, table, value):
        return float(table.output(0.0, np.array([float(value)]))[0])

    def output(self, t, u):
        omega_p, omega_t = float(u[0]), float(u[1])
        if abs(omega_p) < 1e-6:
            return np.array([0.0, 0.0, 0.0, 1.0])

        speed_ratio = float(np.clip(omega_t / omega_p, 0.0, 1.0))
        k = self._lookup(self.capacity, speed_ratio)
        ratio = self._lookup(self.torque_ratio, speed_ratio)

        tau_pump = k * omega_p * abs(omega_p)
        return np.array([tau_pump, ratio * tau_pump, speed_ratio, ratio])


# ==============================================================================
# prime mover
# ==============================================================================
class EngineMap(Block):
    """Steady-state engine torque from throttle and speed, with a
    first-order lag for the manifold and combustion delay.

    Inputs  : [throttle 0..1, omega (rad/s)]
    Outputs : [torque (N m), wide-open torque at this speed (N m)]

    The map is a wide-open-throttle torque curve against speed, scaled by
    throttle and offset by a friction torque that does not scale -- which
    is why a closed throttle gives *negative* torque (engine braking)
    rather than zero, and why the model coasts correctly.
    """

    #: rad/s -> N m at wide open throttle, a generic naturally
    #: aspirated four-cylinder
    DEFAULT_WOT = (
        [80.0, 150.0, 250.0, 350.0, 450.0, 550.0, 650.0],
        [120.0, 165.0, 195.0, 200.0, 190.0, 170.0, 140.0],
    )

    def __init__(self, wot=None, friction=25.0, tau=0.15, T0=0.0, name=None):
        curve = wot or self.DEFAULT_WOT
        self.wot = LookupTable1D(curve[0], curve[1], name="wot")
        self.friction = float(friction)
        self.tau = float(tau)
        super().__init__(
            num_inputs=2,
            num_outputs=2,
            num_states=1,
            name=name,
            inputs=[("throttle", None), ("omega", "rad/s")],
            outputs=[("torque", "N*m"), ("wot_torque", "N*m")],
            states=[("torque", "N*m")],
        )
        self.x0 = np.array([float(T0)])

    def steady_torque(self, throttle, omega):
        """What the map asks for, before the lag."""
        wide_open = float(self.wot.output(0.0, np.array([float(omega)]))[0])
        return np.clip(throttle, 0.0, 1.0) * (wide_open + self.friction) - self.friction

    def derivative(self, t, x, u):
        target = self.steady_torque(float(u[0]), float(u[1]))
        return np.array([(target - x[0]) / self.tau])

    def output(self, t, x, u):
        wide_open = float(self.wot.output(0.0, np.array([float(u[1])]))[0])
        return np.array([x[0], wide_open])
