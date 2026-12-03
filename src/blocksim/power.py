"""
Power systems: transmission networks, synchronous machines and their controls.

Scope and frame
---------------
This is **positive-sequence, per-unit transient stability**, the model
class every grid dynamics study is written in: the network is treated as
algebraic and balanced, phasors rotate at synchronous speed, and the
dynamics that are kept are the ones slower than a cycle -- rotor swings,
flux decay, exciters, governors. It is not an electromagnetic-transient
model. If you need switching, unbalance or travelling waves, that is
`blocksim.electrical.Circuit`, which solves the actual instantaneous
network by modified nodal analysis. The two do not mix, and the reason
they do not is the whole difference between the fields.

Two coordinate systems, and one rotation between them
-----------------------------------------------------
Everything on the network side is a phasor on the **synchronous
reference frame**, carried as a real and an imaginary part. Everything
inside a machine is on that machine's own **rotor dq frame**, which
leads the reference by its rotor angle `delta`. The transformation is

    v_d = V_re sin(delta) - V_im cos(delta)
    v_q = V_re cos(delta) + V_im sin(delta)

and its inverse the other way. Getting this rotation backwards produces a
model that runs, oscillates plausibly, and is wrong -- so `initialise()`
below computes a machine's starting state from a power-flow solution
through the same transformation, and the test suite starts a machine
from a power flow and checks that nothing moves.

Why the network is not an algebraic loop
----------------------------------------
A machine's terminal current depends on its terminal voltage, and the
bus voltage depends on every machine's current: written naively that is
one algebraic loop the width of the whole network, re-solved at every
derivative evaluation. Real transient-stability codes avoid it by
folding each machine's **Norton admittance** `1/(Ra + jX'')` into the bus
admittance matrix, leaving the machine to inject a current that depends
only on its own states. That is what `Grid.machine()` does, and it is why
`SynchronousMachine` reports its injection with no dependence on the
voltage input at all -- declared per port, so the compiler can see it.

The exception is a machine with **subtransient saliency**, `X''d` not
equal to `X''q`. Then the stator relation cannot be written as one
complex admittance and the machine really is simultaneous with the
network; the block says so, and blocksim solves the loop. The loop is
linear at fixed rotor angle, so Newton converges immediately and
`System.fuse()` will solve it in closed form. Round-rotor machines
normally have `X''d = X''q`, which is why the loop-free path is the
default -- but the salient one is exact rather than approximated, and
which you get is your choice, not a silent one.

Per unit
--------
All network quantities are per unit on the system base (`Grid.base_mva`).
Machine parameters are per unit on the **machine's own** base; pass
`mva=` and the block refers them for you. `H` is in seconds on the
machine base, time is in seconds, and `delta` is in radians.
"""

import cmath
import math

import numpy as np

from .core import Block

__all__ = [
    "Exciter",
    "Governor",
    "Grid",
    "Network",
    "PowerFlowError",
    "PowerFlowResult",
    "SynchronousMachine",
    "ZIPLoad",
    "power_flow",
    "to_dq",
    "to_network",
]

#: bus roles, in the language of a power flow
SLACK, PV, PQ = "slack", "pv", "pq"


class PowerFlowError(RuntimeError):
    """A power flow did not converge, or was not well posed."""


# ==============================================================================
# the rotation between the two frames
# ==============================================================================
def to_dq(re, im, delta):
    """Synchronous reference frame -> a rotor frame leading it by `delta`."""
    sin, cos = math.sin(delta), math.cos(delta)
    return re * sin - im * cos, re * cos + im * sin


def to_network(d, q, delta):
    """A rotor frame leading by `delta` -> the synchronous reference frame."""
    sin, cos = math.sin(delta), math.cos(delta)
    return d * sin + q * cos, q * sin - d * cos


# ==============================================================================
# building a network
# ==============================================================================
class Grid:
    """Buses, branches and shunts: the data a network is built from.

    Separate from the `Network` block for the same reason `Netlist` is
    separate from `Circuit` -- the description is worth having on its own,
    because the power flow and the dynamic simulation both read it and
    neither one owns it.

    A bus is created by name on first mention. `load()` and `generator()`
    are power-flow data; `machine()` and `shunt()` are admittances and go
    into the bus admittance matrix. A synchronous machine is *both*: its
    scheduled output is a generator for the power flow, and its Norton
    admittance is a shunt for the dynamics, and those are two calls
    because they are answers to two different questions.
    """

    def __init__(self, base_mva=100.0, frequency=60.0):
        self.base_mva = float(base_mva)
        self.frequency = float(frequency)
        self.names = []
        self.kind = {}
        self.v_set = {}
        self.p_set = {}
        self.q_set = {}
        self.shunts = {}
        self.angle_set = {}
        self.branches = []  # (from, to, series, half, half, ratio)

    # ---- buses -------------------------------------------------------------
    def bus(self, name, kind=PQ, v=1.0, angle=0.0):
        """Declare a bus and its role. Buses are also created implicitly by
        any branch that mentions them, as PQ."""
        name = str(name)
        if name not in self.kind:
            self.names.append(name)
            self.p_set[name] = 0.0
            self.q_set[name] = 0.0
            self.shunts[name] = 0.0 + 0.0j
            self.angle_set[name] = 0.0
        self.kind[name] = kind
        self.v_set[name] = float(v)
        self.angle_set[name] = math.radians(float(angle))
        return name

    def _touch(self, name):
        name = str(name)
        if name not in self.kind:
            self.bus(name, kind=PQ)
        return name

    def index(self, name):
        return self.names.index(str(name))

    @property
    def n_buses(self):
        return len(self.names)

    # ---- power-flow data ---------------------------------------------------
    def load(self, bus, p=0.0, q=0.0):
        """A constant-power draw, per unit on the system base. Subtracts
        from the bus injection, which is the sign convention a power flow
        is written in."""
        bus = self._touch(bus)
        self.p_set[bus] -= float(p)
        self.q_set[bus] -= float(q)
        return self

    def generator(self, bus, p=0.0, q=0.0, v=None):
        """A scheduled injection. Giving `v` makes the bus PV: the power
        flow will hold that voltage and solve for the reactive power
        instead of taking the one given here."""
        bus = self._touch(bus)
        self.p_set[bus] += float(p)
        self.q_set[bus] += float(q)
        if v is not None:
            self.v_set[bus] = float(v)
            if self.kind[bus] != SLACK:
                self.kind[bus] = PV
        return self

    # ---- admittances -------------------------------------------------------
    def shunt(self, bus, g=0.0, b=0.0):
        """A fixed admittance to ground: a capacitor bank, a reactor, or
        the constant-impedance part of a load, which belongs here rather
        than in a `ZIPLoad` because here it costs nothing to evaluate."""
        bus = self._touch(bus)
        self.shunts[bus] += complex(float(g), float(b))
        return self

    def line(self, frm, to, r=0.0, x=0.0, b=0.0, g=0.0):
        """A transmission line as its pi equivalent: a series impedance
        and half the total line charging at each end."""
        frm, to = self._touch(frm), self._touch(to)
        if r == 0.0 and x == 0.0:
            raise ValueError(f"line {frm}-{to} has no impedance at all")
        series = 1.0 / complex(float(r), float(x))
        half = complex(float(g), float(b)) / 2.0
        self.branches.append((frm, to, series, half, half, 1.0 + 0.0j))
        return self

    def transformer(self, frm, to, r=0.0, x=0.0, tap=1.0, shift=0.0):
        """A two-winding transformer with an off-nominal ratio.

        `tap` is the ratio on the `frm` side and `shift` is a phase shift
        in degrees. The stamp is the standard off-nominal pi equivalent,
        which is *not* symmetric when there is a phase shift -- the two
        off-diagonal terms differ by a conjugate, and that asymmetry is
        the thing a phase-shifting transformer exists to produce.
        """
        frm, to = self._touch(frm), self._touch(to)
        if r == 0.0 and x == 0.0:
            raise ValueError(f"transformer {frm}-{to} has no impedance at all")
        series = 1.0 / complex(float(r), float(x))
        ratio = cmath.rect(float(tap), math.radians(float(shift)))
        if ratio == 0:
            raise ValueError("a transformer tap of zero is an open circuit")
        self.branches.append((frm, to, series, 0.0j, 0.0j, ratio))
        return self

    def machine(self, bus, ra=0.0, x=0.2, mva=None):
        """Fold a machine's Norton admittance `1/(Ra + jX'')` into the bus.

        This is what lets a machine inject a current that depends only on
        its own states. `x` is the reactance the machine's stator presents
        to the network -- `X''d` for a subtransient model, `X'd` for a
        classical one -- and it must be the same number the machine block
        is given, or the network will be solving a different circuit from
        the one the machine thinks it is driving.
        """
        bus = self._touch(bus)
        impedance = complex(float(ra), float(x))
        if mva is not None:
            impedance *= self.base_mva / float(mva)
        self.shunts[bus] += 1.0 / impedance
        return self

    # ---- assembly ----------------------------------------------------------
    def ybus(self):
        """The complex bus admittance matrix."""
        n = self.n_buses
        y = np.zeros((n, n), dtype=complex)
        for name, value in self.shunts.items():
            i = self.index(name)
            y[i, i] += value
        for frm, to, series, from_shunt, to_shunt, ratio in self.branches:
            i, j = self.index(frm), self.index(to)
            y[i, i] += (series + from_shunt) / (ratio * ratio.conjugate()).real
            y[j, j] += series + to_shunt
            y[i, j] -= series / ratio.conjugate()
            y[j, i] -= series / ratio
        return y

    def bus_types(self):
        """(slack index, PV indices, PQ indices), as arrays."""
        slack = [i for i, n in enumerate(self.names) if self.kind[n] == SLACK]
        if len(slack) != 1:
            raise PowerFlowError(
                f"a power flow needs exactly one slack bus, found {len(slack)}"
            )
        pv = np.array(
            [i for i, n in enumerate(self.names) if self.kind[n] == PV], dtype=int
        )
        pq = np.array(
            [i for i, n in enumerate(self.names) if self.kind[n] == PQ], dtype=int
        )
        return slack[0], pv, pq


# ==============================================================================
# power flow
# ==============================================================================
class PowerFlowResult:
    """What a converged power flow knows.

    `voltage` is complex per unit on the synchronous reference; `p` and
    `q` are the net injections at every bus, which for the slack and PV
    buses are the answers rather than the data.
    """

    def __init__(self, grid, voltage, iterations, mismatch):
        self.grid = grid
        self.voltage = voltage
        self.iterations = int(iterations)
        self.mismatch = float(mismatch)
        power = voltage * np.conj(grid.ybus() @ voltage)
        self.p = power.real
        self.q = power.imag

    def __getitem__(self, name):
        """The complex voltage at a bus, by name."""
        return self.voltage[self.grid.index(name)]

    @property
    def magnitude(self):
        return np.abs(self.voltage)

    @property
    def angle(self):
        return np.angle(self.voltage)

    def at(self, name):
        """(complex voltage, complex power injected) at one bus."""
        i = self.grid.index(name)
        return self.voltage[i], complex(self.p[i], self.q[i])

    @property
    def losses(self):
        """Total real power lost in the network; everything injected has
        to go somewhere, and what is not consumed is heat in the lines.
        """
        return float(np.sum(self.p))

    def summary(self):
        lines = [f"{'bus':>10} {'kind':>6} {'|V|':>8} {'angle':>9} {'P':>9} {'Q':>9}"]
        for i, name in enumerate(self.grid.names):
            lines.append(
                f"{name:>10} {self.grid.kind[name]:>6} {abs(self.voltage[i]):>8.4f} "
                f"{math.degrees(np.angle(self.voltage[i])):>8.3f} "
                f"{self.p[i]:>9.4f} {self.q[i]:>9.4f}"
            )
        return "\n".join(lines)


def power_flow(grid, tolerance=1e-10, max_iterations=30, flat_start=True):
    """Newton-Raphson power flow in polar coordinates.
    
    Solves for the bus voltages that make the injections match what was
    scheduled: angle everywhere but the slack, magnitude at the PQ buses.
    The Jacobian is analytic, built from the complex derivatives
    
    ::
    
        dS/d``|V|`` = diag(V) conj(Y diag(V/``|V|``)) + conj(diag(YV)) diag(V/``|V|``)
        dS/dth  = j diag(V) (conj(diag(YV)) - conj(Y diag(V)))
    
    which is the compact way to write the four blocks of the textbook
    Jacobian without writing four loops.
    
    Newton is used rather than one of the decoupled approximations
    because it is quadratic and because the decoupled ones are only valid
    on high-voltage networks where resistance is small -- an assumption
    worth making deliberately, not by default.
    """
    y = grid.ybus()
    _, pv, pq = grid.bus_types()
    pvpq = np.concatenate([pv, pq]).astype(int)

    scheduled = np.array([grid.p_set[b] for b in grid.names]) + 1j * np.array(
        [grid.q_set[b] for b in grid.names]
    )
    magnitude = np.array([grid.v_set[b] for b in grid.names])
    angle = np.array([grid.angle_set[b] for b in grid.names])
    if flat_start:
        # the PQ buses are the unknowns; starting them anywhere but at the
        # nominal voltage is guessing, and Newton is quadratic enough not
        # to need the guess
        magnitude[pq] = 1.0
        angle[pq] = 0.0
    voltage = magnitude * np.exp(1j * angle)

    mismatch = np.inf
    for iteration in range(1, max_iterations + 1):
        power = voltage * np.conj(y @ voltage)
        residual = np.concatenate(
            [(power.real - scheduled.real)[pvpq], (power.imag - scheduled.imag)[pq]]
        )
        mismatch = float(np.max(np.abs(residual))) if residual.size else 0.0
        if mismatch < tolerance:
            return PowerFlowResult(grid, voltage, iteration - 1, mismatch)

        current = y @ voltage
        normalised = voltage / np.abs(voltage)
        ds_dv = np.diag(voltage) @ np.conj(y @ np.diag(normalised)) + np.diag(
            np.conj(current) * normalised
        )
        ds_da = (
            1j
            * np.diag(voltage)
            @ (np.conj(np.diag(current)) - np.conj(y @ np.diag(voltage)))
        )

        jacobian = np.block(
            [
                [ds_da[np.ix_(pvpq, pvpq)].real, ds_dv[np.ix_(pvpq, pq)].real],
                [ds_da[np.ix_(pq, pvpq)].imag, ds_dv[np.ix_(pq, pq)].imag],
            ]
        )
        try:
            step = np.linalg.solve(jacobian, -residual)
        except np.linalg.LinAlgError as exc:
            raise PowerFlowError(
                f"the power-flow Jacobian is singular at iteration {iteration}; "
                f"the network is probably split, or a bus has no path to the slack"
            ) from exc

        angle = np.angle(voltage)
        magnitude = np.abs(voltage)
        angle[pvpq] += step[: pvpq.size]
        magnitude[pq] += step[pvpq.size :]
        voltage = magnitude * np.exp(1j * angle)

    if mismatch < 1e-6:
        # Newton stalled somewhere small. That is not what an infeasible
        # network looks like -- it is what round-off looks like. The
        # residual is computed as V conj(Y V), so an admittance many
        # orders of magnitude above the rest of the matrix costs that
        # many digits, and the mismatch simply cannot be driven below
        # the floor those digits leave behind.
        raise PowerFlowError(
            f"the power flow stalled at a mismatch of {mismatch:.3e} per unit "
            f"after {max_iterations} iterations, short of the requested "
            f"{tolerance:.1e}. A mismatch that small is a scaling problem, not "
            f"an infeasible network: look for a branch impedance orders of "
            f"magnitude away from the others, or ask for a looser tolerance."
        )
    raise PowerFlowError(
        f"the power flow did not converge in {max_iterations} iterations; "
        f"the largest mismatch is still {mismatch:.3e} per unit"
    )


# ==============================================================================
# the network as a block
# ==============================================================================
class Network(Block):
    """The algebraic network: currents in, voltages out.

    One LU factorisation of the bus admittance matrix at construction and
    one triangular solve per evaluation. `Y` is constant because every
    machine's Norton admittance and every constant-impedance load has
    already been folded into it, which is what leaves the machines with
    nothing to be simultaneous with.

    Inputs  : I_re, I_im per bus, in `grid.names` order
    Outputs : V_re, V_im per bus, same order
    """

    def __init__(self, grid, name=None):
        from scipy.linalg import lu_factor

        self.grid = grid
        self.y = grid.ybus()
        if np.linalg.matrix_rank(self.y) < self.y.shape[0]:
            raise PowerFlowError(
                "the bus admittance matrix is singular: some bus has no "
                "admittance to ground anywhere in its island, so its voltage "
                "is not determined by any injection"
            )
        self._lu = lu_factor(self.y)
        super().__init__(
            name=name,
            inputs=[
                (f"{part}_{bus}", "pu")
                for bus in grid.names
                for part in ("I_re", "I_im")
            ],
            outputs=[
                (f"{part}_{bus}", "pu")
                for bus in grid.names
                for part in ("V_re", "V_im")
            ],
        )

    def solve(self, injection):
        """Bus voltages for a complex injection vector."""
        from scipy.linalg import lu_solve

        return lu_solve(self._lu, injection)

    def output(self, t, u):
        u = np.asarray(u, dtype=float)
        voltage = self.solve(u[0::2] + 1j * u[1::2])
        result = np.empty(self.num_outputs)
        result[0::2] = voltage.real
        result[1::2] = voltage.imag
        return result

    def ports_of(self, bus):
        """(re, im) port indices for one bus -- the same pair on either
        side, so it wires both directions."""
        i = self.grid.index(bus)
        return 2 * i, 2 * i + 1


# ==============================================================================
# the synchronous machine
# ==============================================================================
class SynchronousMachine(Block):
    """A generator, at one of the three orders that are actually used.
    
    ==== ====================================== =========================
    ord  states                                 what it represents
    ==== ====================================== =========================
    2    delta, omega                           constant flux behind X'd
    4    + E'q, E'd                             field and q-axis transient
    6    + E''q, E''d                           damper windings as well
    ==== ====================================== =========================
    
    Order 2 is the classical model: no exciter can act on it, because
    there is no field flux to act on. Order 4 is the two-axis model, and
    the first one an AVR means anything to. Order 6 adds the dampers,
    which is what the first cycle of a fault actually looks like.
    
    The rotor equations are
    
    ::
    
        T'do dE'q/dt  = -E'q + Efd - (Xd - X'd) Id
        T'qo dE'd/dt  = -E'd + (Xq - X'q) Iq
        T''do dE''q/dt = -E''q + E'q - (X'd - X''d) Id
        T''qo dE''d/dt = -E''d + E'd + (X'q - X''q) Iq
    
    and the swing equation is written in power, with speed in per unit::
    
        d(delta)/dt = 2 pi f (omega - 1)
        2H d(omega)/dt = Pm - Pe - D (omega - 1)
    
    `Pe` is the air-gap power `v_d Id + v_q Iq + Ra (Id^2 + Iq^2)`, so the
    stator loss is charged where it happens rather than being folded into
    the terminal power.
    
    **Which sixth-order machine this is.** The rotor equations above are
    the **Anderson-Fouad** (equivalently Sauer & Pai) form, carrying the
    subtransient voltage directly as a state. That is not the only
    sixth-order machine in use, and the difference shows the moment you
    compare against another tool. PSS/E's `GENROU`, and ANDES's port of
    it, carry the damper flux instead and interpolate the subtransient
    flux from it through the leakage reactance; reduced, that is the same
    equation plus a term `T''do (X''d/X'd) dE'q/dt`. Both are standard
    and neither approximates the other. They agree exactly at any steady
    state, where that extra term is zero, and differ in a transient by an
    amount first order in `T''do` -- about 2% of a rotor swing on the
    parameters in `examples/power/ex02`, which measures it rather than
    taking anyone's word for it.
    
    **The stator, and where the algebraic loop went.** The stator relation
    
    ::
    
        v_d = -Ra Id + X''q Iq + E''d
        v_q = -Ra Iq - X''d Id + E''q
    
    is one complex admittance `1/(Ra + jX'')` exactly when `X''d = X''q`,
    and then the machine's injection into a network that has already
    absorbed that admittance is `E''/(Ra + jX'')` -- a function of the
    states alone. When the two differ the relation mixes the axes, the
    injection genuinely depends on the terminal voltage, and this block
    says so through `output_pattern()`; blocksim then solves the loop,
    which is linear at fixed rotor angle. Nothing is approximated either
    way. Note that order 4 is usually salient (`X'q` is rarely `X'd`) and
    order 6 usually is not.
    
    Inputs
        V_re, V_im [pu], Efd [pu], Pm [pu]
    
    Outputs
        I_re, I_im [pu], omega [pu], delta [rad],
        Pe [pu], Vt [pu], Id [pu], Iq [pu]
    """

    def __init__(
        self,
        h=6.0,
        d=0.0,
        xd=1.8,
        xq=1.7,
        xdp=0.3,
        xqp=0.55,
        xdpp=0.25,
        xqpp=None,
        ra=0.0,
        tdop=8.0,
        tqop=0.4,
        tdopp=0.03,
        tqopp=0.05,
        order=6,
        frequency=60.0,
        mva=None,
        base_mva=100.0,
        name=None,
    ):
        if order not in (2, 4, 6):
            raise ValueError(f"order must be 2, 4 or 6, got {order}")
        scale = 1.0 if mva is None else float(base_mva) / float(mva)
        self.order = int(order)
        self.h = float(h) / scale  # H on the machine base -> the system base
        self.damping = float(d)
        self.ra = float(ra) * scale
        self.xd, self.xq = float(xd) * scale, float(xq) * scale
        self.xdp, self.xqp = float(xdp) * scale, float(xqp) * scale
        self.xdpp = float(xdpp) * scale
        self.xqpp = self.xdpp if xqpp is None else float(xqpp) * scale
        self.tdop, self.tqop = float(tdop), float(tqop)
        self.tdopp, self.tqopp = float(tdopp), float(tqopp)
        self.omega_base = 2.0 * math.pi * float(frequency)

        # what the stator shows the network, per order
        if self.order == 2:
            self.xdd, self.xqd = self.xdp, self.xdp
        elif self.order == 4:
            self.xdd, self.xqd = self.xdp, self.xqp
        else:
            self.xdd, self.xqd = self.xdpp, self.xqpp
        self.salient = self.xdd != self.xqd
        self.norton = 1.0 / complex(self.ra, self.norton_reactance)

        #: constant flux for order 2, set by `initialise()`
        self.e_const = (0.0, 0.0)

        labels = ["delta", "omega", "Eqp", "Edp", "Eqpp", "Edpp"][: self.order]
        units = ["rad", "pu", "pu", "pu", "pu", "pu"][: self.order]
        super().__init__(
            name=name,
            inputs=[("V_re", "pu"), ("V_im", "pu"), ("Efd", "pu"), ("Pm", "pu")],
            outputs=[
                ("I_re", "pu"),
                ("I_im", "pu"),
                ("omega", "pu"),
                ("delta", "rad"),
                ("Pe", "pu"),
                ("Vt", "pu"),
                ("Id", "pu"),
                ("Iq", "pu"),
            ],
            states=list(zip(labels, units)),
        )
        self.x0 = np.zeros(self.order)
        self.x0[1] = 1.0

    @property
    def norton_reactance(self):
        """What the stator shows the network; the reactance to hand
        `Grid.machine()` so that the bus matrix and this block are
        describing the same circuit.
        
        The mean of the two axes. For a machine with no saliency at this
        order that is simply the reactance; for a salient one it is the
        part of the stator that can be written as a shunt, and the rest
        stays in the injection, where it is exact.
        """
        return 0.5 * (self.xdd + self.xqd)

    # ---- the stator --------------------------------------------------------
    def internal(self, x):
        """(E''d, E''q): the voltage behind the subtransient reactance."""
        if self.order == 2:
            return self.e_const
        if self.order == 4:
            return float(x[3]), float(x[2])
        return float(x[5]), float(x[4])

    def currents(self, x, v_re, v_im):
        """(Id, Iq, v_d, v_q) from the stator relation."""
        delta = float(x[0])
        v_d, v_q = to_dq(v_re, v_im, delta)
        e_d, e_q = self.internal(x)
        a, b = e_d - v_d, e_q - v_q
        den = self.ra * self.ra + self.xdd * self.xqd
        i_d = (self.ra * a + self.xqd * b) / den
        i_q = (self.ra * b - self.xdd * a) / den
        return i_d, i_q, v_d, v_q

    def injection(self, x, v_re, v_im):
        """The current this machine puts into a network that has already
        absorbed its Norton admittance."""
        if not self.salient:
            e_d, e_q = self.internal(x)
            source = complex(*to_network(e_d, e_q, float(x[0]))) * self.norton
            return source.real, source.imag
        i_d, i_q, _, _ = self.currents(x, v_re, v_im)
        total = complex(*to_network(i_d, i_q, float(x[0])))
        total += complex(v_re, v_im) * self.norton
        return total.real, total.imag

    # ---- block interface ---------------------------------------------------
    def output(self, t, x, u):
        v_re, v_im = float(u[0]), float(u[1])
        i_re, i_im = self.injection(x, v_re, v_im)
        i_d, i_q, v_d, v_q = self.currents(x, v_re, v_im)
        power = v_d * i_d + v_q * i_q + self.ra * (i_d * i_d + i_q * i_q)
        return np.array(
            [
                i_re,
                i_im,
                float(x[1]),
                float(x[0]),
                power,
                math.hypot(v_re, v_im),
                i_d,
                i_q,
            ]
        )

    def output_pattern(self):
        states = np.ones((8, self.order), dtype=bool)
        states[2, :] = False
        states[2, 1] = True  # omega is omega
        states[3, :] = False
        states[3, 0] = True  # delta is delta
        feed = np.zeros((8, 4), dtype=bool)
        feed[4:, 0:2] = True  # the diagnostics read the terminal voltage
        if self.salient:
            feed[0:2, 0:2] = True  # and so does the injection, if salient
        return states, feed

    def derivative(self, t, x, u):
        v_re, v_im, efd, p_mech = (float(value) for value in u[:4])
        i_d, i_q, v_d, v_q = self.currents(x, v_re, v_im)
        power = v_d * i_d + v_q * i_q + self.ra * (i_d * i_d + i_q * i_q)
        speed = float(x[1])

        rates = np.zeros(self.order)
        rates[0] = self.omega_base * (speed - 1.0)
        rates[1] = (p_mech - power - self.damping * (speed - 1.0)) / (2.0 * self.h)
        if self.order >= 4:
            rates[2] = (-x[2] + efd - (self.xd - self.xdp) * i_d) / self.tdop
            rates[3] = (-x[3] + (self.xq - self.xqp) * i_q) / self.tqop
        if self.order == 6:
            rates[4] = (-x[4] + x[2] - (self.xdp - self.xdpp) * i_d) / self.tdopp
            rates[5] = (-x[5] + x[3] + (self.xqp - self.xqpp) * i_q) / self.tqopp
        return rates

    # ---- starting it where the power flow left off -------------------------
    def initialise(self, voltage, power):
        """Set `x0` from a terminal condition, and return (Efd, Pm).

        `voltage` and `power` are the complex terminal voltage and the
        complex power the machine is delivering, both per unit on the
        system base -- exactly what `PowerFlowResult.at()` hands back. The
        field voltage and mechanical power returned are what the machine
        needs to sit still at that point, and are the reference inputs an
        exciter and a governor are then built around.

        The rotor angle comes from a test voltage `V + (Ra + jX) I`,
        which is where the rotor points by definition; everything else
        follows from the stator relation at that angle. `X` is `Xq` for
        the models that have a field to place, and `X'd` for the
        classical model -- whose angle *is* the angle of the constant
        voltage behind transient reactance, and not a q axis, because it
        has no q-axis winding to speak of. Using `Xq` there would give a
        machine that behaves identically and reports a rotor angle
        nobody would recognise.
        """
        voltage, power = complex(voltage), complex(power)
        if voltage == 0:
            raise ValueError("a machine cannot be initialised at zero voltage")
        current = np.conj(power / voltage)
        rotor_axis = self.xdp if self.order == 2 else self.xq
        delta = cmath.phase(voltage + complex(self.ra, rotor_axis) * current)

        v_d, v_q = to_dq(voltage.real, voltage.imag, delta)
        i_d, i_q = to_dq(current.real, current.imag, delta)

        e_dp = v_d + self.ra * i_d - self.xqp * i_q
        e_qp = v_q + self.ra * i_q + self.xdp * i_d
        e_dpp = v_d + self.ra * i_d - self.xqpp * i_q
        e_qpp = v_q + self.ra * i_q + self.xdpp * i_d

        self.x0 = np.zeros(self.order)
        self.x0[0], self.x0[1] = delta, 1.0
        if self.order == 2:
            self.e_const = (
                v_d + self.ra * i_d - self.xdd * i_q,
                v_q + self.ra * i_q + self.xdd * i_d,
            )
        if self.order >= 4:
            self.x0[2], self.x0[3] = e_qp, e_dp
        if self.order == 6:
            self.x0[4], self.x0[5] = e_qpp, e_dpp

        field = e_qp + (self.xd - self.xdp) * i_d
        mechanical = v_d * i_d + v_q * i_q + self.ra * (i_d * i_d + i_q * i_q)
        return field, mechanical


# ==============================================================================
# excitation and governing
# ==============================================================================
def _non_windup(value, rate, low, high):
    """A limiter that stops the state at the bound instead of letting it
    wind past and have to come back -- which is the difference between a
    controller that recovers from a fault and one that sulks."""
    if value >= high and rate > 0.0:
        return 0.0
    if value <= low and rate < 0.0:
        return 0.0
    return rate


class Exciter(Block):
    """IEEE type 1 excitation system: the AVR and the exciter it drives.

        Tr dVm/dt  = Vt - Vm
        Ta dVr/dt  = Ka (Vref + Vs - Vm - Rf - (Kf/Tf) Efd) - Vr
        Te dEfd/dt = Vr - (Ke + Se(Efd)) Efd
        Tf dRf/dt  = (Kf/Tf) Efd - Rf

    `Vr` is limited without windup, which is what makes the ceiling
    behave: an exciter that has been pinned at its limit through a fault
    has to come off it the instant the error changes sign.

    `Se` is the exciter's own saturation, `A exp(B Efd)`, and defaults to
    none. `Vs` is the input a power system stabilizer would drive; there
    is no PSS block here because a PSS is a washout and two lead-lags,
    which is `blocksim.continuous.TransferFunction` and needs no new class.

    `Efd` is a state, so this block has no direct feedthrough and cannot
    be part of an algebraic loop.

    Inputs  : Vt [pu], Vref [pu], Vs [pu]
    Outputs : Efd [pu]
    States  : Vm, Vr, Efd, Rf
    """

    def __init__(
        self,
        ka=200.0,
        ta=0.02,
        ke=1.0,
        te=0.5,
        kf=0.03,
        tf=1.0,
        tr=0.02,
        vr_min=-5.0,
        vr_max=5.0,
        saturation=(0.0, 0.0),
        name=None,
    ):
        for label, value in (("Ta", ta), ("Te", te), ("Tf", tf), ("Tr", tr)):
            if float(value) <= 0.0:
                raise ValueError(
                    f"{label} must be positive; a time constant of zero makes "
                    f"that path algebraic, which this block does not model"
                )
        self.ka, self.ta = float(ka), float(ta)
        self.ke, self.te = float(ke), float(te)
        self.kf, self.tf = float(kf), float(tf)
        self.tr = float(tr)
        self.vr_min, self.vr_max = float(vr_min), float(vr_max)
        self.sat_a, self.sat_b = (float(v) for v in saturation)
        super().__init__(
            name=name,
            inputs=[("Vt", "pu"), ("Vref", "pu"), ("Vs", "pu")],
            outputs=[("Efd", "pu")],
            states=[("Vm", "pu"), ("Vr", "pu"), ("Efd", "pu"), ("Rf", "pu")],
        )

    def saturation_of(self, field):
        return self.sat_a * math.exp(self.sat_b * float(field))

    def output(self, t, x):
        return np.array([float(x[2])])

    def derivative(self, t, x, u):
        measured, regulator, field, feedback = (float(v) for v in x)
        terminal, reference, stabiliser = (float(v) for v in u[:3])

        # the rate feedback is a washout -- `(Kf/Tf) Efd - Rf` goes to zero
        # at any steady state, so it damps the exciter without biasing it
        error = (
            reference + stabiliser - measured - (self.kf / self.tf * field - feedback)
        )
        d_regulator = (self.ka * error - regulator) / self.ta
        return np.array(
            [
                (terminal - measured) / self.tr,
                _non_windup(regulator, d_regulator, self.vr_min, self.vr_max),
                (regulator - (self.ke + self.saturation_of(field)) * field) / self.te,
                (self.kf / self.tf * field - feedback) / self.tf,
            ]
        )

    def initialise(self, field, terminal):
        """Set `x0` to hold `field` at terminal voltage `terminal`, and
        return the `Vref` that does it."""
        field = float(field)
        regulator = (self.ke + self.saturation_of(field)) * field
        if not self.vr_min <= regulator <= self.vr_max:
            raise ValueError(
                f"holding Efd = {field:.4f} needs Vr = {regulator:.4f}, outside "
                f"the limits [{self.vr_min}, {self.vr_max}]: this exciter cannot "
                f"start at this operating point"
            )
        self.x0 = np.array(
            [float(terminal), regulator, field, self.kf / self.tf * field]
        )
        return float(terminal) + regulator / self.ka


class Governor(Block):
    """A steam turbine and its speed governor, in the TGOV1 form.

        T1 dx1/dt = Pref - (omega - 1)/R - x1        (x1 limited, no windup)
        T3 dx2/dt = (1 - T2/T3) x1 - x2
        Pm = x2 + (T2/T3) x1 - Dt (omega - 1)

    `R` is droop -- the per-unit speed change that moves the valve from
    shut to fully open -- and is the reason two generators on the same
    system share a load change instead of fighting over it. `T2/T3` is the
    reheater lead, which is why a steam unit's power overshoots before it
    settles.

    `Dt` is turbine damping and is usually zero; when it is, the output is
    a pure state and this block breaks algebraic loops.

    Inputs  : omega [pu], Pref [pu]
    Outputs : Pm [pu]
    States  : valve, reheat
    """

    def __init__(
        self,
        r=0.05,
        t1=0.5,
        t2=3.0,
        t3=10.0,
        dt=0.0,
        v_min=0.0,
        v_max=1.0,
        name=None,
    ):
        if float(r) <= 0.0:
            raise ValueError("droop must be positive; zero droop is isochronous")
        for label, value in (("T1", t1), ("T3", t3)):
            if float(value) <= 0.0:
                raise ValueError(f"{label} must be positive")
        self.r = float(r)
        self.t1, self.t2, self.t3 = float(t1), float(t2), float(t3)
        self.dt = float(dt)
        self.v_min, self.v_max = float(v_min), float(v_max)
        super().__init__(
            name=name,
            inputs=[("omega", "pu"), ("Pref", "pu")],
            outputs=[("Pm", "pu")],
            states=[("valve", "pu"), ("reheat", "pu")],
        )

    @property
    def has_direct_feedthrough(self):
        return self.dt != 0.0

    def output(self, t, x, u):
        # `u` is read even when Dt is zero, and then multiplied by zero.
        # That is why the block can claim not to have feedthrough: a value
        # that is not ready yet reads as the engine's zero, and zero times
        # nothing is still nothing.
        return np.array(
            [
                float(x[1])
                + self.t2 / self.t3 * float(x[0])
                - self.dt * (float(u[0]) - 1.0)
            ]
        )

    def output_pattern(self):
        return (
            np.array([[self.t2 / self.t3 != 0.0, True]]),
            np.array([[self.dt != 0.0, False]]),
        )

    def derivative(self, t, x, u):
        valve, reheat = float(x[0]), float(x[1])
        speed, reference = float(u[0]), float(u[1])
        d_valve = (reference - (speed - 1.0) / self.r - valve) / self.t1
        return np.array(
            [
                _non_windup(valve, d_valve, self.v_min, self.v_max),
                ((1.0 - self.t2 / self.t3) * valve - reheat) / self.t3,
            ]
        )

    def initialise(self, mechanical):
        """Set `x0` to deliver `mechanical` at synchronous speed, and
        return the `Pref` that holds it."""
        mechanical = float(mechanical)
        if not self.v_min <= mechanical <= self.v_max:
            raise ValueError(
                f"a valve position of {mechanical:.4f} is outside "
                f"[{self.v_min}, {self.v_max}]"
            )
        self.x0 = np.array([mechanical, (1.0 - self.t2 / self.t3) * mechanical])
        return mechanical


# ==============================================================================
# loads
# ==============================================================================
class ZIPLoad(Block):
    """A load that is part constant impedance, part current, part power.

        P = P0 (az (V/V0)^2 + ai (V/V0) + ap)

    and the same for Q. The three fractions must sum to one, because they
    are a decomposition of the same load and not three loads.

    Which fraction a load really is matters more than almost any other
    load parameter in a voltage-stability study: constant impedance helps
    a sagging network by drawing less, constant power does not help at
    all, and the difference decides whether a voltage collapse happens.

    A pure constant-impedance load does not need this block -- put it in
    the network with `Grid.shunt()`, where it costs one entry in a matrix
    that was going to be factorised anyway. This block exists for the
    other two terms, and both of them make the load simultaneous with the
    network: constant power especially, since `I = (S/V)*` is genuinely
    nonlinear in the voltage. blocksim solves that loop; it is a real one.

    Inputs  : V_re, V_im [pu]
    Outputs : I_re, I_im [pu] (injection, so negative for a load)
    """

    def __init__(
        self,
        p=0.0,
        q=0.0,
        v0=1.0,
        zip_p=(0.0, 0.0, 1.0),
        zip_q=None,
        name=None,
    ):
        self.p0, self.q0, self.v0 = float(p), float(q), float(v0)
        self.zip_p = tuple(float(v) for v in zip_p)
        self.zip_q = self.zip_p if zip_q is None else tuple(float(v) for v in zip_q)
        for label, shares in (("zip_p", self.zip_p), ("zip_q", self.zip_q)):
            if len(shares) != 3:
                raise ValueError(f"{label} needs three fractions (Z, I, P)")
            if abs(sum(shares) - 1.0) > 1e-9:
                raise ValueError(
                    f"{label} sums to {sum(shares):.6f}; the three fractions "
                    f"split one load and must sum to one"
                )
        super().__init__(
            name=name,
            inputs=[("V_re", "pu"), ("V_im", "pu")],
            outputs=[("I_re", "pu"), ("I_im", "pu")],
        )

    def demand(self, magnitude):
        """(P, Q) drawn at a terminal voltage magnitude."""
        ratio = magnitude / self.v0

        def shares(base, zip_shares):
            z, i, p = zip_shares
            return base * (z * ratio * ratio + i * ratio + p)

        return shares(self.p0, self.zip_p), shares(self.q0, self.zip_q)

    def output(self, t, u):
        voltage = complex(float(u[0]), float(u[1]))
        magnitude = abs(voltage)
        if magnitude <= 0.0:
            return np.zeros(2)
        active, reactive = self.demand(magnitude)
        injection = -np.conj(complex(active, reactive) / voltage)
        return np.array([injection.real, injection.imag])
