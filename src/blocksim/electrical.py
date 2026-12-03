"""
Electrical networks, power electronics and electric machines.

A circuit is acausal -- a resistor does not know whether it is being told
a voltage and asked for a current or the other way round -- and blocksim
is causal. `Circuit` resolves that inside one block: you hand it a
netlist, it assembles the modified nodal analysis (MNA) equations, and it
solves the acausal part once, at construction, into an ordinary
state-space. The block that comes out has plain input ports (source
values, switch gates) and plain output ports (probed voltages and
currents), so it wires into a diagram like any other.

How the acausal part is eliminated
----------------------------------
MNA gives a descriptor system

    C xdot + G x = B u

where `x` holds the non-ground node voltages plus one current per
inductor and voltage source. `C` is nearly always singular -- a node with
no capacitance contributes an all-zero row, and so does every voltage
source -- which makes this a DAE rather than an ODE, and is why a
mass-matrix formulation alone will not do.

The reduction is a singular value decomposition of `C`. With `C = U S Vt`
and `z = Vt x`, multiplying through by `U'` splits the system exactly:
the first `r = rank(C)` rows carry every derivative, the rest are purely
algebraic in `z2` and are solved and substituted away. What is left is
`A, B, C, D` in `z1` -- a genuine state-space, which linearizes,
sparsifies, fuses and integrates like anything else in the library. The
condition for this to work is that the algebraic block of the
transformed `G` is invertible, which is exactly the statement that the
circuit is index-1; a capacitor loop or an inductor cutset is not, and
`SingularCircuitError` says so.

Switches and diodes
-------------------
An ideal switch here is a resistor that toggles between `r_on` and
`r_off`. That keeps `C` -- and therefore the state vector, the SVD and
the whole basis -- *independent of switch position*: only `G` changes.
So each topology is a cheap re-reduction, cached by its switch pattern,
and the states carry across a switching instant without any transfer
map. Diodes are switches whose position is decided by a complementarity
iteration at each evaluation: conduct while the voltage across wants to
be positive, block while the current through wants to be negative.

Machines
--------
`DCMachine`, `PMSM` and `InductionMachine` are written directly as
causal blocks in their own natural coordinates (armature/field, or dq0),
because that is how machine models are actually stated -- there is no
network to eliminate. `ClarkePark` and `InverseClarkePark` move between
three-phase and dq0.

Nothing here needs an optional dependency.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ._logging import get_logger
from .core import Block

__all__ = [
    "Battery",
    "Circuit",
    "ClarkePark",
    "DCMachine",
    "InductionMachine",
    "InverseClarkePark",
    "Netlist",
    "PMSM",
    "SingularCircuitError",
]

log = get_logger("blocks")

GROUND = "gnd"
#: node names that mean "the reference node"
GROUND_ALIASES = frozenset({GROUND, "0", "ground", "GND", 0})


class SingularCircuitError(RuntimeError):
    """The netlist is not a solvable index-1 circuit.

    Either the algebraic part has no unique solution -- a voltage source
    loop, a floating subnetwork with no path to ground -- or it is
    index-2, which a capacitor loop or an inductor cutset produces.
    """


# ==============================================================================
# netlist
# ==============================================================================
@dataclass
class _Element:
    kind: str
    name: str
    p: str
    n: str
    value: float = 0.0
    driver: Optional[str] = None  # input port name, when driven
    r_on: float = 1e-3
    r_off: float = 1e6
    x0: float = 0.0


class Netlist:
    """A circuit, written down before it is solved.

    Nodes are named by strings; `"gnd"`, `"0"` and `"ground"` all mean
    the reference node. Every element takes its two nodes in the order
    (positive, negative), which fixes the sign of both its voltage and
    its current: current is positive flowing from `p` to `n` *through*
    the element.

    Sources take either a number or `input="name"`, which turns into an
    input port on the finished block. Ports appear in the order their
    names are first mentioned.

        net = Netlist()
        net.voltage_source("in", "gnd", input="vin")
        net.switch("in", "sw", gate="q")
        net.diode("gnd", "sw")
        net.inductor("sw", "out", 220e-6)
        net.capacitor("out", "gnd", 100e-6)
        net.resistor("out", "gnd", 10.0)
        net.probe_voltage("out")
        net.probe_current("L1")
    """

    def __init__(self):
        self.elements: list[_Element] = []
        self.inputs: list[str] = []
        self.probes: list[tuple] = []  # ("v", p, n, label) | ("i", element, label)
        self._counts: dict[str, int] = {}

    # ---- helpers -----------------------------------------------------------
    def _auto(self, prefix):
        self._counts[prefix] = self._counts.get(prefix, 0) + 1
        return f"{prefix}{self._counts[prefix]}"

    def _port(self, name):
        if name not in self.inputs:
            self.inputs.append(name)
        return name

    def _add(self, element):
        if any(e.name == element.name for e in self.elements):
            raise ValueError(f"duplicate element name {element.name!r}")
        self.elements.append(element)
        return element.name

    # ---- passive -----------------------------------------------------------
    def resistor(self, p, n, R, name=None):
        """Ohms. Zero or negative resistance is refused; use a switch's
        `r_on` for a near-short."""
        if R <= 0.0:
            raise ValueError(f"resistance must be positive, got {R}")
        return self._add(_Element("R", name or self._auto("R"), p, n, float(R)))

    def capacitor(self, p, n, C, v0=0.0, name=None):
        """Farads. `v0` is the initial voltage across, p relative to n."""
        if C <= 0.0:
            raise ValueError(f"capacitance must be positive, got {C}")
        return self._add(
            _Element("C", name or self._auto("C"), p, n, float(C), x0=float(v0))
        )

    def inductor(self, p, n, L, i0=0.0, name=None):
        """Henries. `i0` is the initial current, flowing p to n."""
        if L <= 0.0:
            raise ValueError(f"inductance must be positive, got {L}")
        return self._add(
            _Element("L", name or self._auto("L"), p, n, float(L), x0=float(i0))
        )

    # ---- sources -----------------------------------------------------------
    def voltage_source(self, p, n, value=0.0, input=None, name=None):
        """Holds v(p) - v(n). Ideal: no series resistance."""
        driver = self._port(input) if input is not None else None
        return self._add(
            _Element("V", name or self._auto("V"), p, n, float(value), driver=driver)
        )

    def current_source(self, p, n, value=0.0, input=None, name=None):
        """Delivers `value` amperes *into* node p and out of node n."""
        driver = self._port(input) if input is not None else None
        return self._add(
            _Element("I", name or self._auto("I"), p, n, float(value), driver=driver)
        )

    # ---- switching ---------------------------------------------------------
    def switch(self, p, n, gate, r_on=1e-3, r_off=1e6, name=None):
        """A resistor that toggles on the input port `gate` (> 0.5 is on).

        Finite `r_on`/`r_off` rather than a true short and open: it keeps
        the circuit index-1 in both positions and keeps the state vector
        the same across a switching instant.
        """
        return self._add(
            _Element(
                "S",
                name or self._auto("S"),
                p,
                n,
                driver=self._port(gate),
                r_on=float(r_on),
                r_off=float(r_off),
            )
        )

    def diode(self, p, n, r_on=1e-3, r_off=1e6, name=None):
        """Conducts p to n. Position decided per evaluation, not gated."""
        return self._add(
            _Element(
                "D",
                name or self._auto("D"),
                p,
                n,
                r_on=float(r_on),
                r_off=float(r_off),
            )
        )

    # ---- probes ------------------------------------------------------------
    def probe_voltage(self, p, n=GROUND, label=None):
        """An output port carrying v(p) - v(n)."""
        self.probes.append(("v", p, n, label or f"v({p})"))
        return self

    def probe_current(self, element, label=None):
        """An output port carrying the current through a named element,
        positive from its p node to its n node.

        Capacitor currents are not probeable: they are `C dv/dt`, which
        is not a function of the state alone. Probe the voltage and
        differentiate, or probe what feeds the node.
        """
        match = [e for e in self.elements if e.name == element]
        if not match:
            raise ValueError(f"no element named {element!r}")
        if match[0].kind == "C":
            raise ValueError(
                f"{element} is a capacitor; its current is C dv/dt, not a "
                f"function of the state. Probe its voltage instead."
            )
        self.probes.append(("i", element, None, label or f"i({element})"))
        return self


# ==============================================================================
# MNA assembly and the index-1 reduction
# ==============================================================================
def _is_ground(node):
    return node in GROUND_ALIASES


class _Assembly:
    """Index maps and the constant parts of the MNA stamps."""

    def __init__(self, netlist):
        self.netlist = netlist
        nodes = []
        for element in netlist.elements:
            for node in (element.p, element.n):
                if not _is_ground(node) and node not in nodes:
                    nodes.append(node)
        self.nodes = nodes
        self.node_index = {name: i for i, name in enumerate(nodes)}

        # one extra unknown per inductor and per voltage source
        self.branch_index = {}
        size = len(nodes)
        for element in netlist.elements:
            if element.kind in ("L", "V"):
                self.branch_index[element.name] = size
                size += 1
        self.size = size
        if size == 0:
            raise SingularCircuitError("the netlist has no unknowns")

        #: u is [driven inputs..., 1.0] -- the trailing one carries every
        #: constant source, so the affine part rides through the same
        #: reduction as the driven part
        self.n_inputs = len(netlist.inputs)
        self.input_index = {name: i for i, name in enumerate(netlist.inputs)}

        self.capacitance = self._stamp_capacitance()

    # ---- stamps ------------------------------------------------------------
    def _pairs(self, element):
        """(row/col index, sign) for each non-ground terminal."""
        out = []
        for node, sign in ((element.p, 1.0), (element.n, -1.0)):
            if not _is_ground(node):
                out.append((self.node_index[node], sign))
        return out

    def _stamp_capacitance(self):
        """C, which does not depend on switch positions at all -- which is
        what lets every topology share one state vector."""
        C = np.zeros((self.size, self.size))
        for element in self.netlist.elements:
            if element.kind == "C":
                for i, si in self._pairs(element):
                    for j, sj in self._pairs(element):
                        C[i, j] += element.value * si * sj
            elif element.kind == "L":
                k = self.branch_index[element.name]
                C[k, k] -= element.value
        return C

    def conductance(self, closed):
        """G and B for one switch pattern.

        `closed` maps a switch or diode name to True (conducting) or
        False. Everything else in the circuit is fixed.
        """
        G = np.zeros((self.size, self.size))
        B = np.zeros((self.size, self.n_inputs + 1))
        const = self.n_inputs  # the column pinned to 1.0

        for element in self.netlist.elements:
            terminals = self._pairs(element)

            if element.kind == "R" or element.kind in ("S", "D"):
                if element.kind == "R":
                    g = 1.0 / element.value
                else:
                    on = closed.get(element.name, False)
                    g = 1.0 / (element.r_on if on else element.r_off)
                for i, si in terminals:
                    for j, sj in terminals:
                        G[i, j] += g * si * sj

            elif element.kind == "L":
                k = self.branch_index[element.name]
                for i, si in terminals:
                    G[i, k] += si  # the current leaves p and enters n
                    G[k, i] += si  # v_p - v_n - L di/dt = 0

            elif element.kind == "V":
                k = self.branch_index[element.name]
                for i, si in terminals:
                    G[i, k] += si
                    G[k, i] += si
                column = (
                    self.input_index[element.driver]
                    if element.driver is not None
                    else const
                )
                B[k, column] += 1.0 if element.driver is not None else element.value

            elif element.kind == "I":
                column = (
                    self.input_index[element.driver]
                    if element.driver is not None
                    else const
                )
                scale = 1.0 if element.driver is not None else element.value
                for i, si in terminals:
                    # delivered INTO p: it has to leave through the network
                    B[i, column] += scale * si

        return G, B

    def probe_matrix(self, closed):
        """P with y = P x, for the netlist's probes under this pattern."""
        P = np.zeros((len(self.netlist.probes), self.size))
        by_name = {e.name: e for e in self.netlist.elements}
        for row, probe in enumerate(self.netlist.probes):
            if probe[0] == "v":
                _, p, n, _ = probe
                for node, sign in ((p, 1.0), (n, -1.0)):
                    if not _is_ground(node):
                        if node not in self.node_index:
                            raise ValueError(f"probe names unknown node {node!r}")
                        P[row, self.node_index[node]] += sign
            else:
                element = by_name[probe[1]]
                if element.kind in ("L", "V"):
                    P[row, self.branch_index[element.name]] = 1.0
                else:  # a resistor, switch or diode: i = g (v_p - v_n)
                    if element.kind == "R":
                        g = 1.0 / element.value
                    else:
                        on = closed.get(element.name, False)
                        g = 1.0 / (element.r_on if on else element.r_off)
                    for i, sign in self._pairs(element):
                        P[row, i] += g * sign
        return P


@dataclass
class _Topology:
    """One switch pattern, reduced to a state-space plus the map back to
    the full MNA unknowns (needed to decide what a diode should do)."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    x_from_z: np.ndarray  # x = x_from_z z1 + x_from_u u
    x_from_u: np.ndarray


def _reduce(G, B, P, basis, tol):
    """Eliminate the algebraic part of `C xdot + G x = B u`.

    `basis` is the SVD of C, taken once by `Circuit` -- C does not depend
    on switch position, so every topology is reduced in the same
    coordinates and shares the same state vector.
    """
    U, Vt, sigma = basis
    r = sigma.size
    Gt = U.T @ G @ Vt.T
    Bt = U.T @ B
    V = Vt.T

    G11, G12 = Gt[:r, :r], Gt[:r, r:]
    G21, G22 = Gt[r:, :r], Gt[r:, r:]
    B1, B2 = Bt[:r], Bt[r:]
    V1, V2 = V[:, :r], V[:, r:]

    if G22.size:
        if np.linalg.matrix_rank(G22, tol=tol) < G22.shape[0]:
            raise SingularCircuitError(
                "the algebraic part of the circuit has no unique solution. "
                "A loop of voltage sources, a subnetwork with no path to "
                "ground, or a capacitor loop / inductor cutset (index 2) "
                "will do this."
            )
        solve22 = np.linalg.solve(G22, np.hstack([G21, B2]))
        z2_from_z1, z2_from_u = solve22[:, :r], solve22[:, r:]
    else:
        z2_from_z1 = np.zeros((0, r))
        z2_from_u = np.zeros((0, B.shape[1]))

    inv_sigma = np.diag(1.0 / sigma)
    A = -inv_sigma @ (G11 - G12 @ z2_from_z1)
    Bs = inv_sigma @ (B1 - G12 @ z2_from_u)

    x_from_z = V1 - V2 @ z2_from_z1
    x_from_u = V2 @ z2_from_u
    return _Topology(A, Bs, P @ x_from_z, P @ x_from_u, x_from_z, x_from_u)


# ==============================================================================
# the block
# ==============================================================================
class Circuit(Block):
    """A netlist as a blocksim block.
    
    Inputs are the netlist's named source values and switch gates, in
    first-mention order; outputs are its probes, in declaration order.
    States are the reduced coordinates of the capacitor voltages and
    inductor currents -- `capacitor_voltage()` and `inductor_current()`
    read the physical quantities back out.
    
    Parameters
    ----------
    netlist
        the circuit
    diode_iterations
        how many times the conducting set may be revised
        per evaluation before the block gives up and keeps the last one
    tol
        rank tolerance for the SVD and for the index-1 test
    """

    def __init__(self, netlist, diode_iterations=20, tol=1e-9, name=None):
        self.netlist = netlist
        self.assembly = _Assembly(netlist)
        self.tol = float(tol)
        self.diode_iterations = int(diode_iterations)

        # the SVD of C is taken once: C never depends on switch position,
        # so every topology shares this basis and therefore this state
        U, sigma, Vt = np.linalg.svd(self.assembly.capacitance)
        cutoff = max(tol * (sigma[0] if sigma.size else 1.0), 1e-300)
        rank = int(np.sum(sigma > cutoff))
        if rank == 0:
            raise SingularCircuitError(
                "the circuit stores no energy: no capacitor or inductor, so "
                "there is nothing to integrate. Solve it algebraically."
            )
        self._basis = (U, Vt, sigma[:rank])
        self._rank = rank

        self.switches = [e for e in netlist.elements if e.kind == "S"]
        self.diodes = [e for e in netlist.elements if e.kind == "D"]
        self._cache: dict[tuple, _Topology] = {}
        #: last accepted conducting set, the starting guess for the next
        self._diode_state = tuple(False for _ in self.diodes)

        super().__init__(
            num_inputs=self.assembly.n_inputs,
            num_outputs=len(netlist.probes),
            num_states=rank,
            name=name,
            inputs=[(port, None) for port in netlist.inputs],
            outputs=[(probe[3], None) for probe in netlist.probes],
            states=[(f"z{i}", None) for i in range(rank)],
        )
        # reduce one topology now: a voltage-source loop or an index-2
        # circuit is a property of the netlist, and should be reported
        # when the netlist is handed over rather than mid-run
        self._topology(tuple(False for _ in self._pattern_names()))
        self.x0 = self._consistent_initial_state()

    # ---- topologies --------------------------------------------------------
    def _topology(self, pattern):
        """The reduced state-space for one (switch, diode) pattern."""
        cached = self._cache.get(pattern)
        if cached is not None:
            return cached

        closed = dict(zip(self._pattern_names(), pattern))
        G, B = self.assembly.conductance(closed)
        P = self.assembly.probe_matrix(closed)
        topology = _reduce(G, B, P, self._basis, self.tol)
        self._cache[pattern] = topology
        return topology

    def _pattern_names(self):
        return [e.name for e in self.switches] + [e.name for e in self.diodes]

    def _switch_pattern(self, u):
        return tuple(
            bool(u[self.assembly.input_index[e.driver]] > 0.5) for e in self.switches
        )

    def _augment(self, u):
        """u with the constant-source column pinned to 1."""
        values = np.zeros(self.assembly.n_inputs + 1)
        if self.assembly.n_inputs and u is not None:
            values[: self.assembly.n_inputs] = np.asarray(u, dtype=float)
        values[-1] = 1.0
        return values

    def _settle_diodes(self, z, u_aug, switch_pattern):
        """Pick the conducting set. A diode wants to conduct when the
        voltage across it is positive and to block when the current
        through it would be negative; iterate until both agree."""
        state = list(self._diode_state)
        if not self.diodes:
            return switch_pattern + tuple(state), self._topology(
                switch_pattern + tuple(state)
            )

        pattern = switch_pattern + tuple(state)
        topology = self._topology(pattern)
        for _ in range(self.diode_iterations):
            x = topology.x_from_z @ z + topology.x_from_u @ u_aug
            changed = False
            for k, diode in enumerate(self.diodes):
                across = self._across(x, diode)
                through = across / (diode.r_on if state[k] else diode.r_off)
                if not state[k] and across > 0.0:
                    state[k] = True
                    changed = True
                elif state[k] and through < 0.0:
                    state[k] = False
                    changed = True
            if not changed:
                break
            pattern = switch_pattern + tuple(state)
            topology = self._topology(pattern)

        self._diode_state = tuple(state)
        return pattern, topology

    def _across(self, x, element):
        value = 0.0
        for node, sign in ((element.p, 1.0), (element.n, -1.0)):
            if not _is_ground(node):
                value += sign * x[self.assembly.node_index[node]]
        return value

    def _resolve(self, x, u):
        u_aug = self._augment(u)
        pattern = self._switch_pattern(u)
        _, topology = self._settle_diodes(x, u_aug, pattern)
        return topology, u_aug

    # ---- block interface ---------------------------------------------------
    def derivative(self, t, x, u):
        topology, u_aug = self._resolve(x, u)
        return topology.A @ x + topology.B @ u_aug

    def output(self, t, x, u):
        topology, u_aug = self._resolve(x, u)
        return topology.C @ x + topology.D @ u_aug

    # ---- reading the physics back out --------------------------------------
    def unknowns(self, x, u=None):
        """The full MNA vector: node voltages then branch currents."""
        topology, u_aug = self._resolve(np.asarray(x, dtype=float), u)
        return topology.x_from_z @ x + topology.x_from_u @ u_aug

    def node_voltage(self, node, x, u=None):
        if _is_ground(node):
            return 0.0
        return float(self.unknowns(x, u)[self.assembly.node_index[node]])

    def capacitor_voltage(self, element, x, u=None):
        """Voltage across a capacitor, p relative to n."""
        match = {e.name: e for e in self.netlist.elements}[element]
        if match.kind != "C":
            raise ValueError(f"{element} is not a capacitor")
        return float(self._across(self.unknowns(x, u), match))

    def inductor_current(self, element, x, u=None):
        """Current through an inductor, flowing p to n."""
        return float(self.unknowns(x, u)[self.assembly.branch_index[element]])

    def state_space(self, closed=None):
        """(A, B, C, D) for one switch pattern, for handing to `analysis`.

        `closed` names the conducting switches and diodes; everything
        unnamed is open. The `B` and `D` columns are the netlist's inputs
        followed by one extra column carrying the constant sources.
        """
        names = self._pattern_names()
        chosen = set(closed or ())
        pattern = tuple(name in chosen for name in names)
        topology = self._topology(pattern)
        return topology.A, topology.B, topology.C, topology.D

    # ---- initial conditions ------------------------------------------------
    def _consistent_initial_state(self):
        """Least-squares x0 meeting the declared capacitor voltages and
        inductor currents *and* the circuit's own algebraic equations,
        then projected onto the state basis.

        Driven inputs are taken as zero here; constant sources are not,
        so a circuit sitting on a fixed supply starts consistent with it.
        """
        G, B = self.assembly.conductance({})
        U, Vt, _ = self._basis
        rows, targets = [], []

        for element in self.netlist.elements:
            if element.kind == "C":
                row = np.zeros(self.assembly.size)
                for i, sign in self.assembly._pairs(element):
                    row[i] = sign
                rows.append(row)
                targets.append(element.x0)
            elif element.kind == "L":
                row = np.zeros(self.assembly.size)
                row[self.assembly.branch_index[element.name]] = 1.0
                rows.append(row)
                targets.append(element.x0)

        algebraic = (U.T @ G)[self._rank :]
        rhs = (U.T @ B)[self._rank :] @ self._augment(None)
        if algebraic.size:
            rows.append(algebraic)
            targets.append(rhs)

        if not rows:
            return np.zeros(self._rank)
        stacked = np.vstack([np.atleast_2d(r) for r in rows])
        wanted = np.concatenate([np.atleast_1d(t) for t in targets])
        x0, *_ = np.linalg.lstsq(stacked, wanted, rcond=None)
        return Vt[: self._rank] @ x0

    def __repr__(self):
        return (
            f"<Circuit {self.name}: {len(self.netlist.elements)} elements, "
            f"{len(self.assembly.nodes)} nodes, {self.num_states} states, "
            f"{len(self.switches)} switch(es), {len(self.diodes)} diode(s)>"
        )


# ==============================================================================
# reference frames
# ==============================================================================
def _park(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])


class ClarkePark(Block):
    """Three-phase abc to dq0, amplitude-invariant.

    Inputs  : [a, b, c, theta] (theta in electrical radians)
    Outputs : [d, q, 0]

    Amplitude-invariant means a balanced set of peak `A` maps to a dq
    vector of magnitude `A`, so a phase voltage and its d-axis component
    are directly comparable. The power-invariant scaling (sqrt(2/3))
    differs by a constant if you need it.
    """

    def __init__(self, name=None):
        super().__init__(
            num_inputs=4,
            num_outputs=3,
            name=name,
            inputs=[("a", None), ("b", None), ("c", None), ("theta", "rad")],
            outputs=[("d", None), ("q", None), ("zero", None)],
        )

    def output(self, t, u):
        a, b, c, theta = u
        alpha = (2.0 * a - b - c) / 3.0
        beta = (b - c) / np.sqrt(3.0)
        d, q = _park(theta) @ np.array([alpha, beta])
        return np.array([d, q, (a + b + c) / 3.0])


class InverseClarkePark(Block):
    """dq0 back to abc, the exact inverse of `ClarkePark`.

    Inputs  : [d, q, 0, theta]
    Outputs : [a, b, c]
    """

    def __init__(self, name=None):
        super().__init__(
            num_inputs=4,
            num_outputs=3,
            name=name,
            inputs=[("d", None), ("q", None), ("zero", None), ("theta", "rad")],
            outputs=[("a", None), ("b", None), ("c", None)],
        )

    def output(self, t, u):
        d, q, zero, theta = u
        alpha, beta = _park(theta).T @ np.array([d, q])
        return np.array(
            [
                alpha + zero,
                -0.5 * alpha + np.sqrt(3.0) / 2.0 * beta + zero,
                -0.5 * alpha - np.sqrt(3.0) / 2.0 * beta + zero,
            ]
        )


# ==============================================================================
# machines
# ==============================================================================
class DCMachine(Block):
    """Separately excited DC machine, armature and field.

    States  : [i_a, i_f, omega]
    Inputs  : [v_a, v_f, load torque]
    Outputs : [i_a, i_f, omega, electromagnetic torque, back EMF]

    Flux is `Laf i_f`, so back EMF is `Laf i_f omega` and torque is
    `Laf i_f i_a` -- the same coefficient in both, which is what makes
    the machine conservative. A permanent-magnet machine is this with
    `i_f` held at 1 and `Laf` read as the torque constant.
    """

    def __init__(
        self,
        Ra=1.0,
        La=0.01,
        Rf=100.0,
        Lf=10.0,
        Laf=0.5,
        inertia=0.01,
        damping=0.001,
        x0=None,
        name=None,
    ):
        self.Ra, self.La = float(Ra), float(La)
        self.Rf, self.Lf = float(Rf), float(Lf)
        self.Laf = float(Laf)
        self.inertia, self.damping = float(inertia), float(damping)
        super().__init__(
            num_inputs=3,
            num_outputs=5,
            num_states=3,
            name=name,
            inputs=[("va", "V"), ("vf", "V"), ("tau_load", "N*m")],
            outputs=[
                ("ia", "A"),
                ("if", "A"),
                ("omega", "rad/s"),
                ("torque", "N*m"),
                ("emf", "V"),
            ],
            states=[("ia", "A"), ("if", "A"), ("omega", "rad/s")],
        )
        self.x0 = np.zeros(3) if x0 is None else np.asarray(x0, dtype=float)

    def derivative(self, t, x, u):
        ia, i_f, omega = x
        va, vf, load = u
        emf = self.Laf * i_f * omega
        torque = self.Laf * i_f * ia
        return np.array(
            [
                (va - self.Ra * ia - emf) / self.La,
                (vf - self.Rf * i_f) / self.Lf,
                (torque - self.damping * omega - load) / self.inertia,
            ]
        )

    def output(self, t, x):
        ia, i_f, omega = x
        return np.array([ia, i_f, omega, self.Laf * i_f * ia, self.Laf * i_f * omega])


class PMSM(Block):
    """Permanent-magnet synchronous machine in the rotor dq frame.

    States  : [i_d, i_q, omega_mechanical, theta_electrical]
    Inputs  : [v_d, v_q, load torque]
    Outputs : [i_d, i_q, omega_m, theta_e, torque, omega_e]

        L_d di_d/dt = v_d - R i_d + omega_e L_q i_q
        L_q di_q/dt = v_q - R i_q - omega_e (L_d i_d + lambda_m)
        T = 3/2 p (lambda_m i_q + (L_d - L_q) i_d i_q)

    The second term of the torque is reluctance torque, which vanishes
    for a surface-mount machine (`Ld == Lq`) and is the whole point of an
    interior one. Amplitude-invariant dq, matching `ClarkePark`.
    """

    def __init__(
        self,
        R=0.5,
        Ld=5e-3,
        Lq=5e-3,
        flux=0.1,
        poles=4,
        inertia=1e-3,
        damping=1e-4,
        x0=None,
        name=None,
    ):
        if poles % 2:
            raise ValueError(f"poles must be even, got {poles}")
        self.R = float(R)
        self.Ld, self.Lq = float(Ld), float(Lq)
        self.flux = float(flux)
        self.pole_pairs = poles // 2
        self.inertia, self.damping = float(inertia), float(damping)
        super().__init__(
            num_inputs=3,
            num_outputs=6,
            num_states=4,
            name=name,
            inputs=[("vd", "V"), ("vq", "V"), ("tau_load", "N*m")],
            outputs=[
                ("id", "A"),
                ("iq", "A"),
                ("omega_m", "rad/s"),
                ("theta_e", "rad"),
                ("torque", "N*m"),
                ("omega_e", "rad/s"),
            ],
            states=[
                ("id", "A"),
                ("iq", "A"),
                ("omega_m", "rad/s"),
                ("theta_e", "rad"),
            ],
        )
        self.x0 = np.zeros(4) if x0 is None else np.asarray(x0, dtype=float)

    def torque(self, i_d, i_q):
        return (
            1.5 * self.pole_pairs * (self.flux * i_q + (self.Ld - self.Lq) * i_d * i_q)
        )

    def derivative(self, t, x, u):
        i_d, i_q, omega_m, _ = x
        v_d, v_q, load = u
        omega_e = self.pole_pairs * omega_m
        return np.array(
            [
                (v_d - self.R * i_d + omega_e * self.Lq * i_q) / self.Ld,
                (v_q - self.R * i_q - omega_e * (self.Ld * i_d + self.flux)) / self.Lq,
                (self.torque(i_d, i_q) - self.damping * omega_m - load) / self.inertia,
                omega_e,
            ]
        )

    def output(self, t, x):
        i_d, i_q, omega_m, theta_e = x
        return np.array(
            [
                i_d,
                i_q,
                omega_m,
                theta_e,
                self.torque(i_d, i_q),
                self.pole_pairs * omega_m,
            ]
        )


class InductionMachine(Block):
    """Squirrel-cage induction machine in the synchronous dq frame.

    States  : [psi_ds, psi_qs, psi_dr, psi_qr, omega_mechanical]
    Inputs  : [v_ds, v_qs, load torque, synchronous speed omega_s]
    Outputs : [i_ds, i_qs, i_dr, i_qr, omega_m, torque, slip]

    Written in fluxes rather than currents because the flux equations
    stay linear in the states while the current form does not, and
    because the leakage inductances then appear only in the algebraic
    inversion. The stator is driven at `omega_s`; the rotor sees the slip
    speed `omega_s - p omega_m`, which is what makes the machine an
    asynchronous one.
    """

    def __init__(
        self,
        Rs=0.5,
        Rr=0.4,
        Lls=2e-3,
        Llr=2e-3,
        Lm=60e-3,
        poles=4,
        inertia=0.02,
        damping=1e-3,
        x0=None,
        name=None,
    ):
        if poles % 2:
            raise ValueError(f"poles must be even, got {poles}")
        for label, value in (("Lls", Lls), ("Llr", Llr), ("Lm", Lm)):
            if value <= 0.0:
                raise ValueError(
                    f"{label} must be positive, got {value}. Leakage is what "
                    f"keeps Lm^2 below Ls*Lr and the flux/current map "
                    f"invertible."
                )
        self.Rs, self.Rr = float(Rs), float(Rr)
        self.Ls = float(Lls) + float(Lm)
        self.Lr = float(Llr) + float(Lm)
        self.Lm = float(Lm)
        self.pole_pairs = poles // 2
        self.inertia, self.damping = float(inertia), float(damping)

        # [psi_s; psi_r] = M [i_s; i_r], inverted once. With positive
        # leakages Ls*Lr = Lls*Llr + Lm(Lls + Llr) + Lm^2 > Lm^2, so this
        # is guaranteed non-singular.
        self.M = np.array([[self.Ls, self.Lm], [self.Lm, self.Lr]])
        self.M_inv = np.linalg.inv(self.M)

        super().__init__(
            num_inputs=4,
            num_outputs=7,
            num_states=5,
            name=name,
            inputs=[
                ("vds", "V"),
                ("vqs", "V"),
                ("tau_load", "N*m"),
                ("omega_s", "rad/s"),
            ],
            outputs=[
                ("ids", "A"),
                ("iqs", "A"),
                ("idr", "A"),
                ("iqr", "A"),
                ("omega_m", "rad/s"),
                ("torque", "N*m"),
                ("slip", None),
            ],
            states=[
                ("psi_ds", "Wb"),
                ("psi_qs", "Wb"),
                ("psi_dr", "Wb"),
                ("psi_qr", "Wb"),
                ("omega_m", "rad/s"),
            ],
        )
        self.x0 = np.zeros(5) if x0 is None else np.asarray(x0, dtype=float)

    def currents(self, x):
        """(i_ds, i_qs, i_dr, i_qr) from the four fluxes."""
        d = self.M_inv @ np.array([x[0], x[2]])
        q = self.M_inv @ np.array([x[1], x[3]])
        return d[0], q[0], d[1], q[1]

    def torque(self, x):
        ids, iqs, _, _ = self.currents(x)
        return 1.5 * self.pole_pairs * (x[0] * iqs - x[1] * ids)

    def derivative(self, t, x, u):
        psi_ds, psi_qs, psi_dr, psi_qr, omega_m = x
        v_ds, v_qs, load, omega_s = u
        ids, iqs, idr, iqr = self.currents(x)
        omega_slip = omega_s - self.pole_pairs * omega_m
        return np.array(
            [
                v_ds - self.Rs * ids + omega_s * psi_qs,
                v_qs - self.Rs * iqs - omega_s * psi_ds,
                -self.Rr * idr + omega_slip * psi_qr,
                -self.Rr * iqr - omega_slip * psi_dr,
                (self.torque(x) - self.damping * omega_m - load) / self.inertia,
            ]
        )

    def output(self, t, x, u):
        ids, iqs, idr, iqr = self.currents(x)
        omega_s = u[3]
        slip = (omega_s - self.pole_pairs * x[4]) / omega_s if omega_s != 0.0 else 0.0
        return np.array([ids, iqs, idr, iqr, x[4], self.torque(x), slip])


# ==============================================================================
# storage
# ==============================================================================
class Battery(Block):
    """Thevenin-equivalent cell or pack: open-circuit voltage on state of
    charge, a series resistance, and one RC pair for the diffusion tail.

    States  : [state of charge, RC-pair voltage]
    Inputs  : [current drawn, A -- positive discharges]
    Outputs : [terminal voltage, SOC, OCV, power delivered]

    `ocv` is either a number (a flat cell) or a callable taking SOC in
    0..1 -- a `LookupTable1D` fits straight in. The capacity is amp-hours,
    so SOC falls at `i / (3600 Q)`.
    """

    def __init__(
        self,
        capacity_ah=2.5,
        ocv=3.7,
        r_series=0.05,
        r_pair=0.02,
        c_pair=2000.0,
        soc0=1.0,
        series=1,
        parallel=1,
        name=None,
    ):
        if capacity_ah <= 0.0:
            raise ValueError("capacity must be positive")
        self.capacity_as = float(capacity_ah) * 3600.0
        self.ocv_curve = ocv if callable(ocv) else (lambda soc, v=float(ocv): v)
        self.r_series = float(r_series)
        self.r_pair = float(r_pair)
        self.c_pair = float(c_pair)
        self.series = int(series)
        self.parallel = int(parallel)
        super().__init__(
            num_inputs=1,
            num_outputs=4,
            num_states=2,
            name=name,
            inputs=[("current", "A")],
            outputs=[
                ("voltage", "V"),
                ("soc", None),
                ("ocv", "V"),
                ("power", "W"),
            ],
            states=[("soc", None), ("v_rc", "V")],
        )
        self.x0 = np.array([float(soc0), 0.0])

    def _cell_current(self, pack_current):
        return pack_current / self.parallel

    def derivative(self, t, x, u):
        soc, v_rc = x
        cell = self._cell_current(u[0])
        return np.array(
            [
                -cell / self.capacity_as,
                cell / self.c_pair - v_rc / (self.r_pair * self.c_pair),
            ]
        )

    def output(self, t, x, u):
        soc, v_rc = x
        cell = self._cell_current(u[0])
        ocv = float(self.ocv_curve(soc))
        cell_voltage = ocv - self.r_series * cell - v_rc
        terminal = self.series * cell_voltage
        return np.array([terminal, soc, self.series * ocv, terminal * u[0]])
