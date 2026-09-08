"""
The engine: blocks, the graph they form, and how it gets integrated.

Everything else in khimsim is blocks written against what is defined
here. This module is the simulator itself -- how a diagram is described,
what `compile()` works out about it, and what `run()` then does.

The pieces
----------
`Block`     one element. Owns its ports, its continuous states, its
            discrete states, and whichever of `derivative()`, `output()`
            and `update()` make sense for it. Its own docstring covers
            the parameter-adapter convention (declare only the arguments
            you need) and the clocked-block contract.
`System`    the diagram: blocks, connections, and everything `compile()`
            derives from them -- evaluation order, algebraic loops,
            Jacobian sparsity, mass matrices.
`Clock`     when sampled blocks wake. `PeriodicClock`, `ListClock` and
            `DynamicClock` differ only in how they answer "when next".
`Scheduler` cuts the timeline at clock ticks so each region is
            integrated with its sampled inputs genuinely constant.
`Simulator` drives the whole thing and hands back a `SolverResult`.
`SubSystem` a compiled `System` wrapped up as a `Block`, so a diagram
            can be an element of a larger one.

What compile() works out
------------------------
Wiring a diagram states what is connected. Everything needed to actually
run it has to be derived, and that derivation is most of this module:

* **Evaluation order.** Outputs must be computed before whatever reads
  them, so the blocks are sorted topologically -- over the graph of
  PORTS, not of blocks. That refinement matters: a gear whose torque out
  depends on torque in, and whose speed in depends on speed out, has no
  loop through it, and a block-level graph cannot see that.

* **Algebraic loops.** A genuine cycle of direct-feedthrough blocks is
  condensed into an `AlgebraicGroup` and solved by Newton at every
  evaluation. `ScaledAlgebraicSolver` is the default and scales the
  residual, because a loop mixing pressures in pascals with efficiencies
  will not converge otherwise. A loop with no solution at all -- a ring
  of feedthrough whose gains multiply to one -- is reported as that
  rather than iterated to a tolerance it can never reach.

* **Jacobian sparsity.** Which state touches which derivative, assembled
  from each block's own `derivative_pattern()` / `output_pattern()` and
  handed to the implicit solvers. Worth 3 to 4 times on a few hundred
  states, and nothing at all on a small model, so it is applied where it
  pays.

* **Mass matrices.** A block may declare `M dx/dt = f`. A singular `M`
  is a differential-algebraic system, which is refused with a reason:
  scipy has no mass-matrix implicit solver, and pretending otherwise
  would produce numbers rather than answers.

Solvers
-------
`ScipySolver` wraps `solve_ivp`. Its `method="auto"` estimates stiffness
from the span-relative real parts of the eigenvalues -- how many decades
the fastest decaying mode is below the time span asked for -- and picks
an implicit method when that is large. Oscillation is deliberately not
counted as stiffness: an undamped resonance needs small steps whatever
method is used, and BDF is a poor way to get them.

Events
------
`add_event(condition, handler, direction)` registers a zero crossing.
The scheduler stops the integration exactly at the root, runs the
handler, and restarts -- which is how a bouncing ball keeps its order
through the impact instead of smearing it across a rejected step.
Writing one is harder than it looks: restarting AT the root means the
condition is still ~0 and will fire again with no time progress. See
`discontinuities.Relay` and `CoulombAndViscousFriction` for the two
standard ways out.

Wiring syntax
-------------
`connect()` is the explicit form. `>>` on a `PortRef` and slicing on a
`PortBundle` are sugar over it, so `inlet[0:4] >> fan[0:4]` wires a
four-signal flow station in one line and cannot silently wire three.
"""

from __future__ import annotations
import inspect
import numbers

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional, Any  # FIX: Sequence was missing

import numpy as np
from collections import namedtuple

# networkx and scipy are imported where they are USED, not here: between
# them they cost ~2 s of `import khimsim` and are needed only once a system
# is compiled or run. See khimsim/__init__.py for the same idea applied to
# the block libraries.

import logging
from ._logging import get_logger

# subsystem loggers -- toggle independently, e.g.
#   khimsim.enable_logging("DEBUG", "simulator")
log_system = get_logger("system")  # wiring / compile
log_sim = get_logger("simulator")  # run() dispatch + region loop
log_sched = get_logger("scheduler")  # clock ticks / region boundaries
log_solver = get_logger("solver")  # ODE backend calls
log_events = get_logger("events")  # zero-crossing detection / handlers

# legacy module-level name kept so existing references keep working
logger = get_logger("simulator")

__all__ = [
    "AlgebraicGroup",
    "AlgebraicLoopError",
    "AlgebraicSolver",
    "Block",
    "BlockData",
    "BlockOrderError",
    "BlockSpec",
    "Clock",
    "Connection",
    "DynamicClock",
    "EventHandler",
    "FeedbackLoop",
    "FsolveAlgebraicSolver",
    "ListClock",
    "MassMatrixError",
    "NotImplementedFunctionError",
    "PartialOutputs",
    "PeriodicClock",
    "Port",
    "PortBundle",
    "PortRef",
    "Region",
    "ScaledAlgebraicSolver",
    "Scheduler",
    "SchedulerEvent",
    "ScipySolver",
    "SimulationResult",
    "Simulator",
    "SimulatorResult",
    "Solver",
    "SolverResult",
    "StopSimulation",
    "SubSystem",
    "System",
    "WiringError",
    "get_index",
    "make_signals2",
]

# stack of Systems opened as context managers (`with System() as sys:`);
# blocks instantiated inside such a block auto-register with the innermost one
_ACTIVE_SYSTEMS: list = []


# --------------------------------------------------------------------------
# EventHandler: pairs a zero-crossing condition with its handler
# --------------------------------------------------------------------------
class EventHandler:
    """
    event     : callable declaring any subset of (t, x, xd, u) -> float;
                fires when the value crosses zero.
    handler   : callable, same flexible signature; returns the new local
                state x (or None for 'unchanged').
    direction : solve_ivp semantics -- +1 rising, -1 falling, 0 both.
    """

    def __init__(self, block, event, handler, direction=0, name=None):
        self.block = block
        self.event = event
        self.handler = handler
        self.direction = direction
        self.name = name or getattr(handler, "__name__", "event")


class Region:
    """One clock-bounded span of the timeline: integrate [t_start, t_final]
    after applying clock_handlers (the clocks whose tick falls at t_start).

    t_final is computed LAZILY and then frozen: the boundary is the earliest
    next tick of any live clock, but a DynamicClock may be (re)scheduled by a
    handler that runs at t_start *after* this Region is created. Deferring the
    boundary to first access -- which the Simulator triggers only after
    running the handlers -- lets such a reschedule move the boundary. Eager
    callers (Scheduler.get_regions) read t_final before any handler runs, so
    they still get the pre-handler snapshot, unchanged from before.

    A plain t_final may also be passed explicitly (clocks=None), which simply
    freezes that value -- used by any code constructing Regions directly.
    """

    def __init__(
        self, t_start, t_final=None, clock_handlers=None, clocks=None, t_end=None
    ):
        self.t_start = t_start
        self.clock_handlers = clock_handlers if clock_handlers is not None else []
        self._t_final = t_final
        self._clocks = clocks
        self._t_end = t_end

    @property
    def t_final(self):
        if self._t_final is None:
            t_list = [self._t_end]
            for c in self._clocks:
                if not c.end():
                    t_list.append(c.actual_tick())
            self._t_final = min(t_list)  # freeze on first access
        return self._t_final

    def __repr__(self):
        return (
            f"Region(t_start={self.t_start}, t_final={self.t_final}, "
            f"{len(self.clock_handlers)} handler clocks)"
        )


# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------
class StopSimulation(Exception):
    """Raise inside an event/clock handler to end the run cleanly."""


class AlgebraicLoopError(RuntimeError):
    """Raised when compile() finds a cycle of purely direct-feedthrough blocks."""


class WiringError(RuntimeError):
    """Raised for invalid / incomplete connections."""


class BlockOrderError(RuntimeError):
    """Raised when a declared num_* disagrees with the metadata list length."""


class MassMatrixError(RuntimeError):
    """A block's mass matrix cannot be used to get dx/dt from its
    right-hand side -- it is singular, ill-conditioned or the wrong
    shape."""


class NotImplementedFunctionError(RuntimeError):
    """Raised when a dynamics hook is called on a block that doesn't define it."""


# --------------------------------------------------------------------------
# Signature adapter: lets each block declare only the arguments it needs
# (e.g. output(self, t, x, u) for a continuous block, output(self, t, xd)
# for a discrete one, output(self, t) if it has no state at all) while the
# engine always drives every block with the same full call.
# --------------------------------------------------------------------------

_ALLOWED_PARAMS = ("t", "x", "xd", "u")

#: (lu_factor, lu_solve), imported on first use so a model without mass
#: matrices never pays for scipy.linalg
_LU_FUNCS = None


def _lu_funcs():
    global _LU_FUNCS
    if _LU_FUNCS is None:
        from scipy.linalg import lu_factor, lu_solve

        _LU_FUNCS = (lu_factor, lu_solve)
    return _LU_FUNCS


def _build_adapter(fn):
    """
    Inspect `fn` once and return a wrapper with the uniform signature
    wrapper(t, x, xd, u) that forwards only the subset of {t, x, xd, u}
    that `fn` actually declares, matched by parameter name.

    The forwarding call is COMPILED, not assembled per call. This
    wrapper sits on the hot path -- every block's output, derivative and
    update goes through one, several times per solver step -- and the
    obvious implementation,

        available = {"t": t, "x": x, "xd": xd, "u": u}
        return fn(**{p: available[p] for p in params})

    builds two dictionaries every single time to work out something that
    was already known when the block was compiled. Emitting `fn(t, x, u)`
    once and compiling it costs 128 ns against 619 ns here, and a
    tuple-indexing version in between at 321 ns.

    The generated source is safe by construction: every name in it comes
    from `_ALLOWED_PARAMS`, checked immediately above, so nothing a user
    writes can reach `exec`. This is the same technique the standard
    library uses in `namedtuple` and `dataclasses`, and for the same
    reason.
    """
    params = tuple(inspect.signature(fn).parameters)
    unknown = [p for p in params if p not in _ALLOWED_PARAMS]
    if unknown:
        raise TypeError(
            f"{getattr(fn, '__qualname__', fn)} declares unexpected "
            f"parameter(s) {unknown}; only {_ALLOWED_PARAMS} are allowed"
        )

    # forwarded BY NAME, in whatever order the block declared them, so
    # `def output(self, u, t)` still works
    namespace = {"_fn": fn}
    exec(  # noqa: S102 - the source is built only from _ALLOWED_PARAMS
        f"def wrapper(t, x, xd, u):\n    return _fn({', '.join(params)})\n",
        namespace,
    )
    wrapper = namespace["wrapper"]
    wrapper.param_names = params
    wrapper.__wrapped__ = fn
    return wrapper


def _fused_recorder(system, fused):
    """The callable that turns (t, x) into the global output vector.

    `fused.output` when the diagram has been fused and nothing is
    overriding an output port, otherwise the ordinary per-block pass.

    `fuse()` refuses clock handlers, event handlers and mass matrices,
    so a fused system's equations cannot change during a run except at a
    tick -- and a clocked block's output is carried as a held parameter
    that `_held_refresher` rebinds there, so the two agree by
    construction. `FusedSystem.verify()` is the check that they do. An
    output override is the exception: `analysis.trim` and `linearize`
    pin a port on the SYSTEM, and the fused expressions know nothing
    about it, so those fall back.
    """
    if fused is None or getattr(system, "_output_override", None):
        return system.output
    log_sim.debug("recording through the fused output expressions")
    return fused.output


def _held_refresher(fused):
    """The callable that rebinds a fused system's held parameters, or None.

    `fuse()` cuts the diagram at the clocked blocks and compiles their
    outputs in as free parameters (see `khimsim.fusion`). Those are
    constants inside a region and change only at a tick, so the engine
    re-reads them once per region boundary -- after `update_blocks`, so
    they carry the sample that tick just took.
    """
    if fused is None or not getattr(fused, "n_held", 0):
        return None
    log_sim.debug("rebinding %d held parameter(s) per region", fused.n_held)
    return fused.refresh_held


def _declares(adapter, param):
    """True when an adapted block method takes `param`.

    Conservative: an adapter without the introspection tag (a hand-built
    replacement, say) is assumed to want everything, so callers that use
    this to prune dependencies only ever over-estimate.
    """
    names = getattr(adapter, "param_names", None)
    return True if names is None else param in names


def _check_pattern(model, pattern, n_rows, where):
    """Validate a block's optional structure hook. None passes through
    (the caller falls back to signature inspection); anything else must
    be a (rows x num_states, rows x num_inputs) pair."""
    if pattern is None:
        return None
    dx, du = (np.asarray(p, dtype=bool) for p in pattern)
    want = ((n_rows, model.num_states), (n_rows, model.num_inputs))
    if (dx.shape, du.shape) != want:
        raise WiringError(
            f"{model.name}.{where}() returned shapes "
            f"{dx.shape}, {du.shape}; expected {want[0]}, {want[1]}"
        )
    return dx, du


def _bitset(indices):
    """A set of global state indices, packed into one Python int.

    Dependency sets are unions of other dependency sets, and that is all
    `jacobian_sparsity` ever does with them. A Python int is an
    arbitrary-precision bitset whose `|` is a single C-level operation
    over machine words, so a union costs n/64 word-ORs instead of an
    n-element NumPy pass, and an empty set costs 28 bytes rather than n.
    """
    mask = 0
    for i in indices:
        mask |= 1 << int(i)
    return mask


def _bitset_columns(mask, n):
    """The set bits of `mask`, as a sorted integer array of columns."""
    if not mask:
        return np.empty(0, dtype=np.intp)
    packed = np.frombuffer(mask.to_bytes((n + 7) // 8, "little"), dtype=np.uint8)
    return np.flatnonzero(np.unpackbits(packed, bitorder="little")[:n]).astype(np.intp)


def _rows_from_pattern(pattern, state_index, input_index, dep, n):
    """Expand one block's local (dx, du) structure into global
    state-dependency rows: local states map through `state_index`, and
    each used input contributes whatever its driving output depends on.

    Rows come back as bitsets over global state indices.
    """
    dx, du = pattern
    states = np.asarray(state_index, dtype=int)
    rows = []
    for k in range(dx.shape[0]):
        mask = _bitset(states[dx[k]]) if states.size else 0
        for i in np.flatnonzero(du[k]):
            idx = input_index[i]
            if idx is not None:
                mask |= dep[idx]
        rows.append(mask)
    return rows


# --------------------------------------------------------------------------
# Port: optional per-port / per-state metadata (name + physical unit)
# --------------------------------------------------------------------------
@dataclass
class Port:
    """
    Descriptor for a single scalar channel of an input, output, or state
    vector. Purely metadata -- it never affects the numerical simulation,
    it just travels alongside the values so plots, logs and connection
    checks can be labelled/verified.

    name : human-readable label, e.g. "velocity"
    unit : physical unit string, e.g. "m/s" (None = dimensionless/unset)
    """

    name: str
    unit: Optional[str] = None

    def __str__(self):
        return f"{self.name} [{self.unit}]" if self.unit else self.name


def _get_signal_order(num, signals):
    if num is None and not signals:
        return 0
    elif num is None:
        return len(signals)
    else:
        if signals is None:
            return num
        else:
            if len(signals) != num:
                raise BlockOrderError(
                    f"declared {num} channels but {len(signals)} specs given"
                )
            return num


def make_signals2(n, spec, prefix):
    return _make_signals(n, spec, prefix)


def _make_signals(n, spec, prefix):
    """
    Normalise a user-provided port/state spec into a list of exactly `n`
    Port objects. `spec` may be:
      - None                        -> auto names prefix0..prefix{n-1}, no unit
      - list[str]                   -> those names, no unit
      - list[tuple(name, unit)]     -> names + units
      - list[Port]                  -> used as-is
      - dict{index: (name[,unit])}  -> sparse; unspecified slots auto-named
    """
    if spec is None:
        return [Port(f"{prefix}{i}") for i in range(n)]

    def to_signal(item, i):
        if isinstance(item, Port):
            return item
        if isinstance(item, str):
            return Port(item)
        if isinstance(item, (tuple, list)):
            return Port(item[0], item[1] if len(item) > 1 else None)
        raise TypeError(f"cannot interpret signal spec {item!r} at index {i}")

    if isinstance(spec, dict):
        sigs = [Port(f"{prefix}{i}") for i in range(n)]
        for i, item in spec.items():
            sigs[i] = to_signal(item, i)
        return sigs

    if len(spec) != n:
        raise ValueError(f"expected {n} signal specs for '{prefix}', got {len(spec)}")
    return [to_signal(item, i) for i, item in enumerate(spec)]


# --------------------------------------------------------------------------
# PortRef: a reference to one port of a block, for the '>>' wiring syntax
# --------------------------------------------------------------------------
class PortRef:
    """
    Lightweight handle to one port of a Block, created by indexing or by
    port-name attribute access:

        ref[0] >> error[0]          # index syntax
        ref.y0 >> error.u0          # named-port syntax

    Direction is decided by position around '>>': the left side is used as
    an output, the right side as an input. Wires made this way are recorded
    on the blocks themselves and converted into real Connections when a
    System compiles (auto-discovering unregistered blocks on the way), so
    no System reference is needed at wiring time.

    Arithmetic composes ports into small block circuits on the fly,
    auto-instantiating Sum / Gain / Constant blocks:

        4.0 * (ref[0] - plant[0]) >> plant[0]

    supports: port +/- port, port +/- scalar, scalar +/- port,
    scalar * port, port * scalar, port / scalar, -port.
    """

    __slots__ = ("block", "out_index", "in_index")

    def __init__(self, block, out_index=None, in_index=None):
        self.block = block
        self.out_index = out_index
        self.in_index = in_index

    def __repr__(self):
        return f"PortRef({self.block.name}, out={self.out_index}, in={self.in_index})"

    # ---- role resolution ---------------------------------------------------
    def _as_source(self):
        if self.out_index is None:
            raise WiringError(
                f"'{self.block.name}' port cannot be used as a signal source "
                f"(not a valid output port)"
            )
        return self.block, self.out_index

    def _as_dest(self):
        if self.in_index is None:
            raise WiringError(
                f"'{self.block.name}' port cannot be used as a signal "
                f"destination (not a valid input port)"
            )
        return self.block, self.in_index

    # ---- wiring: src >> dst --------------------------------------------------
    def __rshift__(self, other):
        if isinstance(other, FeedbackLoop):
            # feed this signal into the loop's summing junction and hand back
            # the loop output, so `ctrl >> plant % sensor >> ...` chains
            self >> other.input
            return other.output
        if isinstance(other, Block):
            other = PortRef(
                other,
                out_index=0 if other.num_outputs > 0 else None,
                in_index=0 if other.num_inputs > 0 else None,
            )
        if not isinstance(other, PortRef):
            return NotImplemented
        src, src_idx = self._as_source()
        dst, dst_idx = other._as_dest()
        if not (0 <= src_idx < src.num_outputs):
            raise WiringError(f"{src.name} has no output port {src_idx}")
        if not (0 <= dst_idx < dst.num_inputs):
            raise WiringError(f"{dst.name} has no input port {dst_idx}")
        wire = (src, src_idx, dst, dst_idx)
        src._wires.append(wire)
        if dst is not src:
            dst._wires.append(wire)
        return other  # allows chaining: a[0] >> b[0] >> ... (b[0] carries both roles)

    # ---- arithmetic sugar ----------------------------------------------------
    def _coerce(self, other):
        """Return `other` as a PortRef (wrapping scalars in a Constant), or
        None when it cannot be part of a signal expression."""
        if isinstance(other, PortRef):
            return other
        if isinstance(other, numbers.Number):
            from .sources import Constant

            return PortRef(Constant(float(other)), out_index=0)
        return None

    @staticmethod
    def _sum2(a, b, signs):
        from .math import Sum

        s = Sum(signs=signs)
        a >> PortRef(s, in_index=0)
        b >> PortRef(s, in_index=1)
        return PortRef(s, out_index=0)

    def __add__(self, other):
        o = self._coerce(other)
        return self._sum2(self, o, "++") if o is not None else NotImplemented

    def __radd__(self, other):
        o = self._coerce(other)
        return self._sum2(o, self, "++") if o is not None else NotImplemented

    def __sub__(self, other):
        o = self._coerce(other)
        return self._sum2(self, o, "+-") if o is not None else NotImplemented

    def __rsub__(self, other):
        o = self._coerce(other)
        return self._sum2(o, self, "+-") if o is not None else NotImplemented

    def _gain(self, k):
        from .math import Gain

        g = Gain(float(k))
        self >> PortRef(g, in_index=0)
        return PortRef(g, out_index=0)

    def __mul__(self, other):
        if isinstance(other, PortRef):
            raise TypeError(
                "signal * signal needs a multiplier block; only scalar "
                "gains can be applied with '*' in wire expressions"
            )
        if isinstance(other, numbers.Number):
            return self._gain(other)
        return NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, numbers.Number):
            return self._gain(1.0 / other)
        return NotImplemented

    def __neg__(self):
        return self._gain(-1.0)


# --------------------------------------------------------------------------
# PortBundle: an ordered group of ports, for multi-channel '>>' wiring
# --------------------------------------------------------------------------
class PortBundle:
    """
    Created by indexing a Block with a slice or a list of port indices:

        s1[0:3] >> s2[4:7]      # wires 0->4, 1->5, 2->6 pairwise
        s1[[0, 2]] >> s2[[1, 3]]

    '>>' zips two equal-length bundles; a single PortRef (or block) on the
    LEFT broadcasts one source to every port of the bundle:

        src[0] >> sums[0:3]     # fan one signal into three inputs
    """

    __slots__ = ("block", "indices")

    def __init__(self, block, indices):
        self.block = block
        self.indices = list(indices)

    def __repr__(self):
        return f"PortBundle({self.block.name}, {self.indices})"

    def __len__(self):
        return len(self.indices)

    def __rshift__(self, other):
        if isinstance(other, PortBundle):
            if len(other.indices) != len(self.indices):
                raise WiringError(
                    f"cannot wire {len(self.indices)} output ports of "
                    f"'{self.block.name}' to {len(other.indices)} input "
                    f"ports of '{other.block.name}' (lengths must match)"
                )
            for oi, ii in zip(self.indices, other.indices):
                PortRef(
                    self.block, out_index=oi if oi < self.block.num_outputs else None
                ) >> PortRef(
                    other.block, in_index=ii if ii < other.block.num_inputs else None
                )
            return other
        if isinstance(other, (PortRef, Block)) and len(self.indices) == 1:
            return self.block[self.indices[0]] >> other
        raise WiringError(
            f"the destination of a {len(self.indices)}-port bundle must "
            f"specify the same number of input ports (use dst[i:j])"
        )

    def __rrshift__(self, other):
        # src >> bundle, src a single PortRef or Block: broadcast fan-out
        if isinstance(other, Block):
            other = PortRef(other, out_index=0 if other.num_outputs > 0 else None)
        if not isinstance(other, PortRef):
            return NotImplemented
        for ii in self.indices:
            other >> PortRef(
                self.block, in_index=ii if ii < self.block.num_inputs else None
            )
        return self


# --------------------------------------------------------------------------
# Block: base class for every simulation element
# --------------------------------------------------------------------------
class Block(ABC):
    """
    Base class for all blocks.

    A block owns:
    - num_inputs / num_outputs : width of its input/output signal vectors
    - num_states               : number of *continuous* states (ODE, dx/dt)
    - num_discrete             : number of *discrete* states (updated only at
                                 Clock ticks or events, held constant otherwise)

    Subclasses override whichever of the following make sense for them, and
    each may declare ONLY the parameters it actually needs -- named exactly
    from {t, x, xd, u} in any order/subset -- e.g.:
    def output(self, t, x, u):   ...   # continuous block
    def output(self, t, xd):     ...   # discrete block
    def output(self, t):         ...   # stateless block
    def output(self, t, x, xd, u): ... # hybrid block needing everything
    The engine always drives blocks with the full (t, x, xd, u); Block
    inspects each override once (at construction) and builds an adapter
    that forwards only the subset the subclass declared. See:
    derivative()   continuous dynamics       dx/dt = f(...)
    output()       output map                y     = g(...)
    update()       difference equation       xd+   = h(...)
    Events: add_event(condition, handler, direction) or the events=
    constructor argument with (condition, handler[, direction]) tuples.

    Clocked blocks
    --------------
    Two things are easy to get wrong here, and both fail silently.

    1. Passing `clock=` to __init__ records the clock; it does NOT
       schedule anything. The block must also bind itself:

           super().__init__(..., clock=clock)
           self.clock.bind(self)

       Without the bind, update() is simply never called and the block
       holds its initial output for the whole run -- which looks like a
       plausible trajectory, not like an error. `ZeroOrderHolder` does
       this at the end of its __init__.

    2. The engine does not carry discrete state in the system vector. It
       calls update() at each tick and DISCARDS the return value, and
       both _compute_outputs() and update_blocks() pass xd=None. A block
       that wants a discrete state keeps it on itself -- see
       DiscreteStateSpace, which assigns self.xd in update() and reads it
       back in output(), and resets it in initialize().
    """

    def __init__(
        self,
        num_inputs: Optional[int] = None,
        num_outputs: Optional[int] = None,
        num_states: Optional[int] = None,
        num_discrete: Optional[int] = None,
        inputs: Optional[list[tuple[str, Any]]] = None,
        outputs: Optional[list[tuple[str, Any]]] = None,
        states: Optional[list[tuple[str, Any]]] = None,
        discrete: Optional[list[tuple[str, Any]]] = None,
        name: Optional[str] = None,
        events=None,  # FIX: mutable [] default
        clock=None,
    ):
        self.num_inputs = _get_signal_order(num_inputs, inputs)
        self.num_outputs = _get_signal_order(num_outputs, outputs)
        self.num_states = _get_signal_order(num_states, states)
        self.num_discrete = _get_signal_order(num_discrete, discrete)

        # optional metadata: one Port (name + unit) per input/output/state
        # channel. Omitted -> auto-named (u0.., y0.., x0.., xd0..), unit=None.
        self.inputs = _make_signals(self.num_inputs, inputs, "u")
        self.outputs = _make_signals(self.num_outputs, outputs, "y")
        self.states = _make_signals(self.num_states, states, "x")
        self.discrete = _make_signals(self.num_discrete, discrete, "xd")
        self.clock = clock

        self.log = []

        self.name = name or f"{self.__class__.__name__}_{id(self) % 10000}"
        self.x0 = np.zeros(self.num_states)
        self.xd0 = np.zeros(self.num_discrete)

        # 3. Capability Flags (Engine uses these to skip empty calculations)
        self.has_outputs = False if self.num_outputs == 0 else True
        self.has_states = False if self.num_states == 0 else True
        self.has_discrete = False if self.num_discrete == 0 else True

        # build once, reuse for every simulation step (cheap at call time)
        self._evaluate_output_adapt = _build_adapter(self.output)
        self._evaluate_derivative_adapt = _build_adapter(self.derivative)
        self._evaluate_update_adapt = _build_adapter(self.update)

        # mass matrix: only blocks that actually override it pay anything
        self.has_mass_matrix = type(self).mass_matrix is not Block.mass_matrix
        self._evaluate_mass_adapt = (
            _build_adapter(self.mass_matrix) if self.has_mass_matrix else None
        )
        self._mass_lu = None  # cached factorization, constant M only

        # events: raw EventHandlers for info(), adapted ones for the engine
        self.events = []
        self._events_adapt = []
        for ev in events or []:
            self.add_event(*ev)  # (condition, handler[, direction])

        # deferred '>>' wires: (src_block, out_idx, dst_block, in_idx)
        # tuples shared by both endpoint blocks, converted into real
        # Connections when a System compiles (auto-discovery)
        self._wires = []
        # auto-register with the innermost `with System() as sys:` block
        if _ACTIVE_SYSTEMS:
            _ACTIVE_SYSTEMS[-1].add(self)

    def get_config(self) -> dict:
        params = {}
        exclude = {
            "inputs",
            "outputs",
            "states",
            "discrete",
            "num_inputs",
            "num_outputs",
            "num_states",
            "num_discrete",
            "name",
            "x0",
            "xd0",
            "clock",
            "log",
            "events",
            "has_outputs",
            "has_states",
            "has_discrete",
        }
        for k, v in self.__dict__.items():
            if k.startswith("_") or k in exclude:
                continue
            if callable(v):
                continue
            if isinstance(v, np.ndarray):
                params[k] = v.tolist()
            elif isinstance(v, (int, float, str, bool, list, tuple, dict)) or v is None:
                params[k] = v
        return {
            "class": self.__class__.__name__,
            "name": self.name,
            "x0": list(self.x0) if hasattr(self, "x0") else [],
            "xd0": list(self.xd0) if hasattr(self, "xd0") else [],
            "params": params,
        }

    def initialize(self):
        self.log.append("init")

    def finish(self):
        self.log.append("finish")

    def initial(self):
        return self.x0

    # ---- continuous dynamics --------------------------------------------
    def derivative(self, t, x, xd, u):
        """dx/dt. Override if num_states > 0 (drop unused params)."""
        raise NotImplementedFunctionError(
            f"{self.name} declares {self.num_states} states but no derivative()"
        )

    def initial_output(self):
        """Optional starting value for this block's own outputs, used to
        warm-start an algebraic loop it sits in.

        A loop is seeded from whatever the output vector already holds,
        which on the first solve is zeros. For most blocks that is a
        merely mediocre guess. For a block whose output map is singular
        there -- a pressure ratio of zero, a division by a corrected
        flow, anything that only makes sense away from the origin -- it
        is not a guess at all, and the first Newton step has nowhere to
        go from. Such a block returns `num_outputs` values here and
        `System.compile()` plants them.

        The default returns None: keep whatever the group already had.
        """
        return None

    #: True when mass_matrix() returns the same matrix at every call, so
    #: it can be factorized once and reused. Leave False for a matrix
    #: that depends on t, x or u (a manipulator's inertia, say).
    mass_matrix_is_constant = False

    def mass_matrix(self, t, x, xd, u):
        """Optional M in `M(t, x, u) dx/dt = derivative(...)`.

        Override -- dropping the parameters you do not need, like every
        other block method -- to write dynamics whose derivative is only
        available implicitly: a mechanism's inertia matrix, a network's
        capacitance matrix, anything where forming `M^-1` by hand inside
        `derivative()` is the thing you would rather not do. Return a
        (num_states, num_states) array; `derivative()` then returns the
        right-hand side rather than dx/dt, and the engine does the solve.

        M must be invertible. A singular M makes the system a genuine
        DAE, which needs an implicit solver that scipy does not provide;
        model the algebraic part as a feedthrough loop instead (see
        `AlgebraicGroup` and the `Balance` blocks in `khimsim.propulsion`)
        and keep the states differential.

        The default returns None, meaning the identity: `derivative()`
        already gives dx/dt.
        """
        return None

    def solve_mass(self, t, x, u, rhs):
        """dx/dt from `M(t, x, u) dx/dt = rhs`, factorization cached when
        `mass_matrix_is_constant`. Called by System.derivative for blocks
        whose `mass_matrix()` is overridden."""
        rhs = np.atleast_1d(np.asarray(rhs, dtype=float))

        if self.mass_matrix_is_constant and self._mass_lu is not None:
            _, lu_solve = _lu_funcs()
            return lu_solve(self._mass_lu, rhs)

        M = np.atleast_2d(
            np.asarray(self._evaluate_mass_adapt(t, x, None, u), dtype=float)
        )
        want = (self.num_states, self.num_states)
        if M.shape != want:
            raise MassMatrixError(
                f"{self.name}.mass_matrix() returned shape {M.shape}, expected {want}"
            )

        try:
            if self.mass_matrix_is_constant:
                lu_factor, lu_solve = _lu_funcs()
                self._mass_lu = lu_factor(M)
                return lu_solve(self._mass_lu, rhs)
            return np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError as exc:
            raise MassMatrixError(
                f"{self.name}.mass_matrix() is singular at t={t:g}; a "
                f"singular mass matrix makes the model a DAE, which needs "
                f"an implicit solver scipy does not provide. Model the "
                f"algebraic equations as a feedthrough loop instead."
            ) from exc

    # ---- discrete dynamics -------------------------------------------------
    def update(self, t, x, xd, u):
        """xd(k+1) = h(...). Override for discrete/ZOH-style blocks."""
        # raise NotImplementedFunctionError(f"{self.name} has no update()")
        pass

    def output(self, t, x, xd, u):
        """y = g(...). Every block must define this (drop unused params)."""
        raise NotImplementedFunctionError(f"{self.name} has no output map")

    # ---- uniform call points used by System / Simulator --------------------
    # These are what the engine actually calls; they always accept the full
    # (t, x, xd, u) and internally forward only what the subclass declared.
    def evaluate_output(self, t, x, xd, u):
        return self._evaluate_output_adapt(t, x, xd, u)

    def evaluate_derivative(self, t, x, xd, u):
        return self._evaluate_derivative_adapt(t, x, xd, u)

    def evaluate_update(self, t, x, xd, u):
        return self._evaluate_update_adapt(t, x, xd, u)

    # ---- optional structure hooks, used by jacobian_sparsity ---------------
    # Default None means "infer from the declared parameters of
    # derivative()/output()", which is correct but coarse: a block that
    # declares `x` is assumed to couple all of its states to all of its
    # derivatives. A block that knows better says so here.

    def symbolic_output(self, t, x, u):
        """This block's outputs as sympy expressions, or None.

        Implemented by a block that wants to take part in
        `System.fuse()`. `t` is a symbol, `x` the block's own state
        symbols, and `u` its input *expressions* -- already substituted
        from upstream, which is what makes the fusion a single pass.
        Return `num_outputs` expressions.

        The built-in blocks are covered by a registry in
        `khimsim.fusion`, which keeps sympy (an optional dependency) out
        of the numeric block libraries. This hook takes precedence over
        it, so overriding here is also how you correct the equations of
        a block you subclassed.
        """
        return None

    def symbolic_derivative(self, t, x, u):
        """This block's dx/dt as sympy expressions, or None. See
        `symbolic_output` -- same arguments, `num_states` expressions."""
        return None

    def derivative_pattern(self):
        """Structure of this block's dynamics, or None to let the
        system infer it.

        Returns (dfdx, dfdu): boolean arrays of shape
        (num_states, num_states) and (num_states, num_inputs), True
        wherever the entry can be nonzero.
        """
        return None

    def output_pattern(self):
        """Structure of this block's output map, or None to let the
        system infer it.

        Returns (dgdx, dgdu): boolean arrays of shape
        (num_outputs, num_states) and (num_outputs, num_inputs), True
        wherever the entry can be nonzero.
        """
        return None

    def feedthrough_pattern(self):
        """Which outputs really need which inputs: a boolean
        (num_outputs, num_inputs) array.

        `has_direct_feedthrough` answers the same question with one bit
        for the whole block, and that bit is too coarse to plan with. A
        gear is the clean example: its torque out depends on the torque
        in, its speed in depends on the speed out, and neither crosses.
        Told only that the block "has feedthrough", the compiler assumes
        every output needs every input and finds an algebraic loop
        through a gear that has none.

        Derived from `output_pattern()` when a block supplies one --
        that hook already carries exactly this -- and otherwise from the
        single bit, which is the conservative answer.
        """
        if not self.has_direct_feedthrough or self.num_inputs == 0:
            return np.zeros((self.num_outputs, self.num_inputs), dtype=bool)
        pattern = self.output_pattern()
        if pattern is None:
            return np.ones((self.num_outputs, self.num_inputs), dtype=bool)
        return np.atleast_2d(np.asarray(pattern[1], dtype=bool))

    # ---- feedthrough flag, used by the loop checker -------------------------
    @property
    def has_direct_feedthrough(self) -> bool:
        """
        True if output() needs the *current* u to be evaluated (algebraic
        dependency). Integrators, ZOH, delays -> False (they break loops).
        FIX: derived from the output signature instead of always True --
        if output() doesn't declare 'u', it cannot depend on the input.
        Override for a sharper test (e.g. StateSpace with D != 0).
        """
        return "u" in self._evaluate_output_adapt.param_names

    def add_event(self, ev, handler, direction=0, name=None):
        name = name or getattr(handler, "__name__", "event")
        self.events.append(EventHandler(self, ev, handler, direction, name))
        self._events_adapt.append(
            EventHandler(
                self, _build_adapter(ev), _build_adapter(handler), direction, name
            )
        )  # FIX: event fn is adapted too

    # ---- '>>' wiring syntax ------------------------------------------------
    def __getitem__(self, idx):
        """blk[i] -> PortRef; usable as output (left of >>) when i is
        a valid output port, as input (right of >>) when i is a valid
        input port. A slice or a list of indices returns a PortBundle
        wiring several channels pairwise: s1[0:3] >> s2[4:7]."""
        n_ports = max(self.num_outputs, self.num_inputs)
        if isinstance(idx, slice):
            indices = list(range(*idx.indices(n_ports)))
            if not indices:
                raise IndexError(f"{self.name}: empty port slice {idx}")
            return PortBundle(self, indices)
        if isinstance(idx, (list, tuple)):
            indices = [int(i) for i in idx]
            for i in indices:
                if i < 0 or i >= n_ports:
                    raise IndexError(f"{self.name} has no port {i}")
            return PortBundle(self, indices)
        if not isinstance(idx, (int, np.integer)):
            raise TypeError(
                f"port index must be an integer, slice or list, got {idx!r}"
            )
        if idx < 0 or idx >= n_ports:
            raise IndexError(f"{self.name} has no port {idx}")
        return PortRef(
            self,
            out_index=idx if idx < self.num_outputs else None,
            in_index=idx if idx < self.num_inputs else None,
        )

    def __getattr__(self, name):
        """blk.<port-name> -> PortRef (e.g. ref.y0 >> error.u0).
        Only reached when normal attribute lookup fails."""
        try:
            outs = object.__getattribute__(self, "outputs")
            ins = object.__getattribute__(self, "inputs")
        except AttributeError:  # too early in __init__
            raise AttributeError(name)
        oi = next((i for i, p in enumerate(outs) if p.name == name), None)
        ii = next((i for i, p in enumerate(ins) if p.name == name), None)
        if oi is None and ii is None:
            raise AttributeError(
                f"'{self.__class__.__name__}' object has no attribute "
                f"or port named '{name}'"
            )
        return PortRef(self, out_index=oi, in_index=ii)

    def __rshift__(self, other):
        """blk >> ... : shorthand for blk[0] >> ..."""
        if self.num_outputs == 0:
            raise WiringError(f"{self.name} has no outputs to wire from")
        return PortRef(self, out_index=0) >> other

    def __mod__(self, backward):
        """forward % backward -> a NEGATIVE feedback loop with `self` as
        the forward path and `backward` in the feedback path. An error
        summing junction (Sum '+-') is created automatically and the
        three connections are recorded as deferred '>>' wires, so the
        junction is discovered and registered at compile time like any
        other lazy connection -- no System reference needed here.

        Compose it with '>>' to close a loop around a reference:

            controller >> plant % sensor        # negative feedback
            ref[0] >> plant % sensor >> scope    # chains through it

        ('%' binds tighter than '>>', so `a >> b % c` is `a >> (b % c)'.)
        Returns a FeedbackLoop whose .input / .output are the junction
        input and the forward output; for positive feedback or unity
        feedback use System.feedback(..., sign=+1 / backward=None)."""
        if not isinstance(backward, Block):
            return NotImplemented
        if self.num_inputs == 0 or self.num_outputs == 0:
            raise WiringError(
                f"{self.name} needs both an input and an output to "
                f"be a feedback forward path"
            )
        if backward.num_inputs == 0 or backward.num_outputs == 0:
            raise WiringError(
                f"{backward.name} needs both an input and an output "
                f"to be a feedback path"
            )
        from .math import Sum

        junction = Sum(signs="+-", name=f"{self.name}_fbsum")
        # junction -> forward -> backward -> junction(-), all deferred
        PortRef(junction, out_index=0) >> PortRef(self, in_index=0)
        PortRef(self, out_index=0) >> PortRef(backward, in_index=0)
        PortRef(backward, out_index=0) >> PortRef(junction, in_index=1)
        return FeedbackLoop(
            input=PortRef(junction, in_index=0),
            output=PortRef(self, out_index=0),
            junction=junction,
            forward=self,
            backward=backward,
        )

    def __repr__(self):
        return (
            f"<{self.name}: {self.num_inputs}u/{self.num_outputs}y"
            f"/{self.num_states}x/{self.num_discrete}xd>"
        )

    def info(self):
        msg = f"# {self.name} {self.__class__.__name__}\n"
        msg += f"- Inputs ({self.num_inputs}):\n"
        for idx, in_ in enumerate(self.inputs):
            msg += f"    [{idx}] {in_}\n"
        msg += f"- Outputs ({self.num_outputs}):\n"
        for idx, out in enumerate(self.outputs):
            msg += f"    [{idx}] {out}\n"
        msg += f"- States ({self.num_states}):\n"
        for idx, state in enumerate(self.states):
            msg += f"    [{idx}] {state}\n"
        msg += f"- Discrete ({self.num_discrete}):\n"
        for idx, disc in enumerate(self.discrete):
            msg += f"    [{idx}] {disc}\n"
        msg += f"- Events ({len(self.events)}):\n"
        for idx, ev in enumerate(self.events):
            msg += f"    [{idx}] {ev.name} (direction={ev.direction})\n"
        return msg


# --------------------------------------------------------------------------
# Clock: periodic ticks + explicit tick lists
# --------------------------------------------------------------------------
class Clock(ABC):
    """
    A source of discrete tick instants. Modelled as a peekable cursor:
    actual_tick() peeks the next tick without consuming it, next_tick()
    advances, end() reports exhaustion, restart() rewinds. The Scheduler
    pulls ticks through this cursor lazily, so a clock whose upcoming
    tick changes between ticks (a dynamic / self-rescheduling clock) is
    honoured on the very next region -- see DynamicClock.

    Clock is also an Iterable (not a one-shot Iterator): iterating it
    rewinds first and yields a FRESH traversal of its tick times, so the
    same clock -- and the System owning it -- can be run repeatedly.
    Iterating an unbounded clock (e.g. PeriodicClock) never terminates;
    wrap it in itertools.islice to inspect a prefix.
    """

    def __init__(self):
        self.blocks = []

    @abstractmethod
    def next_tick(self):
        pass

    @abstractmethod
    def actual_tick(self):
        pass

    @abstractmethod
    def end(self):
        pass

    def bind(self, block):
        """Attach a discrete block to this clock; its update() is
        called every tick."""
        self.blocks.append(block)
        return block

    def call_handlers(self, t):
        pass

    def restart(self):
        """Rewind to the first tick. Called by the Scheduler at the
        start of every run, so the same System can be simulated
        repeatedly. Subclasses with different tick state override."""
        if hasattr(self, "counter"):
            self.counter = 0

    def __iter__(self):
        """Yield tick times from the start, lazily, to exhaustion.
        Rewinds the cursor first (so it is repeatable) and leaves it
        advanced -- the Scheduler restarts every clock before a run,
        so this is safe to use for inspection between runs."""
        self.restart()
        while not self.end():
            yield self.actual_tick()
            self.next_tick()


class PeriodicClock(Clock):
    """
    Fires every `period` seconds starting at `start`. Blocks that
    .bind(clock) get update() called at every tick (e.g. ZeroOrderHold,
    a discrete controller). A System can own several Clocks running at
    different rates (multi-rate simulation).
    """

    def __init__(
        self, period: float = 0.1, start: float = 0.0, name: Optional[str] = None
    ):
        super().__init__()
        self.period = period
        self.start = start
        self.name = name or f"Clock_{id(self) % 10000}"
        self.counter = 0

    def next_tick(self):
        self.counter += 1

    def actual_tick(self) -> float:
        return self.start + self.counter * self.period

    def end(self):
        return False


class ListClock(Clock):
    """
    Fires at an explicit, finite list of instants -- scheduled one-off
    discrete events (setpoint changes, faults, test sequences). Optional
    per-time handlers are invoked by the Simulator when the tick is
    reached; bound blocks get update() at every tick.
    """

    def __init__(
        self,
        times=None,  # FIX: hardcoded default list
        handlers=None,
        name: Optional[str] = None,
    ):
        super().__init__()
        self.times = sorted(times) if times else []
        self.handlers = handlers or {}  # {time: callable(t)}
        self.name = name or f"ListClock_{id(self) % 10000}"
        self.counter = 0

    def at(self, time: float, handler: Callable[[float], None]):
        """Schedule a one-off callback at absolute time `time`."""
        self.times.append(time)
        self.times.sort()
        self.handlers[time] = handler

    def next_tick(self):
        if self.counter < len(self.times):
            self.counter += 1

    def actual_tick(self) -> float:
        return self.times[self.counter]

    def end(self):
        return self.counter >= len(self.times)

    def call_handlers(self, t):
        for tt, cb in self.handlers.items():
            if abs(tt - t) < 1e-9 and cb is not None:
                cb(t)


class DynamicClock(Clock):
    """
    A clock whose next tick time is decided at RUNTIME, not fixed in
    advance -- the capability the lazy Scheduler unlocks.

    schedule(t) sets the next tick; once that tick fires the clock goes
    dormant until schedule() is called again (typically from `handler`,
    run at each tick, or from any block/event handler holding a
    reference). Because the Scheduler re-peeks the next boundary from
    the clocks' current state on every region, a tick scheduled from
    inside a handler is picked up immediately -- an eager, precomputed
    schedule cannot express this (it only ever sees the first tick).

    first_tick : the initial tick time (restored on restart(), so re-runs
                 work); None -> dormant until schedule() is called.
    handler    : optional callable(t) run when a tick fires; a natural
                 place to schedule the next tick (adaptive sampling,
                 watchdog timers, state-dependent logging).
    """

    def __init__(self, first_tick=None, handler=None, name=None):
        super().__init__()
        self.name = name or f"DynamicClock_{id(self) % 10000}"
        self._initial = first_tick
        self._next = first_tick
        self.handler = handler

    def schedule(self, t: float):
        """Set the next tick to absolute time t."""
        self._next = float(t)

    def next_tick(self):
        self._next = None  # consume; dormant until re-scheduled

    def actual_tick(self) -> float:
        return self._next if self._next is not None else float("inf")

    def end(self) -> bool:
        return self._next is None

    def restart(self):
        self._next = self._initial

    def call_handlers(self, t):
        if self.handler is not None:
            self.handler(t)


@dataclass
class SchedulerEvent:
    """One instant on the merged discrete timeline (kept for future use)."""

    time: float
    handlers: list = field(default_factory=list)  # FIX: class-level []

    def __str__(self):  # FIX: referenced name/unit
        return f"SchedulerEvent(t={self.time}, {len(self.handlers)} handlers)"


class Scheduler:
    def __init__(self):
        self.events_table = []
        self.clocks = []

    def add_clock(self, clock):
        self.clocks.append(clock)

    def iter_regions(self, t_start: float, t_end: float):
        """Lazily yield Regions bounded by clock ticks, pulling the
        next boundary on demand rather than precomputing them all.

        Each Region carries the clocks whose tick falls at its START,
        so the Simulator applies their updates before integrating.

        The boundary of every region is recomputed from the clocks'
        CURRENT state as it is produced, interleaved with the caller's
        loop body. Two consequences:
          * a clock rescheduled by a handler between ticks (see
            DynamicClock) is honoured on the very next region -- an
            eager precomputed list cannot do this;
          * memory is O(1) in the number of regions, and a handler
            raising StopSimulation stops region PRODUCTION, not just
            consumption.
        For all static clocks (Periodic/List/pulse) the emitted
        sequence is identical to the former eager behaviour."""
        tolerance = 1e-8

        # rewind every clock: cursors persist on the Clock objects,
        # so without this a SECOND run of the same System would find
        # all ticks already "in the past" and never fire them
        for c in self.clocks:
            c.restart()

        # skip ticks strictly before the window (in the past)
        for c in self.clocks:
            while not c.end() and c.actual_tick() < t_start - tolerance:
                c.next_tick()

        t = t_start
        while t <= t_end - tolerance:
            handlers = []
            for c in self.clocks:
                if not c.end() and abs(t - c.actual_tick()) < 1e-6:
                    handlers.append(c)
                    c.next_tick()
            # t_final is deferred: the Region computes it on first
            # access (after the caller runs `handlers`), so a
            # DynamicClock rescheduled by a handler moves the
            # boundary. Eager get_regions() reads it before any
            # handler runs -> unchanged pre-handler snapshot.
            region = Region(t, clock_handlers=handlers, clocks=self.clocks, t_end=t_end)
            yield region
            t = region.t_final  # frozen value, consistent both ways

    def get_regions(self, t_start: float, t_end: float):
        """Eager list of iter_regions() -- kept for callers that want
        the whole schedule up front (backward compatible)."""
        return list(self.iter_regions(t_start, t_end))


# --------------------------------------------------------------------------
# Connection: wires ONE output port of a block to ONE input port of another
# (FIX: this dataclass was defined twice; the vector-slice variant removed)
# --------------------------------------------------------------------------
@dataclass
class Connection:
    output_block: Block
    output_index: int
    input_block: Block
    input_index: int

    def __post_init__(self):
        src = self.output_block
        src_idx = self.output_index
        dst = self.input_block
        dst_idx = self.input_index
        if src_idx < len(src.outputs) and dst_idx < len(dst.inputs):
            u1 = src.outputs[src_idx].unit
            u2 = dst.inputs[dst_idx].unit
            if u1 is not None and u2 is not None and u1 != "" and u2 != "" and u1 != u2:
                import warnings

                warnings.warn(
                    f"Unit mismatch: connecting {src.name} output {src_idx} ({u1!r}) "
                    f"to {dst.name} input {dst_idx} ({u2!r})",
                    category=UserWarning,
                    stacklevel=2,
                )


class FeedbackLoop(
    namedtuple("_FeedbackLoop", ["input", "output", "junction", "forward", "backward"])
):
    """Returned by the `%` operator and System/SubSystem.feedback().

    .input / .output are PortRefs (wire the reference into .input, read the
    loop at .output); .junction is the auto-created Sum. It is still a
    plain namedtuple (unpacks, compares, is picklable), and additionally
    supports '>>' so a loop threads into a larger diagram:

        loop = plant % sensor
        ref[0] >> loop >> scope       # feed the loop, then read its output
    """

    __slots__ = ()

    def __rshift__(self, other):
        # loop >> dst : the loop's output drives dst
        return self.output >> other

    def __rrshift__(self, other):
        # src >> loop : feed src into the loop input, hand back output
        if isinstance(other, Block):
            other = PortRef(other, out_index=0)
        if not isinstance(other, PortRef):
            return NotImplemented
        other >> self.input
        return self.output


@dataclass
class BlockData:
    model: Block
    input_index: list[int]
    state_index: list[int]
    output_index: list[int]


@dataclass
class BlockSpec:
    model: Block
    state_index: list[int]
    discrete_index: list[int]
    output_index: list[int]


@dataclass
class PartialOutputs:
    """Evaluate one block, but keep only some of its output ports.

    A block computes all its outputs in one call, so filling half of
    them means calling it twice. That is only ever done to break a loop
    the block does not actually close: the ports written here provably
    do not depend on the inputs that are still unknown, so the zeros
    `_local_input` hands over for those cannot reach the values kept.
    """

    data: object  # BlockData
    ports: tuple  # local output indices to write back


@dataclass
class AlgebraicGroup:
    """
    A strongly-connected set of direct-feedthrough blocks whose outputs
    must be solved simultaneously (an algebraic loop) -- either a true
    cycle of >= 2 blocks, or a single block that feeds its own input.

    last_y carries the converged solution forward between calls so the
    next solve can warm-start from it instead of from zero.
    """

    blocks: list  # BlockData, one per block in the loop
    last_y: Optional[np.ndarray] = None


def get_index(start, size):
    if size == 0:
        return []
    elif size == 1:
        return [start]
    else:
        return list(range(start, start + size))


def _expand_channel_lists(output_idx, input_idx):
    """Normalize connect()'s port arguments into (out, in) pairs.
    Each side may be a scalar, or a list/tuple/range of indices; equal
    lengths are wired pairwise, and a scalar on one side broadcasts
    against a list on the other:
        connect(s1, [0, 1, 2], s2, [4, 5, 6])   # 0->4, 1->5, 2->6
        connect(src, 0, sum3, [0, 1, 2])        # one output fans out
    """

    def as_list(v):
        if isinstance(v, (list, tuple, range, np.ndarray)):
            return [int(i) for i in v]
        return [int(v)]

    outs = as_list(output_idx)
    ins = as_list(input_idx)
    if len(outs) == 1 and len(ins) > 1:
        outs = outs * len(ins)
    if len(ins) == 1 and len(outs) > 1:
        ins = ins * len(outs)
    if len(outs) != len(ins):
        raise WiringError(
            f"channel lists must have equal length "
            f"(got {len(outs)} output vs {len(ins)} input ports)"
        )
    return list(zip(outs, ins))


# --------------------------------------------------------------------------
# AlgebraicSolver: pluggable resolver for algebraic loops -- cycles of
# blocks whose outputs directly depend on each other's current value.
# Isolates the actual root-finding backend from System's output-evaluation
# pass, mirroring the Solver/ScipySolver split used for time integration.
# --------------------------------------------------------------------------
class AlgebraicSolver(ABC):
    """
    Base class for pluggable algebraic-loop solvers.

    Subclass and implement solve() to resolve a group of mutually
    dependent (direct-feedthrough) block outputs at a single instant,
    e.g. with a different root finder, a fixed-point (Picard) iteration,
    or a domain-specific closed-form solve.
    """

    @abstractmethod
    def solve(
        self, residual: Callable[[np.ndarray], np.ndarray], y0: np.ndarray
    ) -> np.ndarray:
        """
        Return y such that residual(y) ~= 0 (element-wise), searching
        from initial guess y0. Raise AlgebraicLoopError if no
        consistent solution can be found.
        """


class FsolveAlgebraicSolver(AlgebraicSolver):
    """
    Default AlgebraicSolver backend: wraps scipy.optimize.fsolve.

    fsolve's own convergence flag (ier) is overly conservative on some
    well-conditioned (even linear) systems -- it can report "not making
    good progress" while already sitting on a root to machine precision.
    So convergence here is decided from the actual residual norm at the
    returned point (ftol), with ier used only to shortcut the common
    case (ier == 1 always accepted without an extra residual call).
    """

    def __init__(self, xtol: float = 1e-10, maxfev: int = 400, ftol: float = 1e-8):
        self.xtol = xtol
        self.maxfev = maxfev
        self.ftol = ftol

    def solve(self, residual, y0):
        from scipy.optimize import fsolve

        y, _info, ier, msg = fsolve(
            residual, y0, xtol=self.xtol, maxfev=self.maxfev, full_output=True
        )
        y = np.atleast_1d(y)

        # The residual is checked whatever fsolve reports. `ier == 1` only
        # says its own convergence test passed, and a NaN defeats that
        # test rather than failing it: `nan > ftol` is False, so the old
        # code returned the starting guess and called it a solution.
        if not np.all(np.isfinite(y)):
            raise AlgebraicLoopError(
                f"algebraic loop produced a non-finite solution: {y}"
            )
        res = np.atleast_1d(residual(y)) if y.size else np.zeros(0)
        if not np.all(np.isfinite(res)):
            raise AlgebraicLoopError(
                "algebraic loop residual is not finite at the returned point "
                f"({res}); the loop equations are undefined there"
            )
        res_norm = float(np.max(np.abs(res))) if res.size else 0.0
        if res_norm > self.ftol:
            raise AlgebraicLoopError(
                f"algebraic loop failed to converge "
                f"(max|residual|={res_norm:.3g}): {msg.strip()}"
            )
        return y


class ScaledAlgebraicSolver(AlgebraicSolver):
    """Algebraic-loop solver for loops that carry real physical units.

    `FsolveAlgebraicSolver` is fine for a loop of a few well-scaled
    signals. Most physical loops are neither. khimsim solves for *every*
    output of every block in the strongly-connected component, so one
    residual vector can hold pressures near 1e6 Pa, powers near 1e7 W
    and dimensionless errors near 1e-3 at once -- and it starts from
    zeros, where a physical model is often not merely badly guessed but
    singular. Two fixes, in order:

    1. **Propagate before solving.** khimsim's loop residual is always
       `g(y) - y` (see `System._solve_group`), so adding it to `y` is a
       Picard step. A few of those carry a seeded operating point one
       block further along the chain per sweep, so a loop d blocks deep
       is largely resolved in about d sweeps -- turning zeros into
       something Newton can start from. The best sweep seen is kept, so
       a sweep sequence that wanders does no harm.

    2. **Solve in relative terms.** Each unknown is divided by its own
       magnitude, so the Newton step sees a residual vector that is
       uniformly O(1) rather than one dominated by whichever signal
       happens to be measured in pascals.

    A sweep costs one residual evaluation, against the n+1 that Newton
    spends on each Jacobian, so on a loop that propagates the sweeps are
    the cheap phase and there is no reason to skip them. The cost to
    control is the other case: a loop that is not a contraction, where
    every sweep is wasted. That is what `patience` bounds -- and what
    `patient_above` decides how much of to spend.

    Cold, a deep loop needs the full `patience`, because the sweeps get
    *worse* before they get better: the half-propagated states of the
    middle passes can be worse than the zeros they replaced, so stopping
    at the first few non-improving sweeps abandons the run one pass
    before it lands. Warm -- inside an integration, starting from the
    last step's answer, below `patient_above` in scaled residual -- there
    is nothing to propagate and a sweep that does not immediately help
    never will, so the solver gives up on the first one and hands over
    to Newton. A warm start that already meets `ftol` is returned
    without solving at all.

    `sweeps=0` disables phase 1 entirely, which is what you want if you
    drive this solver with a residual that is not of khimsim's
    fixed-point form.
    """

    def __init__(
        self,
        ftol: float = 1e-10,
        xtol: float = 1e-12,
        maxfev: int = 400,
        sweeps: int = 20,
        relax: float = 1.0,
        patience: int = 8,
        patient_above: float = 1e-3,
        scale_floor: float = 1.0,
    ):
        self.ftol = float(ftol)
        self.xtol = float(xtol)
        self.maxfev = int(maxfev)
        self.sweeps = int(sweeps)
        self.relax = float(relax)
        self.patience = int(patience)
        self.patient_above = float(patient_above)
        self.scale_floor = float(scale_floor)

    # ---- scaling -----------------------------------------------------------
    def scale(self, y):
        """Per-unknown weight: relative for the large signals, absolute
        for the small ones.

        Dividing by |y| alone looks right and is not: the mismatch
        signals a loop like this exists to zero *converge to zero*, so
        their own magnitude is a weight that vanishes underneath them
        and the normalised residual never settles. Flooring the weight
        gives relative accuracy on pressures, powers and speeds -- all
        far above one in SI -- and absolute accuracy on the errors,
        efficiencies and ratios, which are O(1) already.
        """
        return np.maximum(np.abs(y), self.scale_floor)

    def _norm(self, residual, y):
        """(max scaled residual, residual) at y; inf if it is not finite."""
        r = np.atleast_1d(np.asarray(residual(y), dtype=float))
        if not np.all(np.isfinite(r)):
            return np.inf, r
        return float(np.max(np.abs(r) / self.scale(y))), r

    # ---- the two phases ----------------------------------------------------
    def _propagate(self, residual, y, norm, r, patience):
        """Damped fixed-point sweeps, keeping the best point seen."""
        best, best_norm = y.copy(), norm
        stale = 0
        for _ in range(self.sweeps):
            if not np.all(np.isfinite(r)):
                break
            y = y + self.relax * r  # r = g(y) - y, so this is Picard
            norm, r = self._norm(residual, y)
            if norm < best_norm:
                best, best_norm, stale = y.copy(), norm, 0
                if norm <= self.ftol:
                    break
            else:
                stale += 1
                if stale >= patience:
                    break  # past the best sweep; drifting off it
        return best, best_norm

    def _newton(self, residual, y):
        """fsolve on the relative problem, then judge the answer by the
        scaled residual rather than by fsolve's own flag -- `ier` is
        overly conservative on well-conditioned systems and can report
        no progress while already sitting on a root."""
        from scipy.optimize import fsolve

        weight = self.scale(y)

        def scaled(z):
            return residual(z * weight) / weight

        z, _info, ier, msg = fsolve(
            scaled,
            y / weight,
            xtol=self.xtol,
            maxfev=self.maxfev,
            full_output=True,
        )
        y_sol = np.atleast_1d(z) * weight
        return y_sol, self._norm(residual, y_sol)[0], ier, msg

    def failure_message(self, norm, ier, msg):
        """The AlgebraicLoopError text. Overridden by domain solvers that
        can say something useful about *why* their loop misses."""
        return (
            f"algebraic loop failed to converge (max scaled residual "
            f"{norm:.3g} > {self.ftol:g}; ier={ier}): {msg.strip()}"
        )

    # ---- entry point -------------------------------------------------------
    def solve(self, residual, y0):
        y = np.atleast_1d(np.array(y0, dtype=float))
        if y.size == 0:
            return y

        norm, r = self._norm(residual, y)
        if norm <= self.ftol:
            return y  # the warm start is already the answer

        if self.sweeps:
            # a warm start has nothing to propagate: one unhelpful sweep
            # is enough to say so, where a cold one has to be waited out
            patience = self.patience if norm > self.patient_above else 1
            y, norm = self._propagate(residual, y, norm, r, patience)
            if norm <= self.ftol:
                return y

        y_sol, norm, ier, msg = self._newton(residual, y)
        if norm > self.ftol:
            raise AlgebraicLoopError(self.failure_message(norm, ier, msg))
        return y_sol


class System:
    def __init__(self, algebraic_solver: Optional[AlgebraicSolver] = None):
        self.blocks = []
        self.blocks_spec = {}
        self.block_order = []
        self.eval_plan = []  # output-pass plan: BlockData | AlgebraicGroup
        self.connections = []
        self.outnames = []
        self.exit_flag = False
        self.total_num_states = 0
        self.total_num_discrete = 0
        self.total_num_outputs = 0
        self.clocks = []
        self.events_spec = []  # (block, BlockData, adapted EventHandler)
        self.graph = None
        self.algebraic_solver = algebraic_solver or ScaledAlgebraicSolver()
        #: set by fuse(); Simulator integrates on it when present
        self._fused = None
        # SubSystems flattened by compile(): {sub: (in_map, out_map)},
        # kept so connections/lookups naming the sub still resolve
        self._expanded = {}
        # {block: {port: value}} forced output values, used by
        # analysis.trim/linearize to inject free inputs (None = off)
        self._output_override = None
        self._n_output_passes = 0
        self._n_algebraic_solves = 0
        self._n_algebraic_nfev = 0
        # block -> BlockData, filled by compile() (fast update lookups)
        self._data_of = {}
        # the SimulationResult of the most recent Simulator.run() on
        # this System, so results can be plotted straight from it
        self.last_result = None

    # ---- context manager: `with System() as sys:` auto-adds every block
    # instantiated inside the block (see Block.__init__) -------------------
    def __enter__(self):
        _ACTIVE_SYSTEMS.append(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        _ACTIVE_SYSTEMS.remove(self)
        return False

    # ---- plotting straight from the System (after a run) -----------------
    @property
    def result(self) -> "SimulationResult":
        """The most recent run's SimulationResult (None until run)."""
        return self.last_result

    def _require_result(self):
        if self.last_result is None:
            raise RuntimeError(
                "no results yet -- run a Simulator on this System "
                "first (e.g. Simulator(sys).run(...))"
            )
        return self.last_result

    def plot(self, *signals, ax=None, **kwargs):
        """Plot recorded signals from the last run on a matplotlib Axes
        (all channels when no signal is named). Accepts the same keys
        as SimulationResult.plot -- blocks, ports (block[i]), name
        strings, or channel indices:

            Simulator(sys).run(...)
            sys.plot()                 # every recorded signal
            sys.plot(plant, "ref")     # selected signals
            plt.show()
        """
        return self._require_result().plot(*signals, ax=ax, **kwargs)

    def __getitem__(self, key):
        """sys[key] -> a plottable handle for one recorded signal of the
        last run. `key` may be a channel index, a block-name string, a
        Block, or a port ref -- so `sys[0].plot()` plots output channel
        0 and `sys["plant"].plot()` plots that block."""
        res = self._require_result()
        if isinstance(key, (int, np.integer)):
            n = len(res.channels)
            if not (0 <= key < n):
                raise IndexError(f"channel {key} out of range (0..{n - 1})")
        return _SignalHandle(res, key)

    def add(self, blk):
        if blk in self.blocks_spec:
            raise ValueError(f"Registration failed: '{blk}' already exists.")

        idx_outputs = get_index(self.total_num_outputs, blk.num_outputs)
        idx_states = get_index(self.total_num_states, blk.num_states)
        idx_discrete = get_index(self.total_num_discrete, blk.num_discrete)

        spec = BlockSpec(
            blk,
            state_index=idx_states,
            discrete_index=idx_discrete,
            output_index=idx_outputs,
        )
        self.blocks_spec[blk] = spec
        self.blocks.append(blk)

        self.total_num_outputs += blk.num_outputs
        self.total_num_states += blk.num_states
        self.total_num_discrete += blk.num_discrete

        if blk.clock and blk.clock not in self.clocks:
            self.clocks.append(blk.clock)
        return blk

    def add_clock(self, clock):
        if clock not in self.clocks:
            self.clocks.append(clock)
        return clock

    def connect(self, output_blk, output_idx, input_blk, input_idx):
        """Wire output port(s) of one block to input port(s) of
        another. Ports may be scalars or equal-length lists (wired
        pairwise); a scalar broadcasts against a list:
            sys.connect(s1, [0, 1, 2], s2, [4, 5, 6])
            sys.connect(src, 0, sum3, [0, 1, 2])
        """
        if output_blk not in self.blocks_spec:
            raise WiringError(f"{output_blk} not in system")
        if input_blk not in self.blocks_spec:
            raise WiringError(f"{input_blk} not in system")
        for oi, ii in _expand_channel_lists(output_idx, input_idx):
            if not (0 <= oi < output_blk.num_outputs):
                raise WiringError(f"{output_blk.name} has no output port {oi}")
            if not (0 <= ii < input_blk.num_inputs):
                raise WiringError(f"{input_blk.name} has no input port {ii}")
            self.connections.append(Connection(output_blk, oi, input_blk, ii))

    def discard(self, blk):
        """Remove a block if registered (no error otherwise). Global
        indices are rebuilt from scratch at compile time, so the
        stale totals left here are harmless."""
        if blk in self.blocks_spec:
            self.blocks.remove(blk)
            del self.blocks_spec[blk]

    def feedback(
        self,
        forward,
        backward=None,
        sign=-1,
        forward_out=0,
        forward_in=0,
        backward_out=0,
        backward_in=0,
        name=None,
    ):
        """Close a standard feedback loop around `forward`, creating
        the auxiliary summing junction automatically:

            input ->(+/-)--> forward ---+--> output
                      ^                 |
                      +--- backward <---+

        backward=None gives unity feedback (the output wired straight
        back to the junction). sign=-1 (default) subtracts the fed-
        back signal (Sum '+-'); sign=+1 adds it (Sum '++').

        Returns a FeedbackLoop namedtuple whose .input / .output are
        PortRefs ready for further wiring, and .junction is the
        auto-created Sum block:

            loop = sys.feedback(plant, sensor)
            ref[0] >> loop.input
            y = result[loop.output]
        """
        from .math import Sum

        junction = Sum(
            signs=("+-" if sign < 0 else "++"), name=name or f"{forward.name}_fbsum"
        )
        for blk in (junction, forward, backward):
            if blk is not None and blk not in self.blocks_spec:
                self.add(blk)
        self.connect(junction, 0, forward, forward_in)
        if backward is not None:
            self.connect(forward, forward_out, backward, backward_in)
            self.connect(backward, backward_out, junction, 1)
        else:
            self.connect(forward, forward_out, junction, 1)
        return FeedbackLoop(
            input=PortRef(junction, in_index=0),
            output=PortRef(forward, out_index=forward_out),
            junction=junction,
            forward=forward,
            backward=backward,
        )

    # ---- deferred-wiring / auto-discovery machinery -----------------------
    def _has_connection(self, src, src_idx, dst, dst_idx):
        return any(
            c.output_block is src
            and c.output_index == src_idx
            and c.input_block is dst
            and c.input_index == dst_idx
            for c in self.connections
        )

    def _resolve_source(self, blk, idx):
        """Follow a (block, output port) through flattened SubSystems
        down to the atomic inner source."""
        while blk in self._expanded:
            out_map = self._expanded[blk][1]
            if idx not in out_map:
                raise WiringError(
                    f"subsystem '{blk.name}' output port {idx} has "
                    f"no map_output() entry"
                )
            blk, idx = out_map[idx]
        return blk, idx

    def _resolve_dests(self, blk, idx):
        """Follow a (block, input port) through flattened SubSystems;
        one boundary port may fan out to several inner inputs."""
        if blk not in self._expanded:
            return [(blk, idx)]
        in_map = self._expanded[blk][0]
        if idx not in in_map:
            raise WiringError(
                f"subsystem '{blk.name}' input port {idx} has no map_input() entry"
            )
        dests = []
        for b, i in in_map[idx]:
            dests.extend(self._resolve_dests(b, i))
        return dests

    def _convert_wires(self):
        """Auto-discovery: walk the '>>' wires attached to registered
        blocks, register every block reachable through them, and turn
        the wires into Connections (deduplicated). Returns True when
        anything changed."""
        changed = False
        progress = True
        while progress:
            progress = False
            for blk in list(self.blocks):
                for src, so, dst, di in list(blk._wires):
                    sb, si = self._resolve_source(src, so)
                    for db, dii in self._resolve_dests(dst, di):
                        for b in (sb, db):
                            if b not in self.blocks_spec:
                                self.add(b)
                                progress = True
                        if not self._has_connection(sb, si, db, dii):
                            self.connections.append(Connection(sb, si, db, dii))
                            progress = True
            if progress:
                changed = True
        return changed

    def _expand_subsystems(self):
        """Flatten every registered SubSystem: its inner blocks become
        ordinary system blocks and every connection touching one of
        its boundary ports is rewritten to the mapped inner port.
        Returns True when anything was expanded."""
        subs = [b for b in self.blocks if isinstance(b, SubSystem)]
        if not subs:
            return False
        for sub in subs:
            blocks, conns, in_map, out_map = sub.flatten()
            self._expanded[sub] = (in_map, out_map)
            self.discard(sub)
            for b in blocks:
                if b not in self.blocks_spec:
                    self.add(b)
            rewritten = []
            for c in self.connections:
                sb, si = self._resolve_source(c.output_block, c.output_index)
                for db, di in self._resolve_dests(c.input_block, c.input_index):
                    rewritten.append(Connection(sb, si, db, di))
            self.connections = rewritten
            for sb, si, db, di in conns:
                if not self._has_connection(sb, si, db, di):
                    self.connections.append(Connection(sb, si, db, di))
        return True

    def _reindex(self):
        """Re-register every block from scratch, preserving order, so
        global state/output indices are consistent after SubSystem
        expansion or block removal (a no-op re-derivation otherwise)."""
        blocks = self.blocks
        self.blocks = []
        self.blocks_spec = {}
        self.total_num_outputs = 0
        self.total_num_states = 0
        self.total_num_discrete = 0
        for blk in blocks:
            self.add(blk)

    def to_dict(self) -> dict:
        if not self.block_order:
            self.compile()
        return {
            "blocks": [b.get_config() for b in self.blocks],
            "connections": [
                {
                    "output_block": c.output_block.name,
                    "output_index": c.output_index,
                    "input_block": c.input_block.name,
                    "input_index": c.input_index,
                }
                for c in self.connections
            ],
        }

    def save_json(self, filepath: str):
        import json

        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=4)

    def compile(self):
        import networkx as nx

        # ---- 0. resolve deferred wiring --------------------------------
        # Convert '>>' wires into Connections, auto-registering blocks
        # reachable through them, and flatten SubSystems into their
        # inner blocks. Alternate the two until stable (expansion can
        # surface inner blocks whose wires discover further blocks),
        # then rebuild the global index maps.
        for _ in range(100):
            changed = self._convert_wires()
            changed = self._expand_subsystems() or changed
            if not changed:
                break
        self._reindex()

        # ---- 1. dependency graph for the OUTPUT pass -------------------
        # Edge src -> dst exists only when dst's output algebraically
        # needs its current input (direct feedthrough). Blocks whose
        # output ignores u (integrators, holds, sources) break the
        # chain, so feedback loops through them are legal. A cycle made
        # purely of feedthrough blocks IS an algebraic loop, but it is
        # no longer rejected here -- it is condensed into an
        # AlgebraicGroup below and resolved at runtime by
        # self.algebraic_solver (see _solve_group).
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(self.blocks)
        for conn in self.connections:
            if conn.input_block.has_direct_feedthrough:
                self.graph.add_edge(conn.output_block, conn.input_block)

        # ---- 2. resolve each block's input indices ----------------------
        # One pass over the connections, bucketed by their destination,
        # rather than a full scan of every connection for every block.
        # That inner scan was O(blocks x connections): on a 3000-block
        # chain it was nine million comparisons and most of compile()'s
        # runtime, and it grew quadratically while everything else in
        # here grew linearly.
        #
        # Connections keep their original order within each bucket, so a
        # port wired twice still ends up with the LAST connection, as
        # before.
        by_destination = {}
        for conn in self.connections:
            by_destination.setdefault(conn.input_block, []).append(conn)

        data_of = {}
        for blk in self.blocks:
            input_idx = [None] * blk.num_inputs
            for conn in by_destination.get(blk, ()):
                input_idx[conn.input_index] = self.blocks_spec[
                    conn.output_block
                ].output_index[conn.output_index]
            data_of[blk] = BlockData(
                blk,
                input_idx,
                self.blocks_spec[blk].state_index,
                self.blocks_spec[blk].output_index,
            )
        self._data_of = data_of

        # ---- 3. condense strongly-connected components -------------------
        # A singleton SCC with no self-loop is a plain block, evaluated
        # directly. Any other SCC (a real cycle, or a lone block that
        # feeds itself) becomes an AlgebraicGroup, solved as one unit.
        # The condensation is always a DAG, so this always succeeds.
        condensation = nx.condensation(self.graph)
        self.eval_plan = []
        self.block_order = []
        seen = set()

        def remember(data):
            if data.model not in seen:
                seen.add(data.model)
                self.block_order.append(data)

        for node in nx.topological_sort(condensation):
            members = condensation.nodes[node]["members"]
            if len(members) == 1 and not self.graph.has_edge(
                next(iter(members)), next(iter(members))
            ):
                (blk,) = members
                self.eval_plan.append(data_of[blk])
                remember(data_of[blk])
                continue

            # A candidate loop. The block graph says these blocks depend
            # on each other, but it cannot see *which* output needs
            # which input -- so ask at port level before believing it.
            order = self._port_order(members)
            if order is None:
                group_blocks = [data_of[blk] for blk in members]
                self.eval_plan.append(AlgebraicGroup(group_blocks))
                for data in group_blocks:
                    remember(data)
            else:
                for blk, ports in order:
                    data = data_of[blk]
                    self.eval_plan.append(
                        data
                        if len(ports) == blk.num_outputs
                        else PartialOutputs(data, tuple(ports))
                    )
                    remember(data)

        # ---- 4. collect events (adapted) with their block's indices ----
        self.events_spec = []
        for blk in self.blocks:
            for eh in blk._events_adapt:
                self.events_spec.append((blk, data_of[blk], eh))

        # one summary line per compile (cold path) -- lazy formatting
        if log_system.isEnabledFor(logging.DEBUG):
            n_loops = sum(1 for s in self.eval_plan if isinstance(s, AlgebraicGroup))
            log_system.debug(
                "compiled: %d blocks, %d states, %d outputs, "
                "%d clocks, %d events, %d algebraic loop(s)",
                len(self.blocks),
                self.total_num_states,
                self.total_num_outputs,
                len(self.clocks),
                len(self.events_spec),
                n_loops,
            )

        self.seed_algebraic_loops()
        # the plan just changed, so any fused form is out of date
        self._fused = None

        return self

    def seed_algebraic_loops(self):
        """Plant every block's `initial_output()` into the warm-start
        vector of the algebraic loop it belongs to, and return how many
        blocks contributed.

        Called at the end of `compile()`, which is the only place it can
        matter: compile builds fresh `AlgebraicGroup` objects, so there
        is never a converged `last_y` here to overwrite. Blocks that
        return None keep whatever the group already had, so a partially
        seeded loop is fine.
        """
        planted = 0
        for step in self.eval_plan:
            if not isinstance(step, AlgebraicGroup):
                continue
            width = sum(len(data.output_index) for data in step.blocks)
            y0 = (
                np.zeros(width)
                if step.last_y is None
                else np.asarray(step.last_y, dtype=float).copy()
            )
            pos = 0
            for data in step.blocks:
                n = len(data.output_index)
                guess = data.model.initial_output()
                if guess is not None:
                    guess = np.atleast_1d(np.asarray(guess, dtype=float))
                    if guess.size != n:
                        raise WiringError(
                            f"{data.model.name}.initial_output() returned "
                            f"{guess.size} values, expected {n}"
                        )
                    y0[pos : pos + n] = guess
                    planted += 1
                pos += n
            step.last_y = y0
        return planted

    def _port_order(self, members):
        """An evaluation order for a candidate loop, or None if it is real.

        Builds the dependency graph of the group's *output ports* --
        node `(block, port)`, edge when one port feeds an input another
        port actually needs -- and topologically sorts it. A cycle there
        is a genuine algebraic loop and this returns None, leaving the
        group exactly as it was. No cycle means the block graph was too
        coarse, and the order it returns evaluates the same blocks one
        port group at a time instead of solving them simultaneously.

        Only connections *inside* the group are considered: anything
        arriving from outside is already resolved before the group runs
        and cannot be part of a cycle within it.
        """
        import networkx as nx

        inside = set(members)
        patterns = {blk: blk.feedthrough_pattern() for blk in inside}

        graph = nx.DiGraph()
        for blk in inside:
            for port in range(blk.num_outputs):
                graph.add_node((blk, port))
        for conn in self.connections:
            src, dst = conn.output_block, conn.input_block
            if src not in inside or dst not in inside:
                continue
            for out_port in range(dst.num_outputs):
                if patterns[dst][out_port, conn.input_index]:
                    graph.add_edge((src, conn.output_index), (dst, out_port))

        if not nx.is_directed_acyclic_graph(graph):
            return None

        # merge runs of ports belonging to the same block, so a block
        # whose outputs happen to sort together is still evaluated once
        order = []
        for blk, port in nx.topological_sort(graph):
            if order and order[-1][0] is blk:
                order[-1][1].append(port)
            else:
                order.append((blk, [port]))
        log_system.debug(
            "port-level order broke a spurious loop over %s",
            ", ".join(blk.name for blk in inside),
        )
        return order

    def initial(self):
        x0 = np.zeros(self.total_num_states)
        for data in self.block_order:
            if data.model.has_states:
                x0[data.state_index] = data.model.initial()
        return x0

    def _local_input(self, data, out):
        """Local input vector u for a block (None if it has none);
        unconnected ports read as 0.0."""
        if data.model.num_inputs == 0:
            return None
        u = np.zeros(data.model.num_inputs)
        for i, idx in enumerate(data.input_index):
            if idx is not None:
                u[i] = out[idx]
        return u

    def _compute_outputs(self, t, x):
        """One pass over eval_plan (condensation order) filling the
        global output vector. Plain blocks are evaluated directly;
        AlgebraicGroups (loops) are resolved as one simultaneous
        system via self.algebraic_solver."""
        # one integer increment, on the hot path, so a run can say how
        # much of its cost was the diagram rather than the integrator
        self._n_output_passes += 1
        out = np.zeros(self.total_num_outputs)
        # hoisted: the override map is empty on every ordinary run, and
        # checking it per block cost a method call per block per pass
        for step in self.eval_plan:
            if isinstance(step, AlgebraicGroup):
                self._solve_group(step, t, x, out)
                continue

            data = step.data if isinstance(step, PartialOutputs) else step
            if not data.model.has_outputs:
                continue
            u = self._local_input(data, out)
            xb = x[data.state_index] if data.model.has_states else None
            values = np.atleast_1d(data.model.evaluate_output(t, xb, None, u))
            if isinstance(step, PartialOutputs):
                for port in step.ports:
                    out[data.output_index[port]] = values[port]
            else:
                out[data.output_index] = values
            self._apply_override(data, out)
        return out

    def _apply_override(self, data, out):
        """Force overridden output ports (analysis.trim/linearize)."""
        if self._output_override and data.model in self._output_override:
            for port_idx, val in self._output_override[data.model].items():
                out[data.output_index[port_idx]] = val

    def _solve_group(self, group, t, x, out):
        """Resolve one algebraic loop: find the output values for every
        block in `group` that are a simultaneous fixed point of their
        (mutually feedthrough) output maps. `out` is updated in place
        with the converged values."""
        idx = np.array([i for data in group.blocks for i in data.output_index])

        def residual(y):
            out[idx] = y
            for data in group.blocks:
                if data.model.has_outputs:
                    u = self._local_input(data, out)
                    xb = x[data.state_index] if data.model.has_states else None
                    out[data.output_index] = data.model.evaluate_output(t, xb, None, u)
                    # overridden ports must hold inside loops too
                    self._apply_override(data, out)
            return out[idx] - y

        y0 = group.last_y if group.last_y is not None else out[idx].copy()
        self._n_algebraic_solves += 1
        counted = self._counting_residual(residual)
        y_sol = np.asarray(self.algebraic_solver.solve(counted, y0))
        residual(y_sol)  # leave `out` at the converged values
        group.last_y = y_sol.copy()

    def output(self, t, x):
        return self._compute_outputs(t, x)

    def derivative(self, t, x):
        # FIX: outputs are now completed BEFORE any derivative is taken.
        # The topological order only guarantees the *output* pass;
        # derivative() may legally read u from non-feedthrough upstream
        # blocks, so it must run against the finished output vector.
        out = self._compute_outputs(t, x)
        dx = np.zeros(self.total_num_states)
        for data in self.block_order:
            if data.model.has_states:
                model = data.model
                xb = x[data.state_index]
                u = self._local_input(data, out)
                rhs = model.evaluate_derivative(t, xb, None, u)
                # a block with a mass matrix returns the right-hand side
                # of M dx/dt = rhs, not dx/dt itself
                if model.has_mass_matrix:
                    rhs = model.solve_mass(t, xb, u, rhs)
                dx[data.state_index] = rhs
        return dx

    def mass_matrix(self, t, x):
        """The assembled M of `M dx/dt = rhs`, as a dense (n, n) array.

        Blocks own disjoint slices of the state vector, so M is block
        diagonal by construction and `derivative()` never assembles it
        -- it solves each block's small system in place. This is here
        for inspection, for analysis code that wants the matrix, and
        for `validate_mass_matrices`.
        """
        n = self.total_num_states
        M = np.eye(n)
        out = None
        for data in self.block_order:
            model = data.model
            if not (model.has_states and model.has_mass_matrix):
                continue
            if out is None:
                out = self._compute_outputs(t, x)
            block = np.atleast_2d(
                np.asarray(
                    model._evaluate_mass_adapt(
                        t, x[data.state_index], None, self._local_input(data, out)
                    ),
                    dtype=float,
                )
            )
            want = (model.num_states, model.num_states)
            if block.shape != want:
                raise MassMatrixError(
                    f"{model.name}.mass_matrix() returned shape "
                    f"{block.shape}, expected {want}"
                )
            M[np.ix_(data.state_index, data.state_index)] = block
        return M

    def validate_mass_matrices(self, t, x, cond_limit=1e12):
        """Check every block's mass matrix at one point, so a singular
        or badly scaled M is reported by name before the run instead of
        as a LinAlgError somewhere inside the solver."""
        out = None
        for data in self.block_order:
            model = data.model
            if not (model.has_states and model.has_mass_matrix):
                continue
            if out is None:
                out = self._compute_outputs(t, x)
            block = np.atleast_2d(
                np.asarray(
                    model._evaluate_mass_adapt(
                        t, x[data.state_index], None, self._local_input(data, out)
                    ),
                    dtype=float,
                )
            )
            want = (model.num_states, model.num_states)
            if block.shape != want:
                raise MassMatrixError(
                    f"{model.name}.mass_matrix() returned shape "
                    f"{block.shape}, expected {want}"
                )
            cond = np.linalg.cond(block)
            if not np.isfinite(cond) or cond > cond_limit:
                raise MassMatrixError(
                    f"{model.name}.mass_matrix() is singular or badly "
                    f"conditioned at t={t:g} (cond = {cond:.3g}). A "
                    f"singular mass matrix makes the model a DAE, which "
                    f"needs an implicit solver scipy does not provide; "
                    f"model the algebraic equations as a feedthrough loop "
                    f"and keep the states differential."
                )

    def fuse(self, cse=True):
        """Collapse the whole diagram into one expression per state and
        per output, compiled to numpy (see `khimsim.fusion`).

        A step then costs one call rather than one per block, and the
        expressions differentiate, so the implicit solvers get an exact
        Jacobian instead of a finite-differenced one. The result is
        remembered on the system: `Simulator` uses it from then on.

        A clocked block is not written down but HELD: it becomes the cut
        between regions, and its output enters the fused expressions as
        a parameter the engine rebinds at each tick (see
        `khimsim.fusion`).

        Raises `FusionError`, naming the block or the feature, when the
        diagram cannot be written down -- a nonlinear algebraic loop, an
        event, a tick handler, a table lookup.
        """
        from .fusion import fuse

        return fuse(self, cse=cse)

    def jacobian_sparsity(self, sparse=False):
        """Boolean (n_states x n_states) structure of df/dx.

        `S[i, j]` is True when `dx[i]` may depend on `x[j]`. Read off
        the wiring rather than measured: a block's output depends on
        its own states (when `output()` declares `x`) and, if the block
        has direct feedthrough, on everything its inputs depend on; a
        block's derivative depends on its own states (when
        `derivative()` declares `x`) and on its inputs' dependencies
        (when it declares `u`). One pass over the compiled evaluation
        order propagates all of it, so this costs a single walk of the
        diagram, on a working set of n_outputs x n_states bits (a few
        MB at a couple of thousand states, milliseconds to fill).

        The pattern is deliberately a *superset* of the true structure.
        Granularity is the block: if one of a block's outputs needs a
        state, all of them are marked as needing it. An implicit solver
        needs the error in that direction -- an extra entry only wastes
        a little work, a missing one would silently corrupt the
        Jacobian.

        ScipySolver hands this to `solve_ivp` for the implicit methods
        (BDF, Radau), where it turns an n-column finite-difference
        Jacobian into a few grouped columns plus a sparse LU. The
        explicit methods never form a Jacobian and ignore it.

        The one assumption is that blocks obey the framework contract
        and reach the continuous state only through the declared `x`
        parameter. A block that smuggles state in some other way -- a
        value cached on `self` between calls -- is invisible here; pass
        `ScipySolver(use_sparsity=False)` if you have one.

        `sparse=True` returns a `scipy.sparse` CSR matrix instead of a
        dense array. The dense form is one BYTE per entry, so it is
        n^2 bytes whatever the structure: 4 MB at 2,000 states for a
        pattern with 2,000 nonzeros, 200 MB at 10,000, 20 GB at 100,000.
        The default stays dense because it is convenient to look at and
        every existing caller expects it; `ScipySolver` asks for the
        sparse form, and `solve_ivp` accepts it directly.

        Either way the pattern is now BUILT sparsely -- see `_bitset`.
        """
        from scipy.sparse import csr_matrix

        if not self.block_order:
            self.compile()

        n = self.total_num_states
        if n == 0:
            return (
                csr_matrix((0, 0), dtype=bool)
                if sparse
                else np.zeros((0, 0), dtype=bool)
            )

        # dep[o] -- the states global output channel o can depend on, as
        # a bitset. This used to be an (n_outputs x n_states) bool array,
        # which is the peak memory of the whole routine and is quadratic
        # in a model whose actual dependencies are usually linear.
        dep = [0] * self.total_num_outputs
        # one bitset per global state row of df/dx
        state_rows = [0] * n

        for step in self.eval_plan:
            if isinstance(step, AlgebraicGroup):
                # A loop is solved as one simultaneous system, so all of
                # its outputs share one dependency set: the states of
                # the member blocks, plus whatever enters from outside.
                inner = {i for data in step.blocks for i in data.output_index}
                acc = 0
                for data in step.blocks:
                    if data.model.has_states:
                        acc |= _bitset(data.state_index)
                    for idx in data.input_index:
                        if idx is not None and idx not in inner:
                            acc |= dep[idx]
                for data in step.blocks:
                    for out_idx in data.output_index:
                        dep[out_idx] = acc
                continue

            data = step.data if isinstance(step, PartialOutputs) else step
            model = data.model
            if not model.has_outputs:
                continue
            # a block split across two steps fills each half where it
            # appears, so the rows written here are only its own ports
            written = (
                step.ports
                if isinstance(step, PartialOutputs)
                else range(model.num_outputs)
            )

            pattern = _check_pattern(
                model, model.output_pattern(), model.num_outputs, "output_pattern"
            )
            if pattern is None:
                acc = 0
                if model.has_states and _declares(model._evaluate_output_adapt, "x"):
                    acc |= _bitset(data.state_index)
                if model.has_direct_feedthrough:
                    for idx in data.input_index:
                        if idx is not None:
                            acc |= dep[idx]
                rows = [acc] * model.num_outputs
            else:
                rows = _rows_from_pattern(
                    pattern, data.state_index, data.input_index, dep, n
                )
            for port in written:
                dep[data.output_index[port]] = rows[port]

        for data in self.block_order:
            model = data.model
            if not model.has_states:
                continue

            pattern = _check_pattern(
                model,
                model.derivative_pattern(),
                model.num_states,
                "derivative_pattern",
            )
            if pattern is None:
                acc = 0
                if _declares(model._evaluate_derivative_adapt, "x"):
                    acc |= _bitset(data.state_index)
                if _declares(model._evaluate_derivative_adapt, "u"):
                    for idx in data.input_index:
                        if idx is not None:
                            acc |= dep[idx]
                rows = [acc] * model.num_states
            else:
                rows = _rows_from_pattern(
                    pattern, data.state_index, data.input_index, dep, n
                )

            if model.has_mass_matrix:
                # dx/dt = M^-1 rhs mixes every row of the block into
                # every other, and M itself may depend on x and u
                merged = 0
                for row in rows:
                    merged |= row
                mass = model._evaluate_mass_adapt
                if _declares(mass, "x"):
                    merged |= _bitset(data.state_index)
                if _declares(mass, "u"):
                    for idx in data.input_index:
                        if idx is not None:
                            merged |= dep[idx]
                rows = [merged] * model.num_states

            for local, global_row in enumerate(data.state_index):
                state_rows[int(global_row)] = rows[local]

        # ---- assemble --------------------------------------------------
        # One row at a time, so the only n-sized temporary alive at once
        # is a single unpacked row rather than the whole matrix.
        indptr = np.zeros(n + 1, dtype=np.intp)
        columns = []
        for row in range(n):
            cols = _bitset_columns(state_rows[row], n)
            columns.append(cols)
            indptr[row + 1] = indptr[row] + cols.size
        indices = np.concatenate(columns) if columns else np.empty(0, dtype=np.intp)
        data_values = np.ones(indices.size, dtype=bool)
        matrix = csr_matrix((data_values, indices, indptr), shape=(n, n), dtype=bool)
        return matrix if sparse else matrix.toarray()

    def update_blocks(self, blks, t, x):
        # through the adapter, so update() may declare any of (t, x, xd, u)
        #
        # `x` here is the GLOBAL state vector; a block's update() must be
        # handed its own slice, exactly as output() and derivative() are.
        # Passing the global vector meant a block declaring update(t, x)
        # read whatever happened to sit at x[0] -- another block's state
        # -- and the more states in the diagram the more wrong it got.
        out = self._compute_outputs(t, x)
        for blk in blks:
            data = self._data_of.get(blk)
            if data is None:
                blk.evaluate_update(t, None, None, None)
            else:
                u = self._local_input(data, out)
                xb = x[data.state_index] if data.model.has_states else None
                blk.evaluate_update(t, xb, None, u)

    def get_events_list(self):
        """Events in the solve_ivp format: callables event(t, X) with
        .terminal / .direction attributes, built from each block's
        adapted EventHandlers and its global index mapping.

        (This is the working version of the old generate_track_event.)
        """
        all_events = []
        for blk, data, eh in self.events_spec:
            # A guard that never declares `u` cannot depend on any
            # output, so computing the whole diagram's outputs to hand it
            # one it will not read is pure waste -- and the solver calls
            # these on every trial step of every region. `param_names`
            # comes from the same adapter that decides how the guard is
            # called, so this asks the guard itself rather than guessing.
            #
            # The default is `("u",)` when an adapter has no param_names:
            # unknown means assume it is needed.
            #
            # This does change one thing. Skipping the output pass means
            # a block whose output() has a side effect -- an UNBOUND
            # `sources.Random`, which redraws on every evaluation -- is
            # no longer advanced by a state-only guard's callbacks. Such
            # a source is already at the mercy of the solver's probe
            # pattern (its own docstring says so, and says to bind a
            # clock); this changes which pattern, not whether there is
            # one.
            needs_outputs = "u" in getattr(eh.event, "param_names", ("u",))

            def event_function(t, X, data=data, eh=eh, needs_outputs=needs_outputs):
                if needs_outputs:
                    out = self._compute_outputs(t, X)
                    u = self._local_input(data, out)
                else:
                    u = None
                xb = X[data.state_index] if data.model.has_states else []
                return eh.event(t, xb, None, u)

            event_function.terminal = True
            event_function.direction = eh.direction
            all_events.append(event_function)
        return all_events

    def _counting_residual(self, residual):
        """Wrap a loop residual so its evaluations are counted.

        The algebraic solvers are pluggable and none of them reports how
        hard it worked, so the count is taken where the engine can see
        it: on the function the solver calls.
        """

        def counted(y):
            self._n_algebraic_nfev += 1
            return residual(y)

        return counted

    def reset_stats(self):
        """Zero the engine's own counters. Called once per run.

        Counters only -- the compiled output plan is not state, it is
        the compiled diagram, and clearing it here emptied it right
        before every run.
        """
        self._n_output_passes = 0
        self._n_algebraic_solves = 0
        self._n_algebraic_nfev = 0

    def initialize(self):
        self.reset_stats()
        for blk in self.blocks:
            blk.initialize()

    def finish(self):
        """Release what initialize() acquired, for every block.

        This runs from a `finally`, which means it can run while an
        exception is already on its way out -- and often while
        initialization only got part way, so some blocks were never
        started. It therefore tries every block and RAISES NOTHING: a
        failure to clean up must not replace the error that caused the
        run to fail, and one block's bad `finish()` must not stop the
        rest being released.
        """
        for blk in self.blocks:
            try:
                blk.finish()
            except Exception:  # noqa: BLE001 - cleanup must not mask the cause
                log_sim.exception("%s.finish() failed; continuing", blk.name)

    def info(self):
        msg = ""
        msg += "\nMetadata\n"
        msg += "========\n"
        msg += f"\ttotal_num_outputs: {self.total_num_outputs}\n"
        msg += f"\ttotal_num_states: {self.total_num_states}\n"
        msg += f"\ttotal_num_discrete: {self.total_num_discrete}\n"

        msg += "\nBlocks (evaluation order)\n"
        msg += "=========================\n"
        for data in self.block_order:
            spec = self.blocks_spec[data.model]
            msg += f"\t{data.model} {spec}\n"

        msg += "\nAlgebraic Loops\n"
        msg += "===============\n"
        loops = [s for s in self.eval_plan if isinstance(s, AlgebraicGroup)]
        if not loops:
            msg += "\t(none)\n"
        else:
            for i, grp in enumerate(loops):
                names = ", ".join(d.model.name for d in grp.blocks)
                msg += (
                    f"\t[{i}] {{{names}}} solved by "
                    f"{type(self.algebraic_solver).__name__}\n"
                )

        msg += "\nConnections\n"
        msg += "===========\n"
        for conn in self.connections:
            global_idx = self.blocks_spec[conn.output_block].output_index[
                conn.output_index
            ]
            msg += (
                f"\t{conn.output_block.name}[{conn.output_index}] "
                f"({global_idx}) >> "
                f"{conn.input_block.name}[{conn.input_index}]\n"
            )

        msg += "\nOutputs\n"
        msg += "=======\n"
        out = {}
        for blk, blk_data in self.blocks_spec.items():
            for counter, idx in enumerate(blk_data.output_index):
                out[idx] = namedtuple("OutputData", ["block", "index"])(blk, counter)
        for idx in range(self.total_num_outputs):
            msg += f"\t{idx} {out[idx].block.name}[{out[idx].index}] {out[idx].block.outputs[out[idx].index]}\n"

        msg += "\nStates\n"
        msg += "=======\n"
        out = {}
        for blk, blk_data in self.blocks_spec.items():
            for counter, idx in enumerate(blk_data.state_index):
                out[idx] = namedtuple("StateData", ["block", "index"])(blk, counter)
        for idx in range(self.total_num_states):
            msg += f"\t{idx} {out[idx].block.name}[{out[idx].index}] {out[idx].block.states[out[idx].index]}\n"

        msg += "\nEvents\n"
        msg += "======\n"
        for blk, data, eh in self.events_spec:
            msg += f"\t{blk.name}: {eh.name} (direction={eh.direction})\n"

        msg += "\nClocks\n"
        msg += "======\n"
        for c in self.clocks:
            msg += f"{c.name}: {len(c.blocks)} bound block(s)\n"

        msg += "\nGraph\n"
        msg += "=====\n"
        msg += "\tNodes:" + str(self.graph.nodes()) + "\n"
        msg += "\tEdges:" + str(self.graph.edges()) + "\n"
        msg += "\tAdjacency:" + str(dict(self.graph.adjacency())) + "\n"

        return msg

    def svg(self, outputs: Optional[list] = None, style: Optional[dict] = None) -> str:
        """
        Generates an SVG block diagram of the compiled system.
        Uses a topological layering layout and orthogonal routing.
        """
        if not self.block_order:
            self.compile()

        # Merge custom style configuration
        default_style = {
            "margin_x": 60,
            "margin_y": 60,
            "box_width": 130,
            "box_height": 65,
            "col_spacing": 110,
            "row_spacing": 55,
            "border_radius": 6,
            "stroke_width_signal": 2,
            "stroke_width_block": 2,
            "stroke_color_signal": "#475569",
            "grid_color": "#f1f5f9",
            "bg_color": "#ffffff",
            "text_color": "#1e293b",
            "muted_text_color": "#64748b",
            "shadow_opacity": 0.08,
            "font_family": "system-ui, -apple-system, sans-serif",
            "font_size_title": 11,
            "font_size_class": 9,
            "font_size_label": 10,
            "font_weight_title": "bold",
            "font_weight_label": "bold",
            "colors": {
                "sources": "#2563eb",
                "continuous": "#9333ea",
                "discrete": "#ea580c",
                "discontinuities": "#dc2626",
                "math": "#475569",
            },
        }
        cfg = default_style.copy()
        if style is not None:
            for k, v in style.items():
                if isinstance(v, dict) and k in cfg and isinstance(cfg[k], dict):
                    cfg[k] = {**cfg[k], **v}
                else:
                    cfg[k] = v

        output_ports = []
        if outputs is not None:
            for item in outputs:
                if isinstance(item, tuple):
                    blk, port_idx = item
                else:
                    blk, port_idx = item, 0
                output_ports.append((blk, port_idx))

        import collections

        # Calculate columns (topological level) using DFS to break feedback loops
        levels = {blk: 0 for blk in self.blocks}
        visited = set()
        path = set()

        def dfs(node, current_level):
            levels[node] = max(levels[node], current_level)
            visited.add(node)
            path.add(node)
            for conn in self.connections:
                if conn.output_block == node:
                    succ = conn.input_block
                    if succ in path:
                        # Feedback loop detected; skip to avoid infinite push
                        continue
                    dfs(succ, current_level + 1)
            path.remove(node)

        # Start from sources (blocks with no incoming connections)
        incoming = {blk: 0 for blk in self.blocks}
        for conn in self.connections:
            incoming[conn.input_block] += 1

        sources = [blk for blk in self.blocks if incoming[blk] == 0]
        for src in sources:
            dfs(src, 0)

        # Handle any remaining nodes in cycles that don't have paths from sources
        for blk in self.blocks:
            if blk not in visited:
                dfs(blk, 0)

        # Identify feedback path blocks (blocks in feedback loop going back to secondary Sum ports)
        feedback_blocks = set()
        for conn in self.connections:
            if conn.input_block.__class__.__name__ == "Sum" and conn.input_index >= 1:
                curr = conn.output_block
                while curr is not None and curr not in feedback_blocks:
                    if curr.__class__.__name__ in (
                        "Step",
                        "Sine",
                        "Constant",
                        "Sum",
                        "Integrator",
                        "SecondOrderIntegrator",
                    ):
                        break
                    feedback_blocks.add(curr)
                    prev = None
                    for c in self.connections:
                        if c.input_block == curr:
                            prev = c.output_block
                            break
                    curr = prev

        # Group forward blocks by level to layout the main path
        col_blocks = collections.defaultdict(list)
        for blk in self.blocks:
            if blk not in feedback_blocks:
                col_blocks[levels[blk]].append(blk)

        box_width = cfg["box_width"]
        box_height = cfg["box_height"]
        col_spacing = cfg["col_spacing"]
        row_spacing = cfg["row_spacing"]

        col_width = box_width + col_spacing
        row_height = box_height + row_spacing
        margin_x = cfg["margin_x"]
        margin_y = cfg["margin_y"]

        coords = {}
        blk_rows = {blk: 0 for blk in self.blocks}

        # Layout forward blocks at row 0
        for col, blks in col_blocks.items():
            for row_idx, blk in enumerate(blks):
                x = col * col_width + margin_x
                y = row_idx * row_height + margin_y
                coords[blk] = (x, y)
                blk_rows[blk] = row_idx

        # Lay out feedback blocks below, ordered by feedback loop span
        fb_spans = {}
        fb_connections = {}
        for fb_blk in feedback_blocks:
            plant_blk = None
            for c in self.connections:
                if c.input_block == fb_blk:
                    plant_blk = c.output_block
                    break
            sum_blk = None
            for c in self.connections:
                if c.output_block == fb_blk:
                    sum_blk = c.input_block
                    break
            if plant_blk and sum_blk:
                span = levels[plant_blk] - levels[sum_blk]
                fb_spans[fb_blk] = span
                fb_connections[fb_blk] = (sum_blk, plant_blk)

        sorted_fb = sorted(fb_spans.keys(), key=lambda b: fb_spans[b])
        for idx, fb_blk in enumerate(sorted_fb):
            sum_blk, plant_blk = fb_connections[fb_blk]
            col = (levels[sum_blk] + levels[plant_blk]) / 2
            row = idx + 1
            levels[fb_blk] = col
            blk_rows[fb_blk] = row
            x = col * col_width + margin_x
            y = row * row_height + margin_y
            coords[fb_blk] = (x, y)

        # Compute SVG canvas size
        max_col = max(levels.values()) if levels else 0
        max_row = max(blk_rows.values()) if blk_rows else 0
        svg_width = int((max_col + 1) * col_width + margin_x)
        svg_height = int((max_row + 1) * row_height + margin_y + 40)

        # Color classification helper
        def get_blk_color(b):
            if b.name in cfg["colors"]:
                return cfg["colors"][b.name]
            cls_name = b.__class__.__name__
            if cls_name in cfg["colors"]:
                return cfg["colors"][cls_name]
            mod = b.__class__.__module__
            for key, color in cfg["colors"].items():
                if key in mod:
                    return color
            return cfg["colors"].get("math", "#475569")

        # Port coordinates helper
        def get_port_pos(b, p_type, p_idx):
            left, top = coords[b]
            if b.__class__.__name__ == "Sum":
                cx = left + box_width / 2
                cy = top + box_height / 2
                r = 20
                if p_type == "out":
                    return cx + r, cy
                else:
                    if p_idx == 0:
                        return cx - r, cy
                    elif p_idx == 1:
                        return cx, cy + r
                    else:
                        return cx, cy - r
            elif b in feedback_blocks:
                # Reverse port side for right-to-left flow!
                n_ports = b.num_outputs if p_type == "out" else b.num_inputs
                dy = (p_idx + 1) * (box_height / (n_ports + 1))
                if p_type == "out":
                    return left, top + dy  # output on the left
                else:
                    return left + box_width, top + dy  # input on the right
            else:
                n_ports = b.num_outputs if p_type == "out" else b.num_inputs
                dy = (p_idx + 1) * (box_height / (n_ports + 1))
                if p_type == "out":
                    return left + box_width, top + dy
                else:
                    return left, top + dy

        # Start building SVG string
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_width}" height="{svg_height}" viewBox="0 0 {svg_width} {svg_height}" style="background-color: {cfg["bg_color"]};">',
            "  <defs>",
            '    <pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse">',
            f'      <circle cx="2" cy="2" r="1" fill="{cfg["grid_color"]}" />',
            "    </pattern>",
            '    <filter id="shadow" x="-15%" y="-15%" width="130%" height="130%">',
            f'      <feDropShadow dx="2" dy="2" stdDeviation="3" flood-opacity="{cfg["shadow_opacity"]}" />',
            "    </filter>",
            '    <marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
            f'      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{cfg["stroke_color_signal"]}" />',
            "    </marker>",
            "  </defs>",
            '  <rect width="100%" height="100%" fill="url(#grid)" />',
        ]

        # Draw connections (lines and arrows) first so they go behind blocks
        for conn in self.connections:
            p_src = get_port_pos(conn.output_block, "out", conn.output_index)
            p_dst = get_port_pos(conn.input_block, "in", conn.input_index)

            if conn.input_block in feedback_blocks:
                # Feedback Input connection (e.g. Plant -> Sensor): routes down/right and left
                # source is on right of plant, destination is on right of sensor
                x_mid = p_src[0] + 15
                path_d = f"M {p_src[0]} {p_src[1]} L {x_mid} {p_src[1]} L {x_mid} {p_dst[1]} L {p_dst[0]} {p_dst[1]}"
            elif conn.output_block in feedback_blocks:
                # Feedback Output connection (e.g. Sensor -> Sum): routes left and up/down
                # source is on left of sensor, destination is on bottom/top of Sum
                path_d = f"M {p_src[0]} {p_src[1]} L {p_dst[0]} {p_src[1]} L {p_dst[0]} {p_dst[1]}"
            else:
                # Standard Forward connection
                if p_src[0] < p_dst[0]:
                    x_mid = (p_src[0] + p_dst[0]) / 2
                    path_d = f"M {p_src[0]} {p_src[1]} L {x_mid} {p_src[1]} L {x_mid} {p_dst[1]} L {p_dst[0]} {p_dst[1]}"
                    # Draw output port metadata label if present (only on forward lines)
                    port_obj = conn.output_block.outputs[conn.output_index]
                    if port_obj and getattr(port_obj, "name", None):
                        label_x = p_src[0] + 8
                        label_y = p_src[1] - 5
                        lines.append(
                            f'  <text x="{label_x}" y="{label_y}" font-size="{cfg["font_size_class"]}px" font-family="{cfg["font_family"]}" fill="{cfg["muted_text_color"]}">{port_obj.name}</text>'
                        )
                else:
                    # General feedback routing (fallback)
                    x_right = p_src[0] + 20
                    x_left = p_dst[0] - 20
                    y_bypass = max(p_src[1], p_dst[1]) + 45
                    path_d = f"M {p_src[0]} {p_src[1]} L {x_right} {p_src[1]} L {x_right} {y_bypass} L {x_left} {y_bypass} L {x_left} {p_dst[1]} L {p_dst[0]} {p_dst[1]}"

            # Draw the line
            lines.append(
                f'  <path d="{path_d}" fill="none" stroke="{cfg["stroke_color_signal"]}" stroke-width="{cfg["stroke_width_signal"]}" marker-end="url(#arrow)" />'
            )

            # Draw output port metadata label for feedback blocks if present
            if conn.output_block in feedback_blocks:
                port_obj = conn.output_block.outputs[conn.output_index]
                if port_obj and getattr(port_obj, "name", None):
                    label_x = p_src[0] - 15
                    label_y = p_src[1] - 5
                    lines.append(
                        f'  <text x="{label_x}" y="{label_y}" font-size="{cfg["font_size_class"]}px" font-family="{cfg["font_family"]}" fill="{cfg["muted_text_color"]}" text-anchor="end">{port_obj.name}</text>'
                    )

            # Draw sum block sign if destination is a Sum block
            if conn.input_block.__class__.__name__ == "Sum":
                # Get sign
                signs = getattr(conn.input_block, "signs", [])
                if conn.input_index < len(signs):
                    sign = signs[conn.input_index]
                    # position sign relative to target port
                    if conn.input_index == 0:  # left input
                        sign_x, sign_y = p_dst[0] - 10, p_dst[1] - 5
                    elif conn.input_index == 1:  # bottom input
                        sign_x, sign_y = p_dst[0] + 5, p_dst[1] + 12
                    else:  # top input
                        sign_x, sign_y = p_dst[0] + 5, p_dst[1] - 8
                    lines.append(
                        f'  <text x="{sign_x}" y="{sign_y}" font-size="{cfg["font_size_label"]}px" font-weight="{cfg["font_weight_label"]}" font-family="{cfg["font_family"]}" fill="{cfg["stroke_color_signal"]}" text-anchor="middle">{sign}</text>'
                    )

        # Draw blocks
        for blk in self.blocks:
            left, top = coords[blk]
            color = get_blk_color(blk)

            if blk.__class__.__name__ == "Sum":
                cx = left + box_width / 2
                cy = top + box_height / 2
                r = 20
                # Circle for Summing block
                lines.append(
                    f'  <circle cx="{cx}" cy="{cy}" r="{r}" fill="{cfg["bg_color"]}" stroke="{color}" stroke-width="{cfg["stroke_width_block"]}" filter="url(#shadow)" />'
                )
                lines.append(
                    f'  <text x="{cx}" y="{cy + 4}" font-size="15px" font-weight="bold" font-family="{cfg["font_family"]}" text-anchor="middle" fill="{cfg["text_color"]}">Σ</text>'
                )
                lines.append(
                    f'  <text x="{cx}" y="{cy - r - 8}" font-size="{cfg["font_size_label"]}px" font-weight="{cfg["font_weight_label"]}" font-family="{cfg["font_family"]}" text-anchor="middle" fill="{cfg["text_color"]}">{blk.name}</text>'
                )
            else:
                # Rectangle for normal block
                lines.append(
                    f'  <rect x="{left}" y="{top}" width="{box_width}" height="{box_height}" rx="{cfg["border_radius"]}" ry="{cfg["border_radius"]}" fill="{cfg["bg_color"]}" stroke="{color}" stroke-width="{cfg["stroke_width_block"]}" filter="url(#shadow)" />'
                )

                # Text: Block Name (bold)
                text_y1 = top + 26
                lines.append(
                    f'  <text x="{left + box_width / 2}" y="{text_y1}" font-size="{cfg["font_size_title"]}px" font-weight="{cfg["font_weight_title"]}" font-family="{cfg["font_family"]}" text-anchor="middle" fill="{cfg["text_color"]}">{blk.name}</text>'
                )

                # Text: Class Name (smaller, lighter)
                text_y2 = top + 42
                lines.append(
                    f'  <text x="{left + box_width / 2}" y="{text_y2}" font-size="{cfg["font_size_class"]}px" font-family="{cfg["font_family"]}" text-anchor="middle" fill="{cfg["muted_text_color"]}">{blk.__class__.__name__}</text>'
                )

        # Draw external output arrows pointing to the right
        for blk, port_idx in output_ports:
            if blk in coords:
                p_src = get_port_pos(blk, "out", port_idx)
                x_src, y_src = p_src
                x_dst = x_src + 45
                path_d = f"M {x_src} {y_src} L {x_dst} {y_src}"
                lines.append(
                    f'  <path d="{path_d}" fill="none" stroke="{cfg["stroke_color_signal"]}" stroke-width="{cfg["stroke_width_signal"]}" marker-end="url(#arrow)" />'
                )

                # Draw label above output arrow
                port_obj = blk.outputs[port_idx]
                port_name = getattr(port_obj, "name", "") or "y"
                label_x = x_src + 20
                label_y = y_src - 5
                lines.append(
                    f'  <text x="{label_x}" y="{label_y}" font-size="{cfg["font_size_label"]}px" font-weight="{cfg["font_weight_label"]}" font-family="{cfg["font_family"]}" fill="{cfg["stroke_color_signal"]}" text-anchor="middle">{port_name}</text>'
                )

        lines.append("</svg>")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# SubSystem: a reusable composite block, flattened away at compile time
# --------------------------------------------------------------------------
class SubSystem(Block):
    """
    A group of blocks with internal wiring, exposed to the outer System
    as a single Block with declared input/output ports. When the outer
    System compiles, every SubSystem is FLATTENED: its inner blocks
    become ordinary system blocks and the boundary ports are spliced
    away -- there is no runtime indirection or overhead.

    The intended reuse pattern is subclassing, so each instance builds a
    FRESH set of inner blocks (block objects cannot be shared between
    two running systems):

        class Stage(SubSystem):
            def __init__(self, name=None):
                super().__init__(num_inputs=1, num_outputs=1, name=name)
                g = self.add(Gain(2.0))
                f = self.add(TransferFunction([1.0], [0.5, 1.0]))
                self.connect(g, 0, f, 0)
                self.map_input(0, g, 0)     # outer u0 -> gain input
                self.map_output(0, f, 0)    # filter out -> outer y0

        sys.add(Stage(name="s1")); sys.add(Stage(name="s2"))
        sys.connect(src, 0, s1, 0); sys.connect(s1, 0, s2, 0)

    SubSystems nest (a SubSystem may contain SubSystems) and support
    the same '>>' wiring as any Block on their boundary ports.
    """

    def __init__(
        self, num_inputs=0, num_outputs=0, name=None, inputs=None, outputs=None
    ):
        super().__init__(
            num_inputs=num_inputs,
            num_outputs=num_outputs,
            name=name,
            inputs=inputs,
            outputs=outputs,
        )
        self.sub_blocks = []
        self.sub_connections = []
        self.in_map = {}  # outer input port  -> [(inner_blk, port), ...]
        self.out_map = {}  # outer output port -> (inner_blk, port)

    def add(self, blk):
        # a `with System():` context may have auto-registered the
        # inner block on creation; it belongs to this subsystem, so
        # reclaim it from any active context system
        for ctx in _ACTIVE_SYSTEMS:
            ctx.discard(blk)
        if blk in self.sub_blocks:
            raise ValueError(f"'{blk}' already in subsystem {self.name}")
        self.sub_blocks.append(blk)
        return blk

    def connect(self, output_blk, output_idx, input_blk, input_idx):
        """Wire inner blocks; ports may be scalars or equal-length
        lists (a scalar broadcasts against a list), exactly like
        System.connect()."""
        for oi, ii in _expand_channel_lists(output_idx, input_idx):
            if not (0 <= oi < output_blk.num_outputs):
                raise WiringError(f"{output_blk.name} has no output port {oi}")
            if not (0 <= ii < input_blk.num_inputs):
                raise WiringError(f"{input_blk.name} has no input port {ii}")
            self.sub_connections.append(Connection(output_blk, oi, input_blk, ii))

    def feedback(
        self,
        forward,
        backward=None,
        sign=-1,
        forward_out=0,
        forward_in=0,
        backward_out=0,
        backward_in=0,
        name=None,
    ):
        """Close a feedback loop among INNER blocks, creating the
        summing junction automatically -- same semantics and return
        value as System.feedback(). Expose the loop on the subsystem
        boundary with map_input(port, loop.junction, 0) /
        map_output(port, loop.forward, forward_out)."""
        from .math import Sum

        junction = Sum(
            signs=("+-" if sign < 0 else "++"), name=name or f"{forward.name}_fbsum"
        )
        for blk in (junction, forward, backward):
            if blk is not None and blk not in self.sub_blocks:
                self.add(blk)
        self.connect(junction, 0, forward, forward_in)
        if backward is not None:
            self.connect(forward, forward_out, backward, backward_in)
            self.connect(backward, backward_out, junction, 1)
        else:
            self.connect(forward, forward_out, junction, 1)
        return FeedbackLoop(
            input=PortRef(junction, in_index=0),
            output=PortRef(forward, out_index=forward_out),
            junction=junction,
            forward=forward,
            backward=backward,
        )

    def map_input(self, port, inner_block, inner_port):
        """Route subsystem input `port` to an inner block's input.
        May be called several times for the same port (fan-out)."""
        if not (0 <= port < self.num_inputs):
            raise WiringError(f"{self.name} has no input port {port}")
        if not (0 <= inner_port < inner_block.num_inputs):
            raise WiringError(f"{inner_block.name} has no input port {inner_port}")
        self.in_map.setdefault(port, []).append((inner_block, inner_port))
        return self

    def map_output(self, port, inner_block, inner_port):
        """Expose an inner block's output as subsystem output `port`."""
        if not (0 <= port < self.num_outputs):
            raise WiringError(f"{self.name} has no output port {port}")
        if not (0 <= inner_port < inner_block.num_outputs):
            raise WiringError(f"{inner_block.name} has no output port {inner_port}")
        self.out_map[port] = (inner_block, inner_port)
        return self

    def flatten(self):
        """Return (blocks, connections, in_map, out_map) with every
        nested SubSystem recursively expanded, so all entries
        reference atomic blocks only."""
        blocks = []
        conns = [
            (c.output_block, c.output_index, c.input_block, c.input_index)
            for c in self.sub_connections
        ]
        in_map = {p: list(v) for p, v in self.in_map.items()}
        out_map = dict(self.out_map)

        for blk in self.sub_blocks:
            if not isinstance(blk, SubSystem):
                blocks.append(blk)
                continue
            b2, c2, im2, om2 = blk.flatten()
            blocks.extend(b2)
            # rewire inner connections that touch the nested sub
            new_conns = []
            for sb, so, db, di in conns:
                srcs = [om2[so]] if sb is blk else [(sb, so)]
                dsts = im2[di] if db is blk else [(db, di)]
                for s in srcs:
                    for d in dsts:
                        new_conns.append((s[0], s[1], d[0], d[1]))
            conns = new_conns + c2
            # rewire this subsystem's own boundary maps
            for p, targets in in_map.items():
                nt = []
                for b, i in targets:
                    nt.extend(im2[i] if b is blk else [(b, i)])
                in_map[p] = nt
            for p, (b, i) in out_map.items():
                if b is blk:
                    out_map[p] = om2[i]
        return blocks, conns, in_map, out_map


@dataclass
class SolverResult:
    """
    Uniform result of one Solver.integrate() call, independent of backend.

    t, y       : time samples and matching state trajectory, shape
                 (n_states, n_samples), covering from t_span[0] up to
                 t_span[1] or the first terminal event, whichever is
                 first.
    status     : 0 reached t_span[1]; 1 stopped by a terminal event;
                 -1 integration failure (scipy solve_ivp convention).
    success    : False only when the integrator failed outright
                 (status == -1); True for both a clean finish and a
                 terminal event.
    t_events   : one array per watched event, holding the times (if any)
                 where it fired during this call.
    y_events   : one array per watched event, holding the states (if any)
                 at each corresponding hit in t_events.
    nfev       : right-hand-side evaluations the backend needed.
    njev       : Jacobian evaluations (0 for the explicit methods).
    nlu        : LU decompositions (0 for the explicit methods).

    The three counters are what the backend actually did, as opposed to
    what the model contains. They are the difference between "this run
    was slow" and knowing WHY: an implicit method whose `nlu` is close
    to its step count is refactorizing constantly, and an explicit one
    with a huge `nfev` over a short span is being held down by
    stability rather than accuracy -- which is the definition of a
    stiff problem being integrated with the wrong method. A backend
    that cannot report them leaves them at zero.
    """

    t: np.ndarray
    y: np.ndarray
    status: int
    success: bool
    message: str = ""
    t_events: list = field(default_factory=list)
    y_events: list = field(default_factory=list)
    nfev: int = 0
    njev: int = 0
    nlu: int = 0


@dataclass
class RunStats:
    """What one `Simulator.run()` actually cost.

    Two kinds of number, and the distinction is the point:

    * `nfev`, `njev`, `nlu` come from the integrator and say how hard it
      worked. scipy reports them per `solve_ivp` call and khimsim calls
      it once per region and again after every event, so these are
      SUMMED over the whole run -- a single call's counters would only
      describe the last piece of the timeline.
    * `output_passes` and `algebraic_solves` come from the engine and say
      how much of the cost was the diagram rather than the integrator.

    The ratios are what to read. `nlu` approaching `integrate_calls`
    means the implicit method is refactorizing on nearly every restart,
    which usually means the timeline is being cut too finely. An `nfev`
    far above what the sample count justifies, on an explicit method,
    means stability is setting the step size rather than accuracy --
    a stiff problem on the wrong solver. `output_passes` far above
    `nfev` means the events, not the dynamics, are the expense.

    Every field is a plain count, and a backend that cannot report one
    leaves it at zero.
    """

    #: integrator counters, summed over every solve_ivp call in the run
    nfev: int = 0
    njev: int = 0
    nlu: int = 0
    #: how many times the solver was invoked at all
    integrate_calls: int = 0
    #: timeline pieces the scheduler cut at clock ticks
    regions: int = 0
    #: integrations restarted because a terminal event fired
    event_restarts: int = 0
    #: whole-diagram output evaluations (`System._compute_outputs`)
    output_passes: int = 0
    #: algebraic-loop solves, and the residual evaluations they needed
    algebraic_solves: int = 0
    algebraic_nfev: int = 0
    #: what the solver actually ran, once "auto" was resolved
    method: str = ""

    def __str__(self):
        return (
            f"nfev={self.nfev} njev={self.njev} nlu={self.nlu} "
            f"integrate_calls={self.integrate_calls} regions={self.regions} "
            f"event_restarts={self.event_restarts} "
            f"output_passes={self.output_passes} "
            f"algebraic_solves={self.algebraic_solves} "
            f"algebraic_nfev={self.algebraic_nfev} method={self.method!r}"
        )


class Solver(ABC):
    """
    Base class for pluggable ODE integrators.

    Subclass and implement integrate() to swap in any backend (scipy,
    a hand-rolled RK4, a symplectic integrator, ...). Simulator drives
    the returned SolverResult through the same region/event-handling
    loop regardless of which Solver is used.
    """

    @abstractmethod
    def integrate(self, fun, t_span, y0, events=None, max_step=np.inf) -> SolverResult:
        """
        Integrate dy/dt = fun(t, y) from y0 over t_span=(t0, t1).

        events, if given, is a list of callables g(t, y) -> float,
        each carrying .terminal and .direction attributes (scipy
        convention: direction -1/0/+1, terminal True/False). The
        solver must stop at the earliest qualifying zero-crossing
        and report it via t_events/y_events.
        """

    def prepare(self, system, t_span=None):
        """Called once by Simulator.run(), on a compiled system, before
        any integration. A backend that can exploit the diagram's
        structure or the run's time span builds it here instead of on
        every region. Default: nothing."""


class ScipySolver(Solver):
    """Default Solver backend: wraps scipy.integrate.solve_ivp.

    The default `method="auto"` looks at the model before the run and
    picks between the explicit RK45 and the implicit BDF. A stiff model
    integrated explicitly is not slightly slow, it is unusable, and
    nothing about a block diagram tells you which one you built until
    you look. Name a method explicitly to skip the probe.

    For the implicit methods it also passes the diagram's Jacobian
    sparsity pattern (see `System.jacobian_sparsity`), which lets scipy
    finite-difference the Jacobian in a few grouped columns instead of
    one per state, and factor it sparsely. Set `use_sparsity=False` to
    go back to the dense Jacobian.
    """

    #: solve_ivp methods that form a Jacobian and accept `jac_sparsity`.
    #: The explicit ones warn about arguments they cannot use, and LSODA
    #: takes bandwidths rather than a pattern, so none of them get it.
    SPARSE_METHODS = frozenset({"BDF", "Radau"})

    #: `method="auto"` calls a model stiff when its fastest decaying mode
    #: is at least this many times shorter than the interval being
    #: integrated, i.e. when an explicit method would be held to a step
    #: size by stability rather than by accuracy.
    STIFFNESS_THRESHOLD = 1e3

    #: above this many states the probe would cost more than it saves
    #: (a dense finite-difference Jacobian plus an eigenvalue
    #: decomposition), so `auto` takes the safe side and goes implicit.
    #: Models that big normally come from discretizing something, which
    #: is where stiffness lives.
    AUTO_PROBE_LIMIT = 200

    def __init__(
        self,
        method: str = "auto",
        rtol: float = 1e-8,
        atol: float = 1e-10,
        use_sparsity: bool = True,
    ):
        self.method = method
        self.rtol = rtol
        self.atol = atol
        self.use_sparsity = use_sparsity
        #: exact df/dx from a fused system, when there is one
        self.jacobian = None
        #: what integrate() actually asks scipy for. prepare() resolves
        #: "auto" into one of these; until then auto reads as RK45.
        self.resolved_method = "RK45" if method == "auto" else method
        #: pattern handed to solve_ivp, or None to let it go dense
        self.jac_sparsity = None

    # ---- stiffness probe ---------------------------------------------------
    def choose_method(self, system, t_span):
        """(method, reason) for `method="auto"`, from the linearization
        at the initial point.

        A model is stiff over an interval when it holds a mode far
        faster than the interval itself: one that has died long before
        the end, but whose time constant an explicit method is stuck
        with for the whole run, for stability rather than for accuracy.
        So linearize at t0, take the fastest decaying mode
        `max(-Re lambda)`, and compare its rate against the span.

        Oscillation is deliberately not counted. A lightly damped mode
        has to be resolved for accuracy whichever method runs, and BDF
        would only damp it.
        """
        x0 = np.asarray(system.initial(), dtype=float)
        n = x0.size
        if n == 0:
            return "RK45", "no continuous states"
        if t_span is None or not np.all(np.isfinite(np.asarray(t_span, float))):
            return "RK45", "no time span to judge against"

        span = abs(float(t_span[1]) - float(t_span[0]))
        if span <= 0.0:
            return "RK45", "empty time span"
        if n > self.AUTO_PROBE_LIMIT:
            return "BDF", f"{n} states, over the {self.AUTO_PROBE_LIMIT} probe limit"

        t0 = float(t_span[0])
        try:
            f0 = np.asarray(system.derivative(t0, x0), dtype=float)
            jac = np.empty((n, n))
            for j in range(n):
                step = 1e-7 * max(1.0, abs(x0[j]))
                xp = x0.copy()
                xp[j] += step
                jac[:, j] = (
                    np.asarray(system.derivative(t0, xp), dtype=float) - f0
                ) / step
        except Exception as exc:  # a model that cannot even be probed
            return "BDF", f"could not linearize at t0 ({exc.__class__.__name__})"

        if not np.all(np.isfinite(jac)):
            return "BDF", "non-finite Jacobian at the initial point"

        decay = -float(np.linalg.eigvals(jac).real.min())
        score = decay * span
        if score > self.STIFFNESS_THRESHOLD:
            return (
                "BDF",
                f"stiffness score {score:.3g} over {self.STIFFNESS_THRESHOLD:g}",
            )
        return "RK45", f"stiffness score {score:.3g}, not stiff over this span"

    def prepare(self, system, t_span=None):
        """Resolve `auto`, then build the Jacobian sparsity pattern when
        the chosen method can use it."""
        self.jac_sparsity = None

        if self.method == "auto":
            self.resolved_method, reason = self.choose_method(system, t_span)
            log_solver.info("auto solver -> %s (%s)", self.resolved_method, reason)
        else:
            self.resolved_method = self.method

        self.jacobian = None
        if self.resolved_method not in self.SPARSE_METHODS:
            return

        # a fused system carries the real derivative of its own
        # expressions; a sparsity pattern only says where the nonzeros
        # would be, so there is nothing left for it to improve
        fused = getattr(system, "_fused", None)
        if fused is not None and fused.n_states:
            # The fused Jacobian is exact, so scipy needs no pattern --
            # but it can still be handed over sparsely. Dense is n^2
            # floats every time the solver asks for it, and the fused
            # form already knows its own structural nonzeros.
            n = fused.n_states
            nnz = int(getattr(fused, "_jac_rows", ()).__len__())
            if n >= 2 and nnz * 4 < n * n:
                self.jacobian = fused.jacobian_sparse
                log_solver.debug(
                    "using the fused analytic Jacobian, sparse (%d/%d entries)",
                    nnz,
                    n * n,
                )
            else:
                self.jacobian = fused.jacobian
                log_solver.debug("using the fused system's analytic Jacobian")
            return

        if not self.use_sparsity:
            return

        # Ask for the sparse form. The dense one is n^2 BYTES whatever
        # the structure -- 200 MB at 10,000 states -- and this is the
        # only consumer that matters, since it hands the pattern
        # straight to solve_ivp, which takes a sparse matrix.
        pattern = system.jacobian_sparsity(sparse=True)
        n = pattern.shape[0]
        if n < 2:
            return

        # scipy groups columns that share no row, and perturbs one group
        # per function evaluation. A row touching every state conflicts
        # with everything, forcing one group per column -- that is the
        # dense Jacobian again, plus the grouping and sparse-LU
        # overhead. Only pay when the structure can actually win.
        per_row = np.diff(pattern.indptr)
        widest = int(per_row.max()) if per_row.size else 0
        if widest >= n:
            log_solver.debug(
                "jacobian sparsity skipped: %d states, densest row touches %d",
                n,
                widest,
            )
            return

        self.jac_sparsity = pattern
        log_solver.debug(
            "jacobian sparsity: %d/%d entries (%.1f%%), densest row %d of %d",
            pattern.nnz,
            n * n,
            100.0 * pattern.nnz / (n * n),
            widest,
            n,
        )

    def integrate(self, fun, t_span, y0, events=None, max_step=np.inf) -> SolverResult:
        from scipy.integrate import solve_ivp

        extra = {}
        if self.jacobian is not None:
            extra["jac"] = self.jacobian
        elif self.jac_sparsity is not None:
            extra["jac_sparsity"] = self.jac_sparsity

        sol = solve_ivp(
            fun,
            t_span,
            y0,
            events=events,
            method=self.resolved_method,
            rtol=self.rtol,
            atol=self.atol,
            max_step=max_step,
            **extra,
        )

        return SolverResult(
            t=sol.t,
            y=sol.y,
            status=sol.status,
            success=sol.success,
            message=sol.message,
            t_events=sol.t_events,
            y_events=sol.y_events,
            nfev=int(getattr(sol, "nfev", 0)),
            njev=int(getattr(sol, "njev", 0)),
            nlu=int(getattr(sol, "nlu", 0)),
        )


class SimulationResult:
    """
    Container returned by Simulator.run().

    Backward compatible with the old (t, y) tuple -- it unpacks:

        t, y = sim.run(...)

    `y` holds one row per RECORDED channel: by default every output
    port of every block; pass run(record=[...]) with blocks, ports
    (block[i]) or block-name strings to store only those signals.

    `res.stats` is what the run cost -- integrator evaluations, Jacobian
    factorizations, region cuts, output passes. See `RunStats`; scipy's
    counters used to be computed and thrown away.

    Lookup:
        res.t              time base (1-D array)
        res.y              recorded matrix, shape (n_channels, len(t))
        res[plant]         block's recorded trajectory (1-D for a single
                           port, else 2-D, one row per port)
        res[plant[0]]      one port's trajectory (1-D)
        res["plant"]       lookup by block name (must be unique)
        res.labels         channel names, "<block>.<port>"
        res.events         [(t, block_name, handler_name), ...]

    Export:
        to_pandas()        DataFrame (index t, one column per channel)
        to_csv(path)       plain CSV, no pandas needed
        to_excel(path)     .xlsx via pandas/openpyxl
        to_xarray()        xarray.Dataset (coord t)
        to_dict()          plain-Python structure
        to_json(path=None) JSON string, or write to a file

    Plotting:
        plot(*signals, ax=None, **kw)   matplotlib Axes, labelled lines
        plot_plotly(*signals)           plotly Figure

    Blocks that were SubSystems (flattened at compile time) still
    resolve: their boundary ports are followed to the inner blocks.
    """

    def __init__(self, t, y, system, events=None, channels=None, stats=None):
        self.t = t
        self.y = y
        self.system = system
        self.events = list(events) if events else []
        #: what the run cost -- see `RunStats`
        self.stats = stats if stats is not None else RunStats()
        if channels is None:
            channels = [
                (blk, p) for blk in system.blocks for p in range(blk.num_outputs)
            ]
        self.channels = channels  # [(atomic block, port), ...]
        self._row_map = {}
        for i, (blk, p) in enumerate(channels):
            self._row_map.setdefault((id(blk), p), i)

    @property
    def labels(self):
        return [f"{blk.name}.{blk.outputs[p].name}" for blk, p in self.channels]

    def __iter__(self):  # tuple-unpacking compat
        return iter((self.t, self.y))

    def __repr__(self):
        return (
            f"SimulationResult({len(self.t)} samples, "
            f"{self.y.shape[0]} channels, "
            f"t=[{self.t[0]:.6g}, {self.t[-1]:.6g}], "
            f"{len(self.events)} events)"
        )

    def _block_by_name(self, name):
        hits = [b for b in self.system.blocks if b.name == name]
        hits += [b for b in self.system._expanded if b.name == name]
        if not hits:
            raise KeyError(f"no block named '{name}' in the system")
        if len(hits) > 1:
            raise KeyError(f"block name '{name}' is ambiguous ({len(hits)} blocks)")
        return hits[0]

    def _row_of(self, blk, port):
        blk, port = self.system._resolve_source(blk, port)
        row = self._row_map.get((id(blk), port))
        if row is None:
            raise KeyError(
                f"signal '{blk.name}[{port}]' was not recorded "
                f"(include it in run(record=[...]))"
            )
        return row

    def _select(self, signals):
        """Resolve a tuple of Block/PortRef/name keys into recorded
        (rows, labels); empty selection means every channel."""
        all_labels = self.labels
        if not signals:
            return list(range(len(self.channels))), all_labels
        rows, labels = [], []
        for key in signals:
            if isinstance(key, (int, np.integer)):
                if not (0 <= key < len(self.channels)):
                    raise IndexError(
                        f"channel {key} out of range (0..{len(self.channels) - 1})"
                    )
                rows.append(int(key))
                labels.append(all_labels[int(key)])
                continue
            if isinstance(key, str):
                key = self._block_by_name(key)
            if isinstance(key, PortRef):
                blk, port = key._as_source()
                r = self._row_of(blk, port)
                rows.append(r)
                labels.append(all_labels[r])
            elif isinstance(key, Block):
                found = []
                for p in range(key.num_outputs):
                    b2, p2 = self.system._resolve_source(key, p)
                    r = self._row_map.get((id(b2), p2))
                    if r is not None:
                        found.append(r)
                if not found:
                    raise KeyError(
                        f"no recorded signals for block "
                        f"'{key.name}' (see run(record=...))"
                    )
                rows.extend(found)
                labels.extend(all_labels[r] for r in found)
            else:
                raise TypeError(
                    f"result lookup expects a Block, a PortRef "
                    f"(block[i]) or a block-name string, got "
                    f"{type(key).__name__}"
                )
        return rows, labels

    def __getitem__(self, key):
        rows, _ = self._select((key,))
        data = self.y[rows, :]
        return data[0] if len(rows) == 1 else data

    # ---- export -------------------------------------------------------
    def to_pandas(self):
        """DataFrame indexed by t, one column per recorded channel."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "SimulationResult.to_pandas() requires pandas (pip install pandas)"
            ) from exc
        return pd.DataFrame(
            self.y.T, index=pd.Index(self.t, name="t"), columns=self.labels
        )

    def to_csv(self, path, sep=","):
        """Write a plain CSV (header: t, <block>.<port>, ...);
        needs only numpy."""
        header = sep.join(["t"] + self.labels)
        np.savetxt(
            path,
            np.column_stack([self.t, self.y.T]),
            delimiter=sep,
            header=header,
            comments="",
        )
        return path

    def to_excel(self, path, **kwargs):
        """Write an .xlsx sheet (requires pandas + openpyxl)."""
        try:
            self.to_pandas().to_excel(path, **kwargs)
        except ImportError as exc:
            raise ImportError(
                "SimulationResult.to_excel() requires pandas and "
                "openpyxl (pip install pandas openpyxl)"
            ) from exc
        return path

    def to_xarray(self):
        """xarray.Dataset with coordinate t and one variable per
        recorded channel."""
        try:
            import xarray as xr
        except ImportError as exc:
            raise ImportError(
                "SimulationResult.to_xarray() requires xarray (pip install xarray)"
            ) from exc
        return xr.Dataset(
            {lab: ("t", self.y[i]) for i, lab in enumerate(self.labels)},
            coords={"t": self.t},
        )

    def to_dict(self):
        """Plain-Python structure (JSON-ready)."""
        return {
            "t": self.t.tolist(),
            "signals": {lab: self.y[i].tolist() for i, lab in enumerate(self.labels)},
            "events": [
                {"t": float(te), "block": bn, "handler": hn}
                for te, bn, hn in self.events
            ],
        }

    def to_json(self, path=None, **kwargs):
        """JSON string of to_dict(); writes to `path` when given."""
        import json

        text = json.dumps(self.to_dict(), **kwargs)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            return path
        return text

    # ---- plotting -----------------------------------------------------
    def plot(self, *signals, ax=None, **kwargs):
        """Plot the selected signals (default: all recorded) against
        t on a matplotlib Axes; creates one if `ax` is None. Extra
        kwargs go to ax.plot(). Returns the Axes."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "SimulationResult.plot() requires matplotlib (pip install matplotlib)"
            ) from exc
        if ax is None:
            _, ax = plt.subplots()
        rows, labels = self._select(signals)
        for r, lab in zip(rows, labels):
            ax.plot(self.t, self.y[r], label=lab, **kwargs)
        ax.set_xlabel("t")
        ax.legend()
        return ax

    def plot_plotly(self, *signals):
        """Interactive plotly Figure of the selected signals
        (default: all recorded)."""
        try:
            import plotly.graph_objects as go
        except ImportError as exc:
            raise ImportError(
                "SimulationResult.plot_plotly() requires plotly (pip install plotly)"
            ) from exc
        fig = go.Figure()
        rows, labels = self._select(signals)
        for r, lab in zip(rows, labels):
            fig.add_trace(go.Scatter(x=self.t, y=self.y[r], mode="lines", name=lab))
        fig.update_layout(xaxis_title="t")
        return fig


#: alias matching the 'SimulatorResult' spelling
SimulatorResult = SimulationResult


class _SignalHandle:
    """A lightweight, plottable reference to ONE recorded signal of a
    System's last run, returned by `sys[key]`. Exposes .data / .t and a
    .plot() that forwards to the underlying SimulationResult, so a signal
    can be plotted straight from the System:

        sys["plant"].plot()
        sys[0].plot()
    """

    __slots__ = ("_result", "_key")

    def __init__(self, result, key):
        self._result = result
        self._key = key

    @property
    def t(self):
        return self._result.t

    @property
    def data(self):
        return self._result[self._key]

    def __array__(self, dtype=None):
        arr = self._result[self._key]
        return arr if dtype is None else arr.astype(dtype)

    def plot(self, ax=None, **kwargs):
        return self._result.plot(self._key, ax=ax, **kwargs)

    def __repr__(self):
        return f"_SignalHandle({self._key!r})"


class Simulator:
    """
    Parameters
    ----------
    system : System (compiled or not -- run() compiles if needed)
    solver : Solver instance driving the integration (default:
             ScipySolver(method, rtol, atol)). Pass a custom Solver
             subclass to use a different/custom integration backend.
    method, rtol, atol : forwarded to the default ScipySolver; ignored
             when `solver` is given explicitly.
    """

    #: sign values with |g| below this count as "at the event" when
    #: checking for simultaneous events at a located crossing
    EVENT_TOL = 1e-9
    #: numerical fuzz for comparing/merging tick times
    TIME_TOL = 1e-9

    def __init__(
        self,
        system: System,
        solver: Optional[Solver] = None,
        method: str = "auto",
        rtol: float = 1e-8,
        atol: float = 1e-10,
    ):
        self.system = system
        self.solver = solver or ScipySolver(method=method, rtol=rtol, atol=atol)
        # self.log = []

    def run(self, t_start=0.0, t_final=10.0, dt_max=np.inf, record=None):
        """Simulate and return a SimulationResult.

        record : which signals to STORE (all outputs when None).
                 A list of blocks (all their output ports), ports
                 (block[i]) and/or block-name strings; also accepts
                 a single such item. Outputs are still computed each
                 step (the diagram needs them) -- `record` controls
                 what is kept in memory.
        """
        if not self.system.block_order:
            self.system.compile()

        # INITIALIZE FIRST. Both the mass-matrix check and the solver's
        # own preparation evaluate blocks -- `method="auto"` probes the
        # right-hand side n+1 times to estimate stiffness -- and a block
        # that establishes coefficients or acquires a resource in
        # initialize() was being asked for derivatives before any of that
        # had happened. Exceptions from that probe only produced a silent
        # fallback to BDF, so a wrongly-probed model got the wrong solver
        # and no warning.
        self.system.initialize()
        try:
            # a singular mass matrix is a modelling error, not a solver
            # failure -- say so by name, before anything integrates
            if self.system.total_num_states:
                self.system.validate_mass_matrices(t_start, self.system.initial())
            # let the backend look at the compiled diagram (ScipySolver
            # resolves "auto" and builds its Jacobian sparsity pattern here)
            prepare = getattr(self.solver, "prepare", None)
            if prepare is not None:
                prepare(self.system, (t_start, t_final))
            return self._run_initialized(t_start, t_final, dt_max, record)
        finally:
            # exactly one finish() per initialize(), whatever happened in
            # between; System.finish() is written never to raise, so it
            # cannot replace the error on its way out
            self.system.finish()

    def _run_initialized(self, t_start, t_final, dt_max, record):
        """The run proper, with the system already initialized."""
        channels, rows = self._resolve_record(record)
        path = "nostates" if self.system.total_num_states == 0 else "scipy"
        log_sim.info(
            "run [%s] t=[%g, %g] dt_max=%g solver=%s",
            path,
            t_start,
            t_final,
            dt_max,
            type(self.solver).__name__,
        )
        if self.system.total_num_states == 0:
            t, y = self.simulate_nostates(self.system, t_start, t_final, dt_max, rows)
        else:
            t, y = self.simulate_scipy(self.system, t_start, t_final, dt_max, rows)
        log_sim.info(
            "run done: %d samples, %d events",
            len(t),
            len(getattr(self, "events_log", [])),
        )
        result = SimulationResult(
            t,
            y,
            self.system,
            events=getattr(self, "events_log", []),
            channels=channels,
            stats=getattr(self, "stats", None),
        )
        # remember on both the simulator and the system, so the user
        # can plot straight from either: sim.result / system.plot()
        self.result = result
        self.system.last_result = result
        return result

    def _resolve_record(self, record):
        """Translate a run(record=...) spec into (channels, rows):
        channels as [(atomic block, port), ...] and rows as the
        matching global output-matrix indices. (None, None) when
        everything is recorded."""
        if record is None:
            return None, None
        sys = self.system
        if isinstance(record, (Block, PortRef, str)):
            record = [record]
        channels = []
        for item in record:
            if isinstance(item, str):
                hits = [b for b in sys.blocks if b.name == item]
                hits += [b for b in sys._expanded if b.name == item]
                if not hits:
                    raise KeyError(f"record: no block named '{item}'")
                if len(hits) > 1:
                    raise KeyError(f"record: name '{item}' is ambiguous")
                item = hits[0]
            if isinstance(item, PortRef):
                blk, port = item._as_source()
                channels.append(sys._resolve_source(blk, port))
            elif isinstance(item, Block):
                for p in range(item.num_outputs):
                    channels.append(sys._resolve_source(item, p))
            else:
                raise TypeError(
                    f"record entries must be blocks, ports "
                    f"(block[i]) or name strings, got "
                    f"{type(item).__name__}"
                )
        rows = np.array(
            [sys.blocks_spec[b].output_index[p] for b, p in channels], dtype=int
        )
        return channels, rows

    # ------------------------------------------------------------------
    def simulate_nostates(self, sys, t_start, t_final, dt_max, rows=None):
        """Purely discrete/algebraic system: sample outputs on a grid,
        applying clock updates at region starts. There is no ODE
        solver in this path to root-find block events, so their sign
        changes are detected between consecutive grid points and the
        handlers applied at the first sample past the crossing
        (switching lag is bounded by the grid step dt).

        rows : global output indices to STORE (None = all)."""
        dt = dt_max if np.isfinite(dt_max) else (t_final - t_start) / 1000.0
        X_null = np.array([])

        scheduler = Scheduler()
        scheduler.clocks = list(sys.clocks)

        all_events = sys.get_events_list()
        prev_vals = [None] * len(all_events)
        events_log = []

        n_store = len(rows) if rows is not None else sys.total_num_outputs
        # accumulate in Python lists: appending to numpy arrays copies
        # the whole history at every sample (quadratic in run length)
        t_list, y_list = [], []
        fused = getattr(sys, "_fused", None)
        record_output = _fused_recorder(sys, fused)
        refresh_held = _held_refresher(fused)
        if refresh_held is not None:
            refresh_held(t_start)

        # no integrator on this path -- nfev/njev/nlu stay at zero, which
        # is the honest answer rather than a missing field
        stats = RunStats(method="none (no continuous states)")
        self.stats = stats

        try:
            # regions are pulled lazily -- clock rescheduling from
            # handlers below is reflected in the next region
            for region in scheduler.iter_regions(t_start, t_final):
                stats.regions += 1
                for clk in region.clock_handlers:
                    sys.update_blocks(clk.blocks, region.t_start, X_null)
                    clk.call_handlers(region.t_start)
                if refresh_held is not None and region.clock_handlers:
                    refresh_held(region.t_start)
                grid = np.arange(region.t_start, region.t_final, dt)
                for t_cur in grid:
                    for i, ((blk, data, eh), ev_fn) in enumerate(
                        zip(sys.events_spec, all_events)
                    ):
                        value = ev_fn(t_cur, X_null)
                        prev = prev_vals[i]
                        prev_vals[i] = value
                        if prev is None:
                            continue
                        rising = prev < 0.0 <= value
                        falling = prev > 0.0 >= value
                        if not (
                            (eh.direction >= 0 and rising)
                            or (eh.direction <= 0 and falling)
                        ):
                            continue
                        out = sys._compute_outputs(t_cur, X_null)
                        u = sys._local_input(data, out)
                        eh.handler(t_cur, [], None, u)
                        events_log.append((t_cur, blk.name, eh.name))
                        # the handler may flip the mode the
                        # event function branches on
                        prev_vals[i] = ev_fn(t_cur, X_null)
                    Y_cur = record_output(t_cur, X_null)
                    if rows is not None:
                        Y_cur = Y_cur[rows]
                    t_list.append(t_cur)
                    y_list.append(Y_cur)
        except StopSimulation:
            pass
        stats.output_passes = sys._n_output_passes
        stats.algebraic_solves = sys._n_algebraic_solves
        stats.algebraic_nfev = sys._n_algebraic_nfev
        self.events_log = events_log
        t_array = np.array(t_list)
        y_array = np.array(y_list).T if y_list else np.empty((n_store, 0))
        return t_array, y_array

    # ------------------------------------------------------------------
    def simulate_scipy(self, sys, t_start, t_final, dt_max, rows=None):
        """Hybrid loop: integrate each clock-bounded Region with
        solve_ivp, tracking every block event; on a termination event,
        apply the block's handler and resume inside the same region.

        rows : global output indices to STORE (None = all)."""

        log_sim.debug("START simulate_scipy()")

        # A fused system evaluates the whole diagram in one call; events,
        # clock updates and output recording keep going through the
        # blocks, which is why only the integrand changes here.
        fused = getattr(sys, "_fused", None)
        rhs = sys.derivative if fused is None else fused.derivative
        if fused is not None:
            log_sim.debug("integrating on the fused right-hand side")

        # Recording went through the ordinary per-block output pass even
        # when the integrand was fused, which meant a run paid the fused
        # price for its derivatives and the unfused price for every
        # sample it stored -- and there are more stored samples than
        # solver steps.
        #
        # `fuse()` already refuses a diagram with discrete states,
        # clocked updates, clock handlers, EVENT HANDLERS or a mass
        # matrix, so a fused system cannot be one whose equations change
        # mid-run. The one thing left that `sys.output` does and the
        # fused expressions do not is an output OVERRIDE, which
        # `analysis.trim`/`linearize` install to pin a port while they
        # work. That is checked here rather than assumed away.
        record_output = _fused_recorder(sys, fused)
        refresh_held = _held_refresher(fused)

        stats = RunStats(method=getattr(self.solver, "resolved_method", "") or "")
        self.stats = stats

        # history: chunk lists, concatenated once at the end (appending
        # to numpy arrays would copy the whole history per segment).
        # The full state trajectory is NOT accumulated -- only t and
        # the recorded outputs are returned, so storing every state
        # would be dead memory (a large fixed floor on wide systems).
        n_store = len(rows) if rows is not None else sys.total_num_outputs
        t_chunks, y_chunks = [], []
        events_log = []

        X_initial = sys.initial()
        if refresh_held is not None:
            # a clock whose first tick is after t_start leaves the first
            # region running on the blocks' initial held values
            refresh_held(t_start)

        scheduler = Scheduler()
        scheduler.clocks = list(sys.clocks)

        # events in the solve_ivp format (terminal, with direction)
        all_events = sys.get_events_list()

        def append_solution(sol):
            # store an n_store-wide matrix directly: sys.output()
            # must compute the whole vector (the diagram needs it),
            # but only the recorded rows are KEPT -- so a wide system
            # recorded down to a few channels never materialises the
            # full-width history matrix
            num_samples = sol.y.shape[1]
            y_sol = np.empty((n_store, num_samples))
            for i in range(num_samples):
                full = record_output(sol.t[i], sol.y[:, i])
                y_sol[:, i] = full[rows] if rows is not None else full
            t_chunks.append(sol.t)
            y_chunks.append(y_sol)

        try:
            # regions pulled lazily: a clock rescheduled by a
            # handler below changes the next region's boundary
            for region in scheduler.iter_regions(t_start, t_final):
                stats.regions += 1
                # ---- clock updates at the START of the region ----
                # (must run BEFORE region.t_final is read: a
                # DynamicClock handler may move the boundary)
                for clk in region.clock_handlers:
                    log_sched.debug("tick %s at t=%g", clk.name, region.t_start)
                    sys.update_blocks(clk.blocks, region.t_start, X_initial)
                    clk.call_handlers(region.t_start)
                if refresh_held is not None and region.clock_handlers:
                    # the tick has been taken; the fused expressions run
                    # on the value it left for the rest of this region
                    refresh_held(region.t_start)

                # ---- integrate the region, re-entering after events
                log_sim.debug("region [%g, %g]", region.t_start, region.t_final)
                t_cur = region.t_start
                stalled = 0  # zero-progress event guard
                while t_cur < region.t_final - self.TIME_TOL:
                    t_before = t_cur
                    sol = self.solver.integrate(
                        rhs,
                        (t_cur, region.t_final),
                        X_initial,
                        events=all_events or None,
                        max_step=dt_max,
                    )
                    # scipy reports its counters per call; khimsim calls
                    # it once per region and again after every event, so
                    # the run's totals are the sum
                    stats.integrate_calls += 1
                    stats.nfev += sol.nfev
                    stats.njev += sol.njev
                    stats.nlu += sol.nlu

                    if not sol.success:
                        raise RuntimeError(
                            f"integration failed at t={t_cur}: {sol.message}"
                        )

                    log_solver.debug(
                        "integrate [%g, %g] -> status %s, %d samples",
                        t_before,
                        sol.t[-1],
                        sol.status,
                        sol.t.size,
                    )
                    append_solution(sol)
                    t_cur = sol.t[-1]
                    X_initial = sol.y[:, -1].copy()

                    # A termination event occurred.
                    if sol.status == 1:
                        stats.event_restarts += 1
                        # guard against events that re-fire without
                        # any time progress (Zeno accumulation or a
                        # degenerate guard stuck at exactly zero)
                        if sol.t[-1] - t_before < self.TIME_TOL:
                            stalled += 1
                            if stalled > 50:
                                raise RuntimeError(
                                    f"event re-fires without time "
                                    f"progress at t={t_cur:.6g} "
                                    f"(Zeno behaviour or event "
                                    f"function stuck at zero -- "
                                    f"gate the event by mode)"
                                )
                        else:
                            stalled = 0

                        # earliest fired event defines the instant
                        t_hits = [te[0] for te in sol.t_events if len(te)]
                        t_event = min(t_hits)
                        for te, ye in zip(sol.t_events, sol.y_events):
                            if len(te) and abs(te[0] - t_event) < 1e-12:
                                X_initial = ye[0].copy()
                        t_cur = float(t_event)

                        log_events.debug("event located at t=%g", t_cur)

                        # Sweep every event, because solve_ivp reports
                        # only the one that terminated the step and two
                        # guards can be at zero at the same instant:
                        # https://stackoverflow.com/questions/60136367
                        #
                        # DIRECTION HAS TO SURVIVE THAT SWEEP. Scanning
                        # by value alone fires a `direction=-1` handler
                        # on an upward crossing, and since a handler may
                        # jump the state, the guard can then be away from
                        # zero by the time the sweep reaches the handler
                        # that should have run -- so the wrong one fires
                        # and the right one does not.
                        #
                        # scipy has already applied the direction filter
                        # for us: `sol.t_events[i]` is non-empty only for
                        # crossings that matched event i's own direction.
                        # An event is eligible if scipy reported it at
                        # this instant, or if it is non-directional and
                        # sitting at zero (the belt-and-braces case this
                        # sweep exists for).
                        reported = [
                            len(te) > 0 and any(abs(h - t_event) < 1e-12 for h in te)
                            for te in sol.t_events
                        ]
                        out = sys._compute_outputs(t_cur, X_initial)
                        for idx, ((blk, data, eh), ev_fn) in enumerate(
                            zip(sys.events_spec, all_events)
                        ):
                            # call the event function
                            value = ev_fn(t_cur, X_initial)
                            at_zero = (
                                np.isclose(value, 0.0, atol=self.EVENT_TOL * 1e3)
                                or abs(value) < 1e-6
                            )
                            if reported[idx] or (at_zero and eh.direction == 0):
                                u = sys._local_input(data, out)
                                xb = (
                                    X_initial[data.state_index]
                                    if data.model.has_states
                                    else []
                                )
                                ret = eh.handler(t_cur, xb, None, u)
                                if ret is not None and data.model.has_states:
                                    X_initial[data.state_index] = ret
                                events_log.append((t_cur, blk.name, eh.name))
                                log_events.debug(
                                    "handler %s.%s fired at t=%g",
                                    blk.name,
                                    eh.name,
                                    t_cur,
                                )

                        # record the post-jump state
                        y_post = record_output(t_cur, X_initial)
                        if rows is not None:
                            y_post = y_post[rows]
                        t_chunks.append(np.array([t_cur]))
                        y_chunks.append(y_post.reshape(-1, 1))
        except StopSimulation:
            pass

        stats.output_passes = sys._n_output_passes
        stats.algebraic_solves = sys._n_algebraic_solves
        stats.algebraic_nfev = sys._n_algebraic_nfev
        log_sim.debug("END simulate_scipy(): %s", stats)

        self.events_log = events_log
        if t_chunks:
            t_array = np.concatenate(t_chunks)
            y_array = np.hstack(y_chunks)
        else:
            t_array = np.empty(0)
            y_array = np.empty((n_store, 0))
        return t_array, y_array
