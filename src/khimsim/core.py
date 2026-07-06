from __future__ import annotations
import inspect

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional, Any, Sequence   # FIX: Sequence was missing

import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
from collections import namedtuple

import logging
logger = logging.getLogger("khimsim")
logger.addHandler(logging.NullHandler())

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


@dataclass
class Region:
    t_start: float
    t_final: float
    clock_handlers: list          # FIX: annotation was the literal `[]`


# --------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------
class StopSimulation(Exception):
    """Raise inside an event/clock handler to end the run cleanly."""       # was TODO


class AlgebraicLoopError(RuntimeError):
        """Raised when compile() finds a cycle of purely direct-feedthrough blocks."""

class WiringError(RuntimeError):
        """Raised for invalid / incomplete connections."""

class BlockOrderError(RuntimeError):
        """Raised when a declared num_* disagrees with the metadata list length."""

class NotImplementedFunctionError(RuntimeError):
        """Raised when a dynamics hook is called on a block that doesn't define it."""


# --------------------------------------------------------------------------
# Signature adapter: lets each block declare only the arguments it needs
# (e.g. output(self, t, x, u) for a continuous block, output(self, t, xd)
# for a discrete one, output(self, t) if it has no state at all) while the
# engine always drives every block with the same full call.
# --------------------------------------------------------------------------

_ALLOWED_PARAMS = ("t", "x", "xd", "u")

def _build_adapter(fn):
        """
        Inspect `fn` once and return a wrapper with the uniform signature
        wrapper(t, x, xd, u) that forwards only the subset of {t, x, xd, u}
        that `fn` actually declares, matched by parameter name.
        """
        params = list(inspect.signature(fn).parameters)
        unknown = [p for p in params if p not in _ALLOWED_PARAMS]
        if unknown:
                raise TypeError(
                f"{getattr(fn, '__qualname__', fn)} declares unexpected "
                f"parameter(s) {unknown}; only {_ALLOWED_PARAMS} are allowed")

        def wrapper(t, x, xd, u):
                available = {"t": t, "x": x, "xd": xd, "u": u}
                return fn(**{p: available[p] for p in params})

        wrapper.param_names = tuple(params)
        return wrapper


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
                                        f"declared {num} channels but {len(signals)} specs given")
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
        """

        def __init__(self,
                        num_inputs:     Optional[int] = None,
                        num_outputs:    Optional[int] = None,
                        num_states:     Optional[int] = None,
                        num_discrete:   Optional[int] = None,
                        inputs:         Optional[list[tuple[str, Any]]] = None,
                        outputs:        Optional[list[tuple[str, Any]]] = None,
                        states:         Optional[list[tuple[str, Any]]] = None,
                        discrete:       Optional[list[tuple[str, Any]]] = None,
                        name:           Optional[str] = None,
                        events = None,                  # FIX: mutable [] default
                        clock = None,
        ):
                self.num_inputs =   _get_signal_order(num_inputs, inputs)
                self.num_outputs =  _get_signal_order(num_outputs, outputs)
                self.num_states =   _get_signal_order(num_states, states)
                self.num_discrete = _get_signal_order(num_discrete, discrete)

                # optional metadata: one Port (name + unit) per input/output/state
                # channel. Omitted -> auto-named (u0.., y0.., x0.., xd0..), unit=None.
                self.inputs =      _make_signals(self.num_inputs, inputs, "u")
                self.outputs =     _make_signals(self.num_outputs, outputs, "y")
                self.states =      _make_signals(self.num_states, states, "x")
                self.discrete =    _make_signals(self.num_discrete, discrete, "xd")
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

                # events: raw EventHandlers for info(), adapted ones for the engine
                self.events = []
                self._events_adapt = []
                for ev in (events or []):
                        self.add_event(*ev)     # (condition, handler[, direction])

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
                        f"{self.name} declares {self.num_states} states but no derivative()")

        # ---- discrete dynamics -------------------------------------------------
        def update(self, t, x, xd, u):
                """xd(k+1) = h(...). Override for discrete/ZOH-style blocks."""
                raise NotImplementedFunctionError(f"{self.name} has no update()")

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
                self._events_adapt.append(EventHandler(
                        self, _build_adapter(ev), _build_adapter(handler),
                        direction, name))                 # FIX: event fn is adapted too

        def __repr__(self):
                return f"<{self.name}: {self.num_inputs}u/{self.num_outputs}y" \
                f"/{self.num_states}x/{self.num_discrete}xd>"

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


class PeriodicClock(Clock):
        """
        Fires every `period` seconds starting at `start`. Blocks that
        .bind(clock) get update() called at every tick (e.g. ZeroOrderHold,
        a discrete controller). A System can own several Clocks running at
        different rates (multi-rate simulation).
        """

        def __init__(self, period: float = 0.1, start: float = 0.0,
                        name: Optional[str] = None):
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

        def __init__(self,
                        times = None,                  # FIX: hardcoded default list
                        handlers = None,
                        name: Optional[str] = None
        ):
                super().__init__()
                self.times = sorted(times) if times else []
                self.handlers = handlers or {}         # {time: callable(t)}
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


@dataclass
class SchedulerEvent:
        """One instant on the merged discrete timeline (kept for future use)."""
        time: float
        handlers: list = field(default_factory=list)   # FIX: class-level []

        def __str__(self):                              # FIX: referenced name/unit
                return f"SchedulerEvent(t={self.time}, {len(self.handlers)} handlers)"


class Scheduler:
        def __init__(self):
                self.events_table = []
                self.clocks = []

        def add_clock(self, clock):
                self.clocks.append(clock)

        def get_regions(self, t_start: float, t_end: float):
                """Split [t_start, t_end] into Regions bounded by clock ticks.
                Each Region carries the clocks whose tick falls at its START,
                so the Simulator applies their updates before integrating."""
                tolerance = 1e-8
                t = t_start

                # FIX: instead of raising, advance clocks to the first tick
                # at/after t_start (ticks in the past are simply skipped)
                for c in self.clocks:
                        while not c.end() and c.actual_tick() < t_start - tolerance:
                                c.next_tick()

                regions = []
                while t <= t_end - tolerance:
                        handlers = []
                        for c in self.clocks:
                                if not c.end():
                                        if abs(t - c.actual_tick()) < 1e-6:
                                                handlers.append(c)
                                                c.next_tick()
                        t_list = [t_end]
                        for c in self.clocks:
                                if not c.end():
                                        t_list.append(c.actual_tick())
                        t_new = min(t_list)
                        t_old = t
                        t = t_new
                        regions.append(Region(t_old, t_new, handlers))

                return regions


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
class AlgebraicGroup:
        """
        A strongly-connected set of direct-feedthrough blocks whose outputs
        must be solved simultaneously (an algebraic loop) -- either a true
        cycle of >= 2 blocks, or a single block that feeds its own input.

        last_y carries the converged solution forward between calls so the
        next solve can warm-start from it instead of from zero.
        """
        blocks: list                       # BlockData, one per block in the loop
        last_y: Optional[np.ndarray] = None


def get_index(start, size):
        if size == 0:
                return []
        elif size == 1:
                return [start]
        else:
                return list(range(start, start + size))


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
        def solve(self, residual: Callable[[np.ndarray], np.ndarray],
                        y0: np.ndarray) -> np.ndarray:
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
                y, _info, ier, msg = fsolve(residual, y0, xtol=self.xtol,
                                            maxfev=self.maxfev, full_output=True)
                y = np.atleast_1d(y)
                if ier != 1:
                        res_norm = float(np.max(np.abs(residual(y)))) if y.size else 0.0
                        if res_norm > self.ftol:
                                raise AlgebraicLoopError(
                                        f"algebraic loop failed to converge "
                                        f"(max|residual|={res_norm:.3g}): {msg.strip()}")
                return y


class System:
        def __init__(self, algebraic_solver: Optional[AlgebraicSolver] = None):
                self.blocks = []
                self.blocks_spec = {}
                self.block_order = []
                self.eval_plan = []         # output-pass plan: BlockData | AlgebraicGroup
                self.connections = []
                self.outnames = []
                self.exit_flag = False
                self.total_num_states = 0
                self.total_num_discrete = 0
                self.total_num_outputs = 0
                self.clocks = []
                self.events_spec = []      # (block, BlockData, adapted EventHandler)
                self.graph = None
                self.algebraic_solver = algebraic_solver or FsolveAlgebraicSolver()

        def add(self, blk):
                if blk in self.blocks_spec:
                        raise ValueError(f"Registration failed: '{blk}' already exists.")

                idx_outputs = get_index(self.total_num_outputs, blk.num_outputs)
                idx_states = get_index(self.total_num_states, blk.num_states)
                idx_discrete = get_index(self.total_num_discrete, blk.num_discrete)

                spec = BlockSpec(blk, state_index=idx_states,
                                 discrete_index=idx_discrete, output_index=idx_outputs)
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
                if output_blk not in self.blocks_spec:
                        raise WiringError(f"{output_blk} not in system")
                if input_blk not in self.blocks_spec:
                        raise WiringError(f"{input_blk} not in system")
                if not (0 <= output_idx < output_blk.num_outputs):
                        raise WiringError(
                                f"{output_blk.name} has no output port {output_idx}")
                if not (0 <= input_idx < input_blk.num_inputs):
                        raise WiringError(
                                f"{input_blk.name} has no input port {input_idx}")
                self.connections.append(
                        Connection(output_blk, output_idx, input_blk, input_idx))

        def compile(self):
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
                data_of = {}
                for blk in self.blocks:
                        input_idx = [None] * blk.num_inputs
                        for conn in self.connections:
                                if conn.input_block == blk:
                                        input_idx[conn.input_index] = \
                                                self.blocks_spec[conn.output_block] \
                                                .output_index[conn.output_index]
                        data_of[blk] = BlockData(blk, input_idx,
                                         self.blocks_spec[blk].state_index,
                                         self.blocks_spec[blk].output_index)

                # ---- 3. condense strongly-connected components -------------------
                # A singleton SCC with no self-loop is a plain block, evaluated
                # directly. Any other SCC (a real cycle, or a lone block that
                # feeds itself) becomes an AlgebraicGroup, solved as one unit.
                # The condensation is always a DAG, so this always succeeds.
                condensation = nx.condensation(self.graph)
                self.eval_plan = []
                self.block_order = []
                for node in nx.topological_sort(condensation):
                        members = condensation.nodes[node]["members"]
                        if len(members) == 1 and not self.graph.has_edge(
                                        next(iter(members)), next(iter(members))):
                                (blk,) = members
                                self.eval_plan.append(data_of[blk])
                                self.block_order.append(data_of[blk])
                        else:
                                group_blocks = [data_of[blk] for blk in members]
                                self.eval_plan.append(AlgebraicGroup(group_blocks))
                                self.block_order.extend(group_blocks)

                # ---- 4. collect events (adapted) with their block's indices ----
                self.events_spec = []
                for blk in self.blocks:
                        for eh in blk._events_adapt:
                                self.events_spec.append((blk, data_of[blk], eh))

                return self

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
                out = np.zeros(self.total_num_outputs)
                for step in self.eval_plan:
                        if isinstance(step, AlgebraicGroup):
                                self._solve_group(step, t, x, out)
                        else:
                                data = step
                                if data.model.has_outputs:
                                        u = self._local_input(data, out)
                                        xb = x[data.state_index] if data.model.has_states else None
                                        out[data.output_index] = \
                                                data.model.evaluate_output(t, xb, None, u)
                return out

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
                                        out[data.output_index] = \
                                                data.model.evaluate_output(t, xb, None, u)
                        return out[idx] - y

                y0 = group.last_y if group.last_y is not None else out[idx].copy()
                y_sol = np.asarray(self.algebraic_solver.solve(residual, y0))
                residual(y_sol)                     # leave `out` at the converged values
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
                                u = self._local_input(data, out)
                                dx[data.state_index] = data.model.evaluate_derivative(
                                        t, x[data.state_index], None, u)
                return dx

        def update_blocks(self, blks, t, x):
                # through the adapter, so update() may declare any of (t, x, xd, u)
                out = self._compute_outputs(t, x)
                for blk in blks:
                        data = next((d for d in self.block_order if d.model == blk), None)
                        if data is None:
                                blk.evaluate_update(t, x, None, None)
                        else:
                                u = self._local_input(data, out)
                                blk.evaluate_update(t, x, None, u)

        def get_events_list(self):
                """Events in the solve_ivp format: callables event(t, X) with
                .terminal / .direction attributes, built from each block's
                adapted EventHandlers and its global index mapping.

                (This is the working version of the old generate_track_event.)
                """
                all_events = []
                for blk, data, eh in self.events_spec:
                        def event_function(t, X, data=data, eh=eh):
                                out = self._compute_outputs(t, X)
                                u = self._local_input(data, out)
                                xb = X[data.state_index] if data.model.has_states else []
                                return eh.event(t, xb, None, u)
                        event_function.terminal = True
                        event_function.direction = eh.direction
                        all_events.append(event_function)
                return all_events

        def initialize(self):
                for blk in self.blocks:
                        blk.initialize()

        def finish(self):
                for blk in self.blocks:
                        blk.finish()

        def info(self):
                msg = ""
                msg += '\nMetadata\n'
                msg += '========\n'
                msg += f"\ttotal_num_outputs: {self.total_num_outputs}\n"
                msg += f"\ttotal_num_states: {self.total_num_states}\n"
                msg += f"\ttotal_num_discrete: {self.total_num_discrete}\n"

                msg += '\nBlocks (evaluation order)\n'
                msg += '=========================\n'
                for data in self.block_order:
                        spec = self.blocks_spec[data.model]
                        msg += f"\t{data.model} {spec}\n"

                msg += '\nAlgebraic Loops\n'
                msg += '===============\n'
                loops = [s for s in self.eval_plan if isinstance(s, AlgebraicGroup)]
                if not loops:
                        msg += "\t(none)\n"
                else:
                        for i, grp in enumerate(loops):
                                names = ", ".join(d.model.name for d in grp.blocks)
                                msg += f"\t[{i}] {{{names}}} solved by " \
                                       f"{type(self.algebraic_solver).__name__}\n"

                msg += '\nConnections\n'
                msg += '===========\n'
                for conn in self.connections:
                        global_idx = self.blocks_spec[conn.output_block] \
                                .output_index[conn.output_index]
                        msg += f"\t{conn.output_block.name}[{conn.output_index}] " \
                               f"({global_idx}) >> " \
                               f"{conn.input_block.name}[{conn.input_index}]\n"

                msg += '\nOutputs\n'
                msg += '=======\n'
                out = {}
                for blk, blk_data in self.blocks_spec.items():
                        for counter, idx in enumerate(blk_data.output_index):
                                out[idx] = namedtuple('OutputData', ['block', 'index'])(blk, counter)
                for idx in range(self.total_num_outputs):
                        msg += f'\t{idx} {out[idx].block.name}[{out[idx].index}] {out[idx].block.outputs[out[idx].index]}\n'

                msg += '\nStates\n'
                msg += '=======\n'
                out = {}
                for blk, blk_data in self.blocks_spec.items():
                        for counter, idx in enumerate(blk_data.state_index):
                                out[idx] = namedtuple('StateData', ['block', 'index'])(blk, counter)
                for idx in range(self.total_num_states):
                        msg += f'\t{idx} {out[idx].block.name}[{out[idx].index}] {out[idx].block.states[out[idx].index]}\n'

                msg += '\nEvents\n'
                msg += '======\n'
                for blk, data, eh in self.events_spec:
                        msg += f"\t{blk.name}: {eh.name} (direction={eh.direction})\n"

                msg += '\nClocks\n'
                msg += '======\n'
                for c in self.clocks:
                        msg += f"{c.name}: {len(c.blocks)} bound block(s)\n"

                msg += '\nGraph\n'
                msg += '=====\n'
                msg += "\tNodes:" + str(self.graph.nodes()) + '\n'
                msg += "\tEdges:" +  str(self.graph.edges()) + '\n'
                msg += "\tAdjacency:" +str(dict(self.graph.adjacency())) + '\n'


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
                                "math": "#475569"
                        }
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
                                        if curr.__class__.__name__ in ("Step", "Sine", "Constant", "Sum", "Integrator", "SecondOrderIntegrator"):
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
                        '  <defs>',
                        '    <pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse">',
                        f'      <circle cx="2" cy="2" r="1" fill="{cfg["grid_color"]}" />',
                        '    </pattern>',
                        '    <filter id="shadow" x="-15%" y="-15%" width="130%" height="130%">',
                        f'      <feDropShadow dx="2" dy="2" stdDeviation="3" flood-opacity="{cfg["shadow_opacity"]}" />',
                        '    </filter>',
                        '    <marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
                        f'      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="{cfg["stroke_color_signal"]}" />',
                        '    </marker>',
                        '  </defs>',
                        '  <rect width="100%" height="100%" fill="url(#grid)" />'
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
                                                lines.append(f'  <text x="{label_x}" y="{label_y}" font-size="{cfg["font_size_class"]}px" font-family="{cfg["font_family"]}" fill="{cfg["muted_text_color"]}">{port_obj.name}</text>')
                                else:
                                        # General feedback routing (fallback)
                                        x_right = p_src[0] + 20
                                        x_left = p_dst[0] - 20
                                        y_bypass = max(p_src[1], p_dst[1]) + 45
                                        path_d = f"M {p_src[0]} {p_src[1]} L {x_right} {p_src[1]} L {x_right} {y_bypass} L {x_left} {y_bypass} L {x_left} {p_dst[1]} L {p_dst[0]} {p_dst[1]}"

                        # Draw the line
                        lines.append(f'  <path d="{path_d}" fill="none" stroke="{cfg["stroke_color_signal"]}" stroke-width="{cfg["stroke_width_signal"]}" marker-end="url(#arrow)" />')

                        # Draw output port metadata label for feedback blocks if present
                        if conn.output_block in feedback_blocks:
                                port_obj = conn.output_block.outputs[conn.output_index]
                                if port_obj and getattr(port_obj, "name", None):
                                        label_x = p_src[0] - 15
                                        label_y = p_src[1] - 5
                                        lines.append(f'  <text x="{label_x}" y="{label_y}" font-size="{cfg["font_size_class"]}px" font-family="{cfg["font_family"]}" fill="{cfg["muted_text_color"]}" text-anchor="end">{port_obj.name}</text>')

                        # Draw sum block sign if destination is a Sum block
                        if conn.input_block.__class__.__name__ == "Sum":
                                # Get sign
                                signs = getattr(conn.input_block, "signs", [])
                                if conn.input_index < len(signs):
                                        sign = signs[conn.input_index]
                                        # position sign relative to target port
                                        if conn.input_index == 0: # left input
                                                sign_x, sign_y = p_dst[0] - 10, p_dst[1] - 5
                                        elif conn.input_index == 1: # bottom input
                                                sign_x, sign_y = p_dst[0] + 5, p_dst[1] + 12
                                        else: # top input
                                                sign_x, sign_y = p_dst[0] + 5, p_dst[1] - 8
                                        lines.append(f'  <text x="{sign_x}" y="{sign_y}" font-size="{cfg["font_size_label"]}px" font-weight="{cfg["font_weight_label"]}" font-family="{cfg["font_family"]}" fill="{cfg["stroke_color_signal"]}" text-anchor="middle">{sign}</text>')

                # Draw blocks
                for blk in self.blocks:
                        left, top = coords[blk]
                        color = get_blk_color(blk)

                        if blk.__class__.__name__ == "Sum":
                                cx = left + box_width / 2
                                cy = top + box_height / 2
                                r = 20
                                # Circle for Summing block
                                lines.append(f'  <circle cx="{cx}" cy="{cy}" r="{r}" fill="{cfg["bg_color"]}" stroke="{color}" stroke-width="{cfg["stroke_width_block"]}" filter="url(#shadow)" />')
                                lines.append(f'  <text x="{cx}" y="{cy + 4}" font-size="15px" font-weight="bold" font-family="{cfg["font_family"]}" text-anchor="middle" fill="{cfg["text_color"]}">Σ</text>')
                                lines.append(f'  <text x="{cx}" y="{cy - r - 8}" font-size="{cfg["font_size_label"]}px" font-weight="{cfg["font_weight_label"]}" font-family="{cfg["font_family"]}" text-anchor="middle" fill="{cfg["text_color"]}">{blk.name}</text>')
                        else:
                                # Rectangle for normal block
                                lines.append(f'  <rect x="{left}" y="{top}" width="{box_width}" height="{box_height}" rx="{cfg["border_radius"]}" ry="{cfg["border_radius"]}" fill="{cfg["bg_color"]}" stroke="{color}" stroke-width="{cfg["stroke_width_block"]}" filter="url(#shadow)" />')
                                
                                # Text: Block Name (bold)
                                text_y1 = top + 26
                                lines.append(f'  <text x="{left + box_width/2}" y="{text_y1}" font-size="{cfg["font_size_title"]}px" font-weight="{cfg["font_weight_title"]}" font-family="{cfg["font_family"]}" text-anchor="middle" fill="{cfg["text_color"]}">{blk.name}</text>')
                                
                                # Text: Class Name (smaller, lighter)
                                text_y2 = top + 42
                                lines.append(f'  <text x="{left + box_width/2}" y="{text_y2}" font-size="{cfg["font_size_class"]}px" font-family="{cfg["font_family"]}" text-anchor="middle" fill="{cfg["muted_text_color"]}">{blk.__class__.__name__}</text>')

                # Draw external output arrows pointing to the right
                for blk, port_idx in output_ports:
                        if blk in coords:
                                p_src = get_port_pos(blk, "out", port_idx)
                                x_src, y_src = p_src
                                x_dst = x_src + 45
                                path_d = f"M {x_src} {y_src} L {x_dst} {y_src}"
                                lines.append(f'  <path d="{path_d}" fill="none" stroke="{cfg["stroke_color_signal"]}" stroke-width="{cfg["stroke_width_signal"]}" marker-end="url(#arrow)" />')
                                
                                # Draw label above output arrow
                                port_obj = blk.outputs[port_idx]
                                port_name = getattr(port_obj, "name", "") or "y"
                                label_x = x_src + 20
                                label_y = y_src - 5
                                lines.append(f'  <text x="{label_x}" y="{label_y}" font-size="{cfg["font_size_label"]}px" font-weight="{cfg["font_weight_label"]}" font-family="{cfg["font_family"]}" fill="{cfg["stroke_color_signal"]}" text-anchor="middle">{port_name}</text>')

                lines.append('</svg>')
                return "\n".join(lines)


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
        """
        t: np.ndarray
        y: np.ndarray
        status: int
        success: bool
        message: str = ""
        t_events: list = field(default_factory=list)
        y_events: list = field(default_factory=list)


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


class ScipySolver(Solver):
        """Default Solver backend: wraps scipy.integrate.solve_ivp."""

        def __init__(self, method: str = "RK45", rtol: float = 1e-8, atol: float = 1e-10):
                self.method = method
                self.rtol = rtol
                self.atol = atol

        def integrate(self, fun, t_span, y0, events=None, max_step=np.inf) -> SolverResult:
                sol = solve_ivp(fun, t_span, y0,
                                events   = events,
                                method   = self.method,
                                rtol     = self.rtol,
                                atol     = self.atol,
                                max_step = max_step)

                return SolverResult(t=sol.t, y=sol.y, status=sol.status,
                                    success=sol.success, message=sol.message,
                                    t_events=sol.t_events, y_events=sol.y_events)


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

        def __init__(self,
                        system: System,
                        solver: Optional[Solver] = None,
                        method: str = "RK45",
                        rtol: float = 1e-8,
                        atol: float = 1e-10,
        ):
                self.system = system
                self.solver = solver or ScipySolver(method=method, rtol=rtol, atol=atol)
                #self.log = []

        def run(self, t_start=0.0, t_final=10.0, dt_max=np.inf):
                if not self.system.block_order:
                        self.system.compile()
                if self.system.total_num_states == 0:
                        return self.simulate_nostates(self.system, t_start, t_final, dt_max)
                else:
                        return self.simulate_scipy(self.system, t_start, t_final, dt_max)

        # ------------------------------------------------------------------
        def simulate_nostates(self, sys, t_start, t_final, dt_max):
                """Purely discrete/algebraic system: sample outputs on a grid,
                applying clock updates at region starts. There is no ODE
                solver in this path to root-find block events, so their sign
                changes are detected between consecutive grid points and the
                handlers applied at the first sample past the crossing
                (switching lag is bounded by the grid step dt)."""
                dt = dt_max if np.isfinite(dt_max) else (t_final - t_start) / 1000.0
                X_null = np.array([])

                scheduler = Scheduler()
                scheduler.clocks = list(sys.clocks)
                regions = scheduler.get_regions(t_start=t_start, t_end=t_final)

                all_events = sys.get_events_list()
                prev_vals = [None] * len(all_events)

                t_array = np.empty(0)
                y_array = np.empty((sys.total_num_outputs, 0))

                sys.initialize()
                try:
                        for region in regions:
                                for clk in region.clock_handlers:
                                        sys.update_blocks(clk.blocks,
                                                          region.t_start, X_null)
                                        clk.call_handlers(region.t_start)
                                grid = np.arange(region.t_start, region.t_final, dt)
                                for t_cur in grid:
                                        for i, ((blk, data, eh), ev_fn) in enumerate(
                                                        zip(sys.events_spec, all_events)):
                                                value = ev_fn(t_cur, X_null)
                                                prev = prev_vals[i]
                                                prev_vals[i] = value
                                                if prev is None:
                                                        continue
                                                rising = prev < 0.0 <= value
                                                falling = prev > 0.0 >= value
                                                if not ((eh.direction >= 0 and rising) or
                                                        (eh.direction <= 0 and falling)):
                                                        continue
                                                out = sys._compute_outputs(t_cur, X_null)
                                                u = sys._local_input(data, out)
                                                eh.handler(t_cur, [], None, u)
                                                # the handler may flip the mode the
                                                # event function branches on
                                                prev_vals[i] = ev_fn(t_cur, X_null)
                                        Y_cur = sys.output(t_cur, X_null)
                                        t_array = np.append(t_array, t_cur)
                                        y_array = np.append(
                                                y_array,
                                                Y_cur.reshape((sys.total_num_outputs, 1)),
                                                axis=1)
                except StopSimulation:
                        pass
                sys.finish()
                return t_array, y_array

        # ------------------------------------------------------------------
        def simulate_scipy(self, sys, t_start, t_final, dt_max):
                """Hybrid loop: integrate each clock-bounded Region with
                solve_ivp, tracking every block event; on a termination event,
                apply the block's handler and resume inside the same region."""

                logger.debug("START simulate_scipy()")

                # history arrays: time, global state and global output vectors
                t_array = np.empty(0)
                x_array = np.empty((sys.total_num_states, 0))
                y_array = np.empty((sys.total_num_outputs, 0))
                events_log = []

                X_initial = sys.initial()

                scheduler = Scheduler()
                scheduler.clocks = list(sys.clocks)
                regions = scheduler.get_regions(t_start=t_start, t_end=t_final)

                # events in the solve_ivp format (terminal, with direction)
                all_events = sys.get_events_list()

                def append_solution(sol):
                        num_samples = sol.y.shape[1]
                        y_sol = np.empty((sys.total_num_outputs, num_samples))
                        for i in range(num_samples):
                                y_sol[:, i] = sys.output(sol.t[i], sol.y[:, i])
                        nonlocal t_array, x_array, y_array
                        t_array = np.append(t_array, sol.t)
                        x_array = np.append(x_array, sol.y, axis=1)
                        y_array = np.append(y_array, y_sol, axis=1)

                sys.initialize()
                try:
                        for region in regions:
                                logger.debug("REGION %s %s", region.t_start, region.t_final)
                                # ---- clock updates at the START of the region ----
                                for clk in region.clock_handlers:
                                        logger.debug("UPDATE")
                                        sys.update_blocks(clk.blocks, region.t_start, X_initial)
                                        clk.call_handlers(region.t_start)

                                # ---- integrate the region, re-entering after events
                                logger.debug("SOLVE")
                                t_cur = region.t_start
                                stalled = 0          # zero-progress event guard
                                while t_cur < region.t_final - self.TIME_TOL:
                                        t_before = t_cur
                                        sol = self.solver.integrate(
                                                sys.derivative,
                                                (t_cur, region.t_final),
                                                X_initial,
                                                events   = all_events or None,
                                                max_step = dt_max)

                                        if not sol.success:
                                                raise RuntimeError(
                                                        f"integration failed at t={t_cur}: "
                                                        f"{sol.message}")

                                        logger.debug("APPEND. status %s", sol.status)
                                        append_solution(sol)
                                        t_cur = sol.t[-1]
                                        X_initial = sol.y[:, -1].copy()

                                        # A termination event occurred.
                                        if sol.status == 1:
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
                                                                        f"gate the event by mode)")
                                                else:
                                                        stalled = 0

                                                # earliest fired event defines the instant
                                                t_hits = [te[0] for te in sol.t_events if len(te)]
                                                t_event = min(t_hits)
                                                for te, ye in zip(sol.t_events, sol.y_events):
                                                        if len(te) and abs(te[0] - t_event) < 1e-12:
                                                                X_initial = ye[0].copy()
                                                t_cur = float(t_event)

                                                logger.debug("EVENT t_cur %s %s", t_cur, sol.t_events)

                                                # Iterate over ALL events and handle every
                                                # one that is at zero now, since solve_ivp
                                                # does not report additional simultaneous
                                                # events:
                                                # https://stackoverflow.com/questions/60136367
                                                out = sys._compute_outputs(t_cur, X_initial)
                                                for (blk, data, eh), ev_fn in zip(sys.events_spec, all_events):
                                                        # call the event function
                                                        logger.debug("HANDLER %s %s", blk.name, ev_fn)
                                                        value = ev_fn(t_cur, X_initial)
                                                        if np.isclose(value, 0.0, atol=self.EVENT_TOL * 1e3) \
                                                           or abs(value) < 1e-6:
                                                                u = sys._local_input(data, out)
                                                                xb = X_initial[data.state_index] \
                                                                        if data.model.has_states \
                                                                        else []
                                                                ret = eh.handler(t_cur, xb, None, u)
                                                                if ret is not None and data.model.has_states:
                                                                        X_initial[data.state_index] = ret
                                                                events_log.append((t_cur, blk.name, eh.name))

                                                # record the post-jump state
                                                y_post = sys.output(t_cur, X_initial)
                                                t_array = np.append(t_array, t_cur)
                                                x_array = np.append(x_array, X_initial.reshape(-1, 1), axis=1)
                                                y_array = np.append(y_array, y_post.reshape(-1, 1), axis=1)
                except StopSimulation:
                        pass
                sys.finish()

                logger.debug("END simulate_scipy()")

                self.events_log = events_log
                return t_array, y_array
