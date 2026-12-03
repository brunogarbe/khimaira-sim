"""
Symbolic fusion: collapse a whole block diagram into one expression.

blocksim evaluates a diagram the way it is drawn -- a Python call per
block per step, an input vector gathered per block, an output vector
written back. That is what makes the engine general, and it is also
most of the cost of a small model: for a ten-block diagram the
arithmetic is a handful of floating-point operations wrapped in a few
hundred dictionary lookups and array allocations.

`fuse()` walks the compiled evaluation order once, substituting each
block's symbolic output into whatever it feeds, and ends with a single
sympy expression per state derivative and per output channel. Those are
lambdified into plain numpy functions, so a step costs one call instead
of one per block. The same expressions differentiate, which gives an
*analytic* Jacobian -- exact where `System.jacobian_sparsity()` only
gives the structure and `solve_ivp` only gives finite differences.

    fused = system.fuse()
    fused.derivative(0.0, x)      # one call, no per-block dispatch
    fused.jacobian(0.0, x)        # exact df/dx

`Simulator` picks it up automatically once a system has been fused: the
integration runs on the fused right-hand side and the implicit methods
get the analytic Jacobian. Events, clocks and output recording keep
going through the ordinary path, so nothing else changes.

What can be fused
-----------------
Every block in the continuous part of the diagram has to be able to
write itself down. Blocks that cannot -- a table lookup, a file source,
the F-16's aerodynamic buildup -- make the whole diagram unfusible, and
`fuse()` says which block and why rather than silently falling back. So
do event handlers, mass matrices and clock tick handlers. A clock by
itself is fine: `Step` keeps one only so the solver lands on its
discontinuity, which changes no equations.

Clocked blocks: the continuous subgraph between them
----------------------------------------------------
A zero-order hold does change the equations -- but only AT a tick, and
the scheduler already cuts the timeline there. Inside one region the
held value is a constant, which is the whole premise of the split, so
the continuous blocks *between* the clocked ones do have one fixed set
of equations::

    dx/dt = f(t, x, p)        p = the held values

So the clocked blocks are the cut. They keep running through the
ordinary per-block path, once per tick, and their outputs are compiled
in as free parameters `p0, p1, ...`; everything between them is fused
as before. At each region boundary the engine calls `refresh_held()`,
which re-reads those outputs into a vector -- **no re-fusing, no second
`lambdify`, the same compiled call handed different numbers**. The
Jacobian is df/dx at fixed `p`, which is exactly right inside a region
and never used across one, because the integrator restarts at every
boundary anyway.

A clocked block may stand in for a constant only if it really is one:
no continuous states, an `output()` that does not read `u` (a discrete
block samples in `update()` and reports the held value from `output()`,
which is the contract `blocksim.discrete` already follows), and an
output that does not vary with `t` -- probed at `fuse()` time rather
than assumed, so a first-order hold is refused instead of silently
integrated as a staircase.

Algebraic loops
---------------
A loop that is **linear in its own outputs** is solved in closed form and
substituted, so the Newton iteration the numeric engine would run at
every derivative evaluation disappears entirely -- which is the largest
single saving fusion can make, and the reason to fuse a controlled plant
at all. Nonlinear loops are refused by name; sympy can sometimes solve
those, but only sometimes, and would hand back several branches with no
way to know which one the run is on. The numeric solver keeps them.

Two ways to make a block fusible. Built-in blocks are handled by the
registry at the bottom of this module, which keeps sympy out of the
numeric block libraries -- sympy is an optional dependency. Your own
blocks override `symbolic_output()` / `symbolic_derivative()`, which
take precedence over the registry.

Requires sympy: ``pip install blocksim[symbolic]``.
"""

import numpy as np

from ._logging import get_logger
from .core import AlgebraicGroup, Block, PartialOutputs, _declares

__all__ = ["FusedSystem", "FusionError", "fuse", "symbolic_registry"]

log = get_logger("analysis")

#: past this many unknowns, a closed-form loop solution is worth a warning
_LOOP_WARN = 12


def _min(*args):
    """`Min` for the lambdified expressions.

    `min` inside a lambdified function resolves to `numpy.min`, which is
    a REDUCTION over one array -- called with two scalars it raises
    rather than comparing them. This is the two-argument comparison the
    expression means, with the array form kept as a fallback.
    """
    try:
        return min(args)
    except (ValueError, TypeError):  # arrays: the comparison is ambiguous
        return np.minimum.reduce(np.broadcast_arrays(*args))


def _max(*args):
    """`Max` for the lambdified expressions. See `_min`."""
    try:
        return max(args)
    except (ValueError, TypeError):
        return np.maximum.reduce(np.broadcast_arrays(*args))


def _dirac_delta(value, *_):
    """The derivative of a switch, as a Jacobian entry: zero.

    `Sign`, `Abs`, `Saturation` and `DeadZone` all write themselves down
    with `sign` or `Heaviside`, and differentiating either produces
    `DiracDelta(u)` -- zero everywhere with an impulse at the switch.
    Nothing in numpy is called that, so the compiled Jacobian raised
    `NameError` the first time an implicit solver asked for it. An
    explicit method never asks, which is why a diagram with a `Sign` in
    it ran fine on RK45 and died on BDF.

    Zero is the answer to give. It is the derivative almost everywhere,
    it is what a finite-difference Jacobian reports anywhere but exactly
    on the crossing, and an unbounded entry AT the crossing is no use to
    a Newton step. A discontinuity that matters to the solver is a job
    for an event handler, which stops on it exactly -- not for the
    Jacobian, which only has to be right between them.
    """
    return np.zeros(np.shape(value)) if np.ndim(value) else 0.0


#: Names the generated code resolves against, on top of numpy. These
#: also become the printer's `user_functions`, which is what lets the
#: generated source call them by name.
_MODULES = [{"min": _min, "max": _max, "DiracDelta": _dirac_delta}, "numpy"]

_printer_class = None


def _scalar_printer():
    """The code printer `lambdify` compiles the expressions with.

    sympy's NumPy printer assumes it is generating ARRAY code, and pays
    for that assumption on every branch:

    ==========  ==========================================  =========
    construct   what NumPyPrinter emits                     per call
    ==========  ==========================================  =========
    Heaviside   ``select([less(z, 0), True], [0, 1], ...)``  14.6 us
    Piecewise   ``select([...], [...], default=nan)``        14.8 us
    Min / Max   ``amin`` / ``amax`` over a built list         3.4 us
    plain       arithmetic                                    0.8 us
    ==========  ==========================================  =========

    Each of those builds intermediate arrays and runs a ufunc to pick a
    single float out of them. A fused right-hand side is a few
    microseconds all told, so one `Step`, `DeadZone` or `Saturation` in
    a diagram cost more than every other block in it put together -- a
    10-state modal body fused to 5.4 us per call with a constant drive
    and 27.2 us with a step.

    blocksim never evaluates these on arrays. `solve_ivp` hands the
    right-hand side one scalar `t` and one state vector, and `lambdify`
    unpacks that vector into scalars before the expression runs, so
    every leaf in it is a scalar at call time. So the branches are
    printed the way the plain Python printer prints them -- a lazy
    conditional and a two-argument comparison -- which is 18-20x faster
    and identical in value. Handed an array anyway, the conditionals
    raise `ValueError` rather than answering wrongly.
    """
    global _printer_class
    if _printer_class is None:
        from sympy.printing.numpy import NumPyPrinter
        from sympy.printing.pycode import PythonCodePrinter

        class _ScalarPrinter(NumPyPrinter):
            # Piecewise covers Heaviside too: the NumPy printer rewrites
            # one into the other before printing it.
            _print_Piecewise = PythonCodePrinter._print_Piecewise
            _print_Min = PythonCodePrinter._print_Min
            _print_Max = PythonCodePrinter._print_Max
            # `a < b` rather than `numpy.less(a, b)`; without this the
            # conditional above still pays for a ufunc to decide it
            _print_Relational = PythonCodePrinter._print_Relational

        _printer_class = _ScalarPrinter

    # These are the settings `lambdify` gives the printer it builds for
    # itself, and they are NOT defaults -- handed a bare class it
    # constructs one with none of them. `allow_unknown_functions` is the
    # load-bearing one: differentiating `sign(x)` produces `DiracDelta`,
    # which no printer has a rule for, and a strict printer raises
    # instead of emitting the call lambdify would have. `user_functions`
    # is what keeps `_MODULES` reachable by name.
    #
    # A fresh instance each time: a code printer accumulates per-run
    # state (unsupported nodes, number symbols) as it prints.
    return _printer_class(
        {
            "fully_qualified_modules": False,
            "inline": True,
            "allow_unknown_functions": True,
            "user_functions": {name: name for name in _MODULES[0]},
        }
    )


class FusionError(RuntimeError):
    """A diagram cannot be written down as one expression."""


def _require_sympy():
    try:
        import sympy
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise FusionError(
            "symbolic fusion needs sympy: pip install blocksim[symbolic]"
        ) from exc
    return sympy


# ==============================================================================
# the fused system
# ==============================================================================
class FusedSystem:
    """One expression for the whole diagram, compiled to numpy.

    Built by `System.fuse()`. Holds the sympy expressions (`.derivative_expr`,
    `.output_expr`, `.jacobian_expr`) alongside the compiled callables, so a
    fused model can be printed, differentiated further, or handed to a code
    generator.
    """

    def __init__(self, system, cse=True):
        sympy = _require_sympy()
        if not system.block_order:
            system.compile()

        self.system = system
        self.n_states = system.total_num_states
        self.n_outputs = system.total_num_outputs

        #: the clocked blocks, whose outputs enter as held parameters
        self.held_blocks = _partition(system)

        self.t = sympy.Symbol("t", real=True)
        self.x = [sympy.Symbol(f"x{i}", real=True) for i in range(self.n_states)]

        self.p, held_syms = [], {}
        for blk in self.held_blocks:
            symbols = [
                sympy.Symbol(f"p{len(self.p) + k}", real=True)
                for k in range(blk.num_outputs)
            ]
            self.p.extend(symbols)
            if symbols:
                held_syms[id(blk)] = symbols
        self.n_held = len(self.p)
        self.held = np.zeros(self.n_held)
        self._held_out = [blk for blk in self.held_blocks if blk.num_outputs]
        if self.n_held:
            self.refresh_held(0.0)

        self.output_expr = _fuse_outputs(system, self.t, self.x, sympy, held_syms)
        self.derivative_expr = _fuse_derivatives(
            system, self.t, self.x, self.output_expr, sympy
        )

        args = [self.t]
        if self.n_states:
            args.append(self.x)
        if self.n_held:
            args.append(self.p)
        args = tuple(args)
        self._output = _compile(sympy, args, self.output_expr, cse)

        if self.n_states:
            self._derivative = _compile(sympy, args, self.derivative_expr, cse)
            self._build_jacobian(sympy, args, cse)
        else:
            self._derivative = None
            self._jacobian = None
            self._jac_rows = np.empty(0, dtype=np.intp)
            self._jac_cols = np.empty(0, dtype=np.intp)

        log.debug(
            "fused %d of %d blocks -> %d derivative and %d output "
            "expression(s), %d held parameter(s)",
            len(system.blocks) - len(self.held_blocks),
            len(system.blocks),
            self.n_states,
            self.n_outputs,
            self.n_held,
        )

    def _build_jacobian(self, sympy, args, cse):
        """Differentiate only where a derivative CAN be nonzero.

        `Matrix(f).jacobian(Matrix(x))` differentiates every one of the
        n^2 pairs and returns a dense matrix, almost all of it the
        symbolic zero. A block diagram is not dense: an 80-state chain of
        lags has 159 nonzeros out of 6,400, and the cost of finding that
        out the expensive way grows as n^2 in both time and memory.

        `expr.free_symbols` says which states an expression mentions at
        all, and a derivative with respect to anything else is zero
        without asking sympy. So only those pairs are differentiated, and
        only those are compiled -- into a flat data vector, with the
        (row, column) structure kept alongside it.
        """
        index_of = {sym: j for j, sym in enumerate(self.x)}
        rows, cols, entries = [], [], []
        for i, expr in enumerate(self.derivative_expr):
            mentioned = sorted(
                (index_of[sym] for sym in expr.free_symbols if sym in index_of)
            )
            for j in mentioned:
                entry = sympy.diff(expr, self.x[j])
                if entry != 0:
                    rows.append(i)
                    cols.append(j)
                    entries.append(entry)

        self._jac_rows = np.asarray(rows, dtype=np.intp)
        self._jac_cols = np.asarray(cols, dtype=np.intp)
        self._jacobian = (
            sympy.lambdify(
                args,
                sympy.Matrix(entries),
                _MODULES,
                printer=_scalar_printer(),
                cse=cse,
            )
            if entries
            else None
        )
        log.debug(
            "fused jacobian: %d structural nonzeros of %d",
            len(entries),
            self.n_states * self.n_states,
        )

    @property
    def jacobian_expr(self):
        """The dense symbolic df/dx.

        Materialised on demand: it is n^2 expressions, which is exactly
        the cost `_build_jacobian` avoids paying up front. Nothing in the
        engine needs it -- it is here for inspection.
        """
        import sympy

        if not self.n_states:
            return sympy.Matrix.zeros(0, 0)
        return sympy.Matrix(self.derivative_expr).jacobian(sympy.Matrix(self.x))

    # ---- held parameters ---------------------------------------------------
    def refresh_held(self, t):
        """Re-read the clocked blocks' outputs into the parameter vector.

        The engine calls this at every region boundary, once the tick
        handlers have run, and the compiled expressions then treat those
        values as constants for the whole region -- which is what a
        zero-order hold is. Nothing is recompiled: the same lambdified
        call is handed different numbers.
        """
        i = 0
        for blk in self._held_out:
            width = blk.num_outputs
            self.held[i : i + width] = np.atleast_1d(
                blk.evaluate_output(t, None, None, None)
            )
            i += width
        return self.held

    def _pack(self, t, x):
        """The argument tuple these expressions were lambdified for."""
        if self.n_states:
            return (t, x, self.held) if self.n_held else (t, x)
        return (t, self.held) if self.n_held else (t,)

    # ---- the compiled maps -------------------------------------------------
    def derivative(self, t, x):
        """dx/dt, from one call instead of one per block."""
        if self._derivative is None:
            return np.zeros(0)
        return np.asarray(self._derivative(*self._pack(t, x)), dtype=float).ravel()

    def output(self, t, x):
        """The full global output vector, in `System.output`'s layout."""
        return np.asarray(self._output(*self._pack(t, x)), dtype=float).ravel()

    def _jacobian_data(self, t, x):
        """The structural nonzeros of df/dx at (t, x), in row order."""
        if self._jacobian is None:
            return np.zeros(0)
        return np.asarray(self._jacobian(*self._pack(t, x)), dtype=float).ravel()

    def jacobian(self, t, x):
        """Exact df/dx -- differentiated, not finite-differenced.

        Dense, because that is what it has always returned and what is
        convenient to look at. `jacobian_sparse` is the same numbers
        without the n^2 array.
        """
        out = np.zeros((self.n_states, self.n_states))
        if self._jacobian is not None:
            out[self._jac_rows, self._jac_cols] = self._jacobian_data(t, x)
        return out

    def jacobian_sparse(self, t, x):
        """Exact df/dx as a CSR matrix.

        `solve_ivp` takes a sparse Jacobian callable for BDF and Radau,
        and for a diagram of any size this is the form to give it: the
        dense array is n^2 floats -- 800 MB at 10,000 states -- for a
        structure that is usually a few entries per row.
        """
        from scipy.sparse import coo_matrix

        n = self.n_states
        data = self._jacobian_data(t, x)
        return coo_matrix(
            (data, (self._jac_rows, self._jac_cols)), shape=(n, n)
        ).tocsr()

    # ---- checking ----------------------------------------------------------
    def verify(self, samples=25, seed=0, t_span=(0.0, 1.0), scale=1.0):
        """Largest disagreement with the unfused diagram, over random
        (t, x). The fused form is supposed to be the *same* model, so
        this should come back at round-off.

        Returns (max derivative difference, max output difference).
        """
        rng = np.random.default_rng(seed)
        # the held values are read off the blocks, exactly as the engine
        # does at a region boundary, so both sides see the same constants
        if self.n_held:
            self.refresh_held(float(t_span[0]))
        worst_dx = worst_y = 0.0
        for _ in range(samples):
            t = float(rng.uniform(*t_span))
            x = scale * rng.normal(size=self.n_states)
            worst_y = max(
                worst_y,
                float(np.max(np.abs(self.output(t, x) - self.system.output(t, x))))
                if self.n_outputs
                else 0.0,
            )
            if self.n_states:
                worst_dx = max(
                    worst_dx,
                    float(
                        np.max(
                            np.abs(self.derivative(t, x) - self.system.derivative(t, x))
                        )
                    ),
                )
        return worst_dx, worst_y

    def __repr__(self):
        held = f", {self.n_held} held" if self.n_held else ""
        return (
            f"FusedSystem({len(self.system.blocks)} blocks, "
            f"{self.n_states} states, {self.n_outputs} outputs{held})"
        )


def _compile(sympy, args, exprs, cse):
    """lambdify a list of expressions into one array-returning callable."""
    if not exprs:
        return lambda *_: np.zeros(0)
    return sympy.lambdify(
        args, sympy.Matrix(exprs), _MODULES, printer=_scalar_printer(), cse=cse
    )


def fuse(system, cse=True):
    """Fuse `system` and remember the result on it (see `FusedSystem`)."""
    fused = FusedSystem(system, cse=cse)
    system._fused = fused
    return fused


# ==============================================================================
# the walk
# ==============================================================================
def _partition(system):
    """Split the diagram into the continuous subgraph, which is fused,
    and the clocked blocks, which are held constant across it.

    A clocked block used to make the whole diagram unfusible, on the
    grounds that its equations change between samples. They do -- but
    only AT a tick, and the scheduler already cuts the timeline there.
    Inside one region a zero-order hold is a constant, which is the
    entire premise of the region split, so the continuous blocks between
    the holds do have one fixed set of equations: `dx/dt = f(t, x, p)`
    with `p` the held values. Those are compiled in as free parameters
    and rebound at each boundary -- no re-fusing, same compiled call.

    Returns the held blocks, in `system.blocks` order. Everything that
    still cannot be written down is refused here, by name.
    """
    for clock in system.clocks:
        # `handlers` on a ListClock, `handler` on a DynamicClock -- both
        # are arbitrary Python running mid-run, and a held value is only
        # safe because nothing but update() can move it
        if getattr(clock, "handlers", None) or getattr(clock, "handler", None):
            raise FusionError(
                f"{clock.name} has tick handlers, which can change the model "
                f"mid-run; fusion assumes it is fixed"
            )

    held = []
    for blk in system.blocks:
        if blk.events:
            raise FusionError(
                f"{blk.name} has event handlers, which change the equations "
                f"mid-run; fusion assumes one set of them"
            )
        if blk.has_mass_matrix:
            raise FusionError(
                f"{blk.name} has a mass matrix; fusion needs derivative() to "
                f"be dx/dt already"
            )
        # A clock on its own is not what makes a block discrete -- `Step`
        # keeps one purely so the solver lands on its discontinuity, and
        # that changes no equations. Owning state that only a tick can
        # change is, and that is what update() and num_discrete mean.
        if type(blk).update is not Block.update or blk.num_discrete:
            _demand_holdable(blk)
            held.append(blk)
    return held


def _demand_holdable(block):
    """A clocked block may stand in for a constant only if it really is
    one between ticks."""
    if block.num_states:
        raise FusionError(
            f"{block.name} updates on a tick and also carries "
            f"{block.num_states} continuous state(s); a held value has to be "
            f"constant across a region and a continuous state never is"
        )
    adapter = block._evaluate_output_adapt
    if _declares(adapter, "u"):
        raise FusionError(
            f"{block.name}.output() reads its inputs, so its value follows "
            f"the continuous signals inside a region rather than being held "
            f"across it. A clocked block samples in update() and reports the "
            f"held value from output(); see blocksim.discrete."
        )
    _probe_held(block, adapter)


def _probe_held(block, adapter):
    """Check that a clocked block's output really does ignore time.

    Nothing in the type system separates a zero-order hold, whose
    `output(t)` returns the last sample whatever `t` is, from a
    first-order hold, which ramps between them. The difference decides
    whether the value may be compiled in as a constant, so it is
    measured rather than assumed: the block is evaluated at several
    times spanning its own period, against the discrete state it has now.

    That is a probe, not a proof -- but it catches the case that matters
    at `fuse()` time instead of silently integrating the wrong model.
    """
    if not block.num_outputs or not _declares(adapter, "t"):
        return
    clock = getattr(block, "clock", None)
    span = abs(float(getattr(clock, "period", 0.0) or 0.0)) or 1.0
    times = (0.0, 0.31 * span, 0.77 * span, 13.5 * span)
    try:
        values = [
            np.atleast_1d(
                np.asarray(block.evaluate_output(t, None, None, None), dtype=float)
            )
            for t in times
        ]
    except Exception as exc:
        raise FusionError(
            f"{block.name}.output() could not be evaluated on its own "
            f"({type(exc).__name__}: {exc}); fusion has to read a clocked "
            f"block's held value without running the rest of the diagram"
        ) from exc
    for t, y in zip(times[1:], values[1:]):
        if not np.array_equal(y, values[0]):
            raise FusionError(
                f"{block.name}.output() changes with time between ticks "
                f"(t=0 -> {values[0]}, t={t:g} -> {y}); fusion holds a "
                f"clocked block constant across a region, which is true of "
                f"a zero-order hold and not of an interpolating one"
            )


def _block_expressions(block, which, t, x, u):
    """A block's symbolic output or derivative: its own method first, the
    registry for the built-ins, then None."""
    own = getattr(block, f"symbolic_{which}", None)
    if own is not None:
        result = own(t, x, u)
        if result is not None:
            return list(result)

    registry = _ensure_registry()
    builder = registry.get(type(block))
    if builder is None:
        # a subclass of a known block inherits its equations, unless it
        # overrode the maths -- which is what the method hook is for
        for cls, candidate in registry.items():
            if isinstance(block, cls):
                builder = candidate
                break
    if builder is None:
        return None
    return builder(block, which, t, x, u)


def _demand(block, which, t, x, u, count):
    exprs = _block_expressions(block, which, t, x, u)
    if exprs is None:
        raise FusionError(
            f"{block.name} ({type(block).__name__}) cannot be written "
            f"symbolically. Give it a symbolic_{which}() method, or leave "
            f"this diagram unfused."
        )
    if len(exprs) != count:
        raise FusionError(
            f"{block.name}.symbolic_{which}() returned {len(exprs)} "
            f"expression(s), expected {count}"
        )
    return exprs


def _inputs_of(data, out_exprs, sympy):
    """The block's input expressions, matching what the numeric engine
    would have read.

    Two ports read as zero. An unconnected one, obviously. And, during
    the output pass only, one whose producer has not run yet -- which
    `System._compute_outputs` sees as the zero its output vector was
    initialised to. Only a block without direct feedthrough can be
    ordered ahead of its own input, and by definition it multiplies that
    value by nothing, so the zero is faithful rather than a guess. The
    derivative pass runs against finished outputs and never sees one.
    """
    return [
        sympy.Integer(0) if idx is None or out_exprs[idx] is None else out_exprs[idx]
        for idx in data.input_index
    ]


def _fuse_outputs(system, t, x, sympy, held_syms):
    """Substitute along the evaluation order until every global output
    channel is an expression in t, x and the held parameters.

    `held_syms` maps a clocked block to one symbol per output port. Such
    a block is not written down at all: it is the cut, and its value
    reaches the expressions below it as a free parameter that the engine
    rebinds at each region boundary.
    """
    out_exprs = [None] * system.total_num_outputs
    for step in system.eval_plan:
        if isinstance(step, AlgebraicGroup):
            _fuse_loop(step, out_exprs, t, x, sympy)
            continue
        data = step.data if isinstance(step, PartialOutputs) else step
        model = data.model
        if not model.has_outputs:
            continue
        # a block split across two plan steps contributes each half
        # where it appears, exactly as the numeric pass does
        written = (
            step.ports if isinstance(step, PartialOutputs) else range(model.num_outputs)
        )
        symbols = held_syms.get(id(model))
        if symbols is not None:
            for port in written:
                out_exprs[data.output_index[port]] = symbols[port]
            continue
        xb = [x[i] for i in data.state_index]
        u = _inputs_of(data, out_exprs, sympy)
        exprs = _demand(model, "output", t, xb, u, model.num_outputs)
        for port in written:
            out_exprs[data.output_index[port]] = sympy.sympify(exprs[port])
    return [sympy.Integer(0) if e is None else e for e in out_exprs]


def _fuse_loop(group, out_exprs, t, x, sympy):
    """Solve one algebraic loop in closed form and substitute the answer.

    The numeric engine treats a loop as a root-find: guess every output
    of every block in it, evaluate the blocks, drive `g(y) - y` to zero
    by Newton. Written symbolically that is a set of equations in the
    same unknowns -- and when the blocks in the loop are linear in them,
    which is the common case (a summing junction, a gain, a static
    controller closed on a plant), the set has a closed form and there is
    nothing to iterate.

    So: one symbol per output channel in the group, each block written
    down against those symbols, `linear_eq_to_matrix` to sort them into
    `A y = b`, and one LU solve. What was a Newton iteration at every
    derivative evaluation becomes an expression, computed once here.

    Nonlinear loops are refused. sympy can sometimes solve those too, but
    only sometimes, and a general nonlinear solve is slow, may return
    several branches with no way to tell which one the simulation is on,
    and may silently return none. Refusing is the honest answer -- the
    numeric solver handles them, and this is an optimisation, not a
    capability.
    """
    from sympy.matrices.exceptions import NonInvertibleMatrixError
    from sympy.solvers.solveset import NonlinearError

    names = ", ".join(data.model.name for data in group.blocks)
    slots, unknowns = [], []
    for data in group.blocks:
        for port in range(data.model.num_outputs):
            slots.append(data.output_index[port])
            unknowns.append(sympy.Symbol(f"_loop_{data.output_index[port]}"))
    if len(unknowns) > _LOOP_WARN:
        log.warning(
            "fusing an algebraic loop of %d unknowns [%s]; the closed form "
            "of a loop this wide can be a very large expression",
            len(unknowns),
            names,
        )

    # standing in for the outputs while the loop writes itself down
    for slot, symbol in zip(slots, unknowns):
        out_exprs[slot] = symbol

    equations = []
    for data in group.blocks:
        model = data.model
        xb = [x[i] for i in data.state_index]
        u = _inputs_of(data, out_exprs, sympy)
        exprs = _demand(model, "output", t, xb, u, model.num_outputs)
        for port in range(model.num_outputs):
            equations.append(
                sympy.sympify(exprs[port]) - out_exprs[data.output_index[port]]
            )

    try:
        matrix, rhs = sympy.linear_eq_to_matrix(equations, unknowns)
    except NonlinearError as exc:
        raise FusionError(
            f"the algebraic loop [{names}] is nonlinear in its own outputs, "
            f"so it has no closed form to substitute ({exc}). Leave this "
            f"diagram unfused and the numeric solver will iterate it."
        ) from exc

    try:
        solution = matrix.LUsolve(rhs)
    except NonInvertibleMatrixError as exc:
        raise FusionError(
            f"the algebraic loop [{names}] is singular: with these gains "
            f"there is no consistent set of signals at all, and no solver "
            f"numeric or symbolic will find one"
        ) from exc

    for slot, expr in zip(slots, solution):
        out_exprs[slot] = sympy.cancel(expr)


def _fuse_derivatives(system, t, x, out_exprs, sympy):
    """One expression per state, taken against the finished outputs --
    the same ordering rule `System.derivative` follows."""
    exprs = [None] * system.total_num_states
    for data in system.block_order:
        model = data.model
        if not model.has_states:
            continue
        xb = [x[i] for i in data.state_index]
        u = _inputs_of(data, out_exprs, sympy)
        block_exprs = _demand(model, "derivative", t, xb, u, model.num_states)
        for slot, expr in zip(data.state_index, block_exprs):
            exprs[slot] = sympy.sympify(expr)
    return exprs


# ==============================================================================
# built-in blocks
# ==============================================================================
# Kept here rather than on the blocks so that sympy, an optional
# dependency, stays out of the numeric libraries. A block class maps to
# one builder taking (block, "output" | "derivative", t, x, u).

#: Map Block classes to symbolic adapter functions; populated lazily.
symbolic_registry = {}


def _register(*classes):
    def wrap(fn):
        for cls in classes:
            symbolic_registry[cls] = fn
        return fn

    return wrap


def _import_blocks():
    from . import continuous, discontinuities, math as kmath, sources

    return sources, kmath, continuous, discontinuities


def _install():
    """Populate the registry. Called once, on first use."""
    import sympy

    sources, kmath, continuous, discontinuities = _import_blocks()

    @_register(sources.Constant)
    def _constant(blk, which, t, x, u):
        if which != "output":
            return None
        return [sympy.Float(v) for v in blk.value]

    @_register(sources.Step)
    def _step(blk, which, t, x, u):
        if which != "output":
            return None
        if not blk.port_times or not blk.port_times[0]:
            return [sympy.Float(blk.port_values[i][0]) for i in range(blk.num_outputs)]
        times = list(blk.port_times[0])
        exprs = []
        for i in range(blk.num_outputs):
            values = blk.port_values[i]
            # value[0], then one step up at each time -- Heaviside(0) is
            # pinned to 1 so the jump lands at t == step_time, matching
            # the block's `t >= tj`
            expr = sympy.Float(values[0])
            for k, tj in enumerate(times):
                jump = float(values[k + 1]) - float(values[k])
                expr += jump * sympy.Heaviside(t - sympy.Float(tj), 1)
            exprs.append(expr)
        return exprs

    @_register(sources.Ramp)
    def _ramp(blk, which, t, x, u):
        if which != "output":
            return None
        return [
            sympy.Float(blk.initial_value[i])
            + sympy.Float(blk.slope[i])
            * sympy.Max(t - sympy.Float(blk.start_time[i]), 0)
            for i in range(blk.num_outputs)
        ]

    @_register(sources.Sine)
    def _sine(blk, which, t, x, u):
        if which != "output":
            return None
        return [
            sympy.Float(blk.amplitude[i])
            * sympy.sin(sympy.Float(blk.frequency[i]) * t + sympy.Float(blk.phase[i]))
            + sympy.Float(blk.bias[i])
            for i in range(blk.num_outputs)
        ]

    @_register(kmath.Gain)
    def _gain(blk, which, t, x, u):
        if which != "output":
            return None
        K = blk.K
        if K.ndim == 2:
            return [
                sum(sympy.Float(K[i, j]) * u[j] for j in range(len(u)))
                for i in range(K.shape[0])
            ]
        if K.ndim == 1:
            return [sympy.Float(K[i]) * u[i] for i in range(len(u))]
        return [sympy.Float(float(K)) * ui for ui in u]

    @_register(kmath.Sum)
    def _sum(blk, which, t, x, u):
        if which != "output":
            return None
        width = blk.width
        exprs = []
        for k in range(width):
            total = sympy.Integer(0)
            for i, sign in enumerate(blk.signs):
                term = u[i * width + k]
                total = total + term if sign == "+" else total - term
            exprs.append(total)
        return exprs

    @_register(kmath.Abs)
    def _abs(blk, which, t, x, u):
        return [sympy.Abs(ui) for ui in u] if which == "output" else None

    @_register(kmath.Sign)
    def _sign(blk, which, t, x, u):
        return [sympy.sign(ui) for ui in u] if which == "output" else None

    #: MathFunction's named functions that have a sympy counterpart. A
    #: custom callable has none, so such a block is not fusible.
    named = {
        "square": lambda e: e**2,
        "sqrt": sympy.sqrt,
        "exp": sympy.exp,
        "log": sympy.log,
        "sin": sympy.sin,
        "cos": sympy.cos,
        "reciprocal": lambda e: 1 / e,
    }

    @_register(kmath.MathFunction)
    def _mathfunction(blk, which, t, x, u):
        if which != "output":
            return None
        fn = named.get(blk.func_name)
        return None if fn is None else [fn(ui) for ui in u]

    @_register(discontinuities.Saturation)
    def _saturation(blk, which, t, x, u):
        if which != "output":
            return None
        return [
            sympy.Min(
                sympy.Max(u[0], sympy.Float(blk.limit_min)), sympy.Float(blk.limit_max)
            )
        ]

    @_register(discontinuities.DeadZone)
    def _deadzone(blk, which, t, x, u):
        if which != "output":
            return None
        lo, hi = sympy.Float(blk.limit_min), sympy.Float(blk.limit_max)
        return [
            sympy.Piecewise(
                (u[0] - hi, u[0] > hi), (u[0] - lo, u[0] < lo), (sympy.Integer(0), True)
            )
        ]

    @_register(continuous.Integrator)
    def _integrator(blk, which, t, x, u):
        return list(u) if which == "derivative" else list(x)

    @_register(continuous.SecondOrderIntegrator)
    def _second_order(blk, which, t, x, u):
        return [x[1], u[0]] if which == "derivative" else list(x)

    @_register(continuous.StateSpace)
    def _state_space(blk, which, t, x, u):
        M, N = (blk.A, blk.B) if which == "derivative" else (blk.C, blk.D)
        return [
            sum(sympy.Float(M[i, j]) * x[j] for j in range(M.shape[1]))
            + sum(sympy.Float(N[i, j]) * u[j] for j in range(N.shape[1]))
            for i in range(M.shape[0])
        ]

    @_register(continuous.PIDController)
    def _pid(blk, which, t, x, u):
        tau = sympy.Float(blk.tau)
        if which == "derivative":
            return [u[0], u[0] - x[1] / tau]
        rate = sympy.Float(blk.Kd) * (u[0] - x[1] / tau) / tau
        return [sympy.Float(blk.Kp) * u[0] + sympy.Float(blk.Ki) * x[0] + rate]

    return symbolic_registry


_installed = False


def _ensure_registry():
    global _installed
    if not _installed:
        _install()
        _installed = True
    return symbolic_registry
