"""
Symbolic fusion: collapse a whole block diagram into one expression.

khimsim evaluates a diagram the way it is drawn -- a Python call per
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
Every block in the diagram has to be able to write itself down. Blocks
that cannot -- a table lookup, a file source, the F-16's aerodynamic
buildup -- make the whole diagram unfusible, and `fuse()` says which
block and why rather than silently falling back. So do discrete states,
event handlers, clocked updates and mass matrices. A clock by itself is
fine: `Step` keeps one only so the solver lands on its discontinuity,
which changes no equations.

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

Requires sympy: ``pip install khimsim[symbolic]``.
"""

import numpy as np

from ._logging import get_logger
from .core import AlgebraicGroup, Block, PartialOutputs

__all__ = ["FusedSystem", "FusionError", "fuse", "symbolic_registry"]

log = get_logger("analysis")

#: past this many unknowns, a closed-form loop solution is worth a warning
_LOOP_WARN = 12


class FusionError(RuntimeError):
    """A diagram cannot be written down as one expression."""


def _require_sympy():
    try:
        import sympy
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise FusionError(
            "symbolic fusion needs sympy: pip install khimsim[symbolic]"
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

        _refuse_unfusible(system)

        self.system = system
        self.n_states = system.total_num_states
        self.n_outputs = system.total_num_outputs

        self.t = sympy.Symbol("t", real=True)
        self.x = [sympy.Symbol(f"x{i}", real=True) for i in range(self.n_states)]

        self.output_expr = _fuse_outputs(system, self.t, self.x, sympy)
        self.derivative_expr = _fuse_derivatives(
            system, self.t, self.x, self.output_expr, sympy
        )

        args = (self.t, self.x) if self.n_states else (self.t,)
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
            "fused %d blocks -> %d derivative and %d output expression(s)",
            len(system.blocks),
            self.n_states,
            self.n_outputs,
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
            sympy.lambdify(args, sympy.Matrix(entries), "numpy", cse=cse)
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

    # ---- the compiled maps -------------------------------------------------
    def derivative(self, t, x):
        """dx/dt, from one call instead of one per block."""
        if self._derivative is None:
            return np.zeros(0)
        return np.asarray(self._derivative(t, x), dtype=float).ravel()

    def output(self, t, x):
        """The full global output vector, in `System.output`'s layout."""
        if self.n_states:
            return np.asarray(self._output(t, x), dtype=float).ravel()
        return np.asarray(self._output(t), dtype=float).ravel()

    def _jacobian_data(self, t, x):
        """The structural nonzeros of df/dx at (t, x), in row order."""
        if self._jacobian is None:
            return np.zeros(0)
        return np.asarray(self._jacobian(t, x), dtype=float).ravel()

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
        return (
            f"FusedSystem({len(self.system.blocks)} blocks, "
            f"{self.n_states} states, {self.n_outputs} outputs)"
        )


def _compile(sympy, args, exprs, cse):
    """lambdify a list of expressions into one array-returning callable."""
    if not exprs:
        return lambda *_: np.zeros(0)
    return sympy.lambdify(args, sympy.Matrix(exprs), "numpy", cse=cse)


def fuse(system, cse=True):
    """Fuse `system` and remember the result on it (see `FusedSystem`)."""
    fused = FusedSystem(system, cse=cse)
    system._fused = fused
    return fused


# ==============================================================================
# the walk
# ==============================================================================
def _refuse_unfusible(system):
    """Everything that makes a diagram impossible to write down, checked
    up front so the error names the cause rather than the symptom."""
    if system.total_num_discrete:
        raise FusionError(
            f"{system.total_num_discrete} discrete state(s): fusion covers "
            f"the continuous right-hand side only"
        )

    # A clock on its own is not a problem -- `Step` keeps one purely so
    # the solver lands on its discontinuity, and that changes no
    # equations. A clock whose blocks actually *do* something on a tick
    # does, and that is what update() means.
    for clock in system.clocks:
        for blk in clock.blocks:
            if type(blk).update is not Block.update:
                raise FusionError(
                    f"{blk.name} updates on a clock tick, so its equations "
                    f"change between samples; fusion assumes one set of them"
                )
        if getattr(clock, "handlers", None):
            raise FusionError(
                f"{clock.name} has tick handlers, which can change the model "
                f"mid-run; fusion assumes it is fixed"
            )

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


def _fuse_outputs(system, t, x, sympy):
    """Substitute along the evaluation order until every global output
    channel is an expression in t and x alone."""
    out_exprs = [None] * system.total_num_outputs
    for step in system.eval_plan:
        if isinstance(step, AlgebraicGroup):
            _fuse_loop(step, out_exprs, t, x, sympy)
            continue
        data = step.data if isinstance(step, PartialOutputs) else step
        model = data.model
        if not model.has_outputs:
            continue
        xb = [x[i] for i in data.state_index]
        u = _inputs_of(data, out_exprs, sympy)
        exprs = _demand(model, "output", t, xb, u, model.num_outputs)
        # a block split across two plan steps contributes each half
        # where it appears, exactly as the numeric pass does
        written = (
            step.ports if isinstance(step, PartialOutputs) else range(model.num_outputs)
        )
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
