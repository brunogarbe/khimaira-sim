"""
Equation-first block definitions on top of the blocksim engine.

Blocks here are not written by subclassing: a block is declared by handing
the constructor its equations plus the dimensions they operate on. That is
the style SimuPy (https://github.com/simupy/simupy) uses, and this module
follows its API closely, in two flavours.

**Numeric** -- the equations are plain Python callables::

    plant = DynamicalSystem(
        state_equation_function=lambda t, x, u: -x + u,
        output_equation_function=lambda t, x: x,
        dim_state=1, dim_input=1, dim_output=1,
    )

**Symbolic** -- the equations are sympy expressions, differentiated and
compiled to callables at construction time (requires the optional
``sympy`` dependency: ``pip install blocksim[symbolic]``)::

    from sympy.physics.mechanics import dynamicsymbols
    theta, omega = dynamicsymbols("theta omega")

    pendulum = SymbolicDynamicalSystem(
        state=[theta, omega],
        state_equation=[omega, -(G / L) * sympy.sin(theta)],
        output_equation=[theta],
    )

Both produce ordinary blocksim Blocks, so they mix freely with native
blocks in the same `System`.

Mapping
-------
=========================================  ==================================
SimuPy                                     blocksim
=========================================  ==================================
``dim_input`` / ``dim_output``             ``num_inputs`` / ``num_outputs``
``dim_state`` with ``dt == 0``             ``num_states``     (ODE state)
``dim_state`` with ``dt > 0``              ``num_discrete``   (+ PeriodicClock)
``state_equation_function(t, x, u)``       ``derivative()`` / ``update()``
``output_equation_function(t, x|u)``       ``output()``
``event_equation_function(t, x|u)``        zero-crossing condition
``update_equation_function(t, x|u)``       event handler (returns new state)
``num_events``                             N scalar ``add_event()`` entries
``initial_condition``                      ``x0`` / ``xd0``
``prepare_to_integrate()``                 ``initialize()``
=========================================  ==================================

Signature conventions follow SimuPy exactly:

* ``state_equation_function`` takes ``(t, x, u)``, or ``(t, x)`` when
  ``dim_input == 0``.
* ``output_equation_function``, ``event_equation_function`` and
  ``update_equation_function`` take ``(t, x)`` for a stateful system and
  ``(t, u)`` for a memoryless one (``(t,)`` when ``dim_input == 0``).

That last rule is also what makes direct feedthrough decidable: in SimuPy
a stateful system's output never depends on the current input, so
``has_direct_feedthrough`` is ``dim_state == 0 and dim_input > 0``.
"""

from typing import Optional

import numpy as np

from .core import Block, PeriodicClock, System, Simulator

__all__ = [
    "DynamicalSystem",
    "SystemFromCallable",
    "LTISystem",
    "SwitchedSystem",
    "SymbolicDynamicalSystem",
    "SymbolicMemorylessSystem",
    "BlockDiagram",
    "full_state_output",
    "lambdify_with_vector_args",
]


def full_state_output(t, x, *args):
    """Drop-in ``output_equation_function`` returning the full state."""
    return x


def _call(fn, t, x, u, dim_state, dim_input):
    """Invoke a SimuPy equation function with its documented arguments.

    Stateful systems are driven with ``(t, x)``; memoryless ones with
    ``(t, u)``, or ``(t,)`` when they have no input.
    """
    if dim_state > 0:
        return fn(t, x)
    if dim_input > 0:
        return fn(t, u)
    return fn(t)


class DynamicalSystem(Block):
    """A block defined the SimuPy way: callables + dimensions.
    
    Parameters
    ----------
    state_equation_function
        callable or None
        ``dx/dt = f(t, x, u)`` when ``dt == 0``; ``x[k+1] = f(t, x, u)``
        when ``dt > 0``. Drops ``u`` when ``dim_input == 0``.
    output_equation_function
        callable or None
        ``y = g(t, x)`` if ``dim_state > 0``, else ``y = g(t, u)``.
        Defaults to :func:`full_state_output` for stateful systems.
    event_equation_function
        callable or None
        Zero-crossing function; returns a scalar or a vector of length
        ``num_events``.
    update_equation_function
        callable or None
        Applied at a zero crossing; its return value replaces the state.
    dim_state, dim_input, dim_output : int
    num_events : int
        Length of ``event_equation_function``'s return value.
    event_directions
        int or sequence of int
        Crossing direction per event (``0`` = either way, as in SimuPy;
        ``+1``/``-1`` restrict it). blocksim extension, used by
        :class:`SwitchedSystem` to keep a guard that rests at zero after a
        switch from immediately re-firing.
    dt : float
        ``0`` for continuous time; ``> 0`` makes it a discrete-time block
        sampled by a :class:`~blocksim.core.PeriodicClock` of that period.
    initial_condition
        array_like or None
    """

    def __init__(
        self,
        state_equation_function=None,
        output_equation_function=None,
        event_equation_function=None,
        update_equation_function=None,
        dim_state: int = 0,
        dim_input: int = 0,
        dim_output: int = 0,
        num_events: int = 0,
        event_directions=0,
        dt: float = 0,
        initial_condition=None,
        name: Optional[str] = None,
        clock=None,
    ):
        self.event_directions = event_directions
        self.dim_state = int(dim_state)
        self.dim_input = int(dim_input)
        self.dim_output = int(dim_output)
        self.num_events = int(num_events)
        self.dt = float(dt)

        self.state_equation_function = state_equation_function
        self.event_equation_function = event_equation_function
        self.update_equation_function = update_equation_function
        if output_equation_function is None and self.dim_state > 0:
            output_equation_function = full_state_output
        self.output_equation_function = output_equation_function

        self._validate()

        discrete = self.dt > 0
        super().__init__(
            num_inputs=self.dim_input,
            num_outputs=self.dim_output,
            num_states=0 if discrete else self.dim_state,
            num_discrete=self.dim_state if discrete else 0,
            name=name,
            clock=clock,
        )

        ic = (
            np.zeros(self.dim_state)
            if initial_condition is None
            else np.atleast_1d(np.asarray(initial_condition, dtype=float))
        )
        if ic.size != self.dim_state:
            raise ValueError(
                f"{self.name}: initial_condition has {ic.size} entries, "
                f"dim_state is {self.dim_state}"
            )
        self.initial_condition = ic

        if discrete:
            self.xd0 = ic
            self.xd = ic.copy()
            self.y_hold = np.zeros(self.dim_output)
            if self.clock is None:
                self.clock = PeriodicClock(
                    period=self.dt, start=0.0, name=f"{self.name}_clock"
                )
            self.clock.bind(self)
        else:
            self.x0 = ic

        # SimuPy's event_equation_function is vector valued; blocksim wants
        # one scalar condition per crossing, so fan it out.
        if self.event_equation_function is not None:
            n = max(self.num_events, 1)
            directions = np.broadcast_to(
                np.atleast_1d(np.asarray(self.event_directions, dtype=int)), (n,)
            )
            for i in range(n):
                self.add_event(
                    self._make_event(i, n),
                    self._event_handler,
                    direction=int(directions[i]),
                    name=f"event{i}",
                )

    def _validate(self):
        if self.dim_state > 0 and self.state_equation_function is None:
            raise ValueError(
                "a system with dim_state > 0 needs a state_equation_function"
            )
        if self.dim_state == 0 and self.output_equation_function is None:
            raise ValueError(
                "a memoryless system (dim_state == 0) needs an output_equation_function"
            )
        if self.num_events and self.event_equation_function is None:
            raise ValueError("num_events > 0 but no event_equation_function")

    # ---- blocksim Block interface ------------------------------------------
    def initialize(self):
        """SimuPy's ``prepare_to_integrate``."""
        super().initialize()
        if self.dt > 0:
            self.xd = self.initial_condition.copy()
            self.y_hold = np.atleast_1d(
                _call(
                    self.output_equation_function,
                    0.0,
                    self.xd,
                    np.zeros(self.dim_input),
                    self.dim_state,
                    self.dim_input,
                )
            )

    def derivative(self, t, x, u):
        if self.dim_input > 0:
            return self.state_equation_function(t, x, u)
        return self.state_equation_function(t, x)

    def update(self, t, u):
        """Discrete tick (``dt > 0``): hold y[k], then advance to x[k+1]."""
        self.y_hold = np.atleast_1d(
            _call(
                self.output_equation_function,
                t,
                self.xd,
                u,
                self.dim_state,
                self.dim_input,
            )
        )
        if self.dim_state > 0:
            if self.dim_input > 0:
                self.xd = np.atleast_1d(self.state_equation_function(t, self.xd, u))
            else:
                self.xd = np.atleast_1d(self.state_equation_function(t, self.xd))

    def output(self, t, x, u):
        if self.dt > 0:
            return self.y_hold
        return _call(
            self.output_equation_function, t, x, u, self.dim_state, self.dim_input
        )

    @property
    def has_direct_feedthrough(self) -> bool:
        # SimuPy: a stateful system's output map never sees the current u,
        # which is precisely what keeps its diagrams loop-free.
        return self.dim_state == 0 and self.dim_input > 0

    # ---- event plumbing ----------------------------------------------------
    def _make_event(self, i, n):
        def condition(t, x, u):
            val = _call(
                self.event_equation_function,
                t,
                self._event_state(x),
                u,
                self.dim_state,
                self.dim_input,
            )
            if n == 1:
                return np.asarray(val).reshape(-1)[0]
            return np.asarray(val).reshape(-1)[i]

        return condition

    def _event_handler(self, t, x, u):
        if self.update_equation_function is None:
            return None
        new = _call(
            self.update_equation_function,
            t,
            self._event_state(x),
            u,
            self.dim_state,
            self.dim_input,
        )
        if self.dim_state == 0:
            return None
        new = np.atleast_1d(np.asarray(new, dtype=float))
        if self.dt > 0:  # discrete state lives on the block, not in X
            self.xd = new
            return None
        return new

    def _event_state(self, x):
        """The state the equation functions should see.

        For ``dt == 0`` the engine hands us the live slice of X; for
        ``dt > 0`` the discrete state is held on the block itself.
        """
        return self.xd if self.dt > 0 else x


class SystemFromCallable(DynamicalSystem):
    """Memoryless SimuPy system built from a single callable.

    ``incallable`` takes ``(t, u)`` when ``dim_input > 0``, else ``(t,)``.
    """

    def __init__(self, incallable, dim_input, dim_output, dt=0, name=None):
        super().__init__(
            output_equation_function=incallable,
            dim_input=dim_input,
            dim_output=dim_output,
            dt=dt,
            name=name,
        )


class LTISystem(DynamicalSystem):
    """SimuPy's ``LTISystem`` in its three constructor forms.

    ``LTISystem(K)`` -- a memoryless gain ``y = K u``.
    ``LTISystem(A, B)`` -- ``dx/dt = Ax + Bu``, ``y = x``.
    ``LTISystem(A, B, C)`` -- ``dx/dt = Ax + Bu``, ``y = Cx``.

    As in SimuPy there is no ``D``: the stateful forms have no direct
    feedthrough. With ``dt > 0`` the matrices are read as ``F, G, H``
    of a difference equation ``x[k+1] = Fx[k] + Gu[k]``.
    """

    def __init__(self, *args, initial_condition=None, dt=0, name=None):
        if len(args) == 1:
            (K,) = args
            self.K = np.atleast_2d(np.asarray(K, dtype=float))
            n_out, n_in = self.K.shape
            self.A = self.B = self.C = None
            super().__init__(
                output_equation_function=lambda t, u: self.K @ u,
                dim_input=n_in,
                dim_output=n_out,
                dt=dt,
                name=name,
            )
            return

        if len(args) == 2:
            A, B = args
            C = np.eye(np.atleast_2d(A).shape[0])
        elif len(args) == 3:
            A, B, C = args
        else:
            raise ValueError("LTISystem takes (K), (A, B) or (A, B, C)")

        self.K = None
        self.A = np.atleast_2d(np.asarray(A, dtype=float))
        self.B = np.atleast_2d(np.asarray(B, dtype=float))
        self.C = np.atleast_2d(np.asarray(C, dtype=float))
        super().__init__(
            state_equation_function=lambda t, x, u: self.A @ x + self.B @ u,
            output_equation_function=lambda t, x: self.C @ x,
            dim_state=self.A.shape[0],
            dim_input=self.B.shape[1],
            dim_output=self.C.shape[0],
            initial_condition=initial_condition,
            dt=dt,
            name=name,
        )

    # SimuPy aliases for the discrete-time reading of the matrices
    F = property(lambda self: self.A)
    G = property(lambda self: self.B)
    H = property(lambda self: self.C)

    @property
    def data(self):
        return (self.A, self.B, self.C)


class SwitchedSystem(DynamicalSystem):
    """SimuPy's ``SwitchedSystem``.

    A list of state/output equation functions, one per region of the
    ``event_variable_equation_function``'s range, with ``event_bounds``
    giving the (sorted) boundaries between regions. The active region is
    ``condition_idx``; crossing a bound fires an event, re-selects the
    region and optionally jumps the state via
    ``state_update_equation_function``.
    """

    def __init__(
        self,
        state_equations_functions=None,
        output_equations_functions=None,
        event_variable_equation_function=None,
        event_bounds=None,
        state_update_equation_function=None,
        dim_state: int = 0,
        dim_input: int = 0,
        dim_output: int = 0,
        initial_condition=None,
        name: Optional[str] = None,
    ):
        if event_variable_equation_function is None:
            raise ValueError("SwitchedSystem needs event_variable_equation_function")
        if event_bounds is None:
            raise ValueError("SwitchedSystem needs event_bounds")

        self.event_bounds = np.atleast_1d(np.asarray(event_bounds, dtype=float))
        n_regions = self.event_bounds.size + 1

        self.event_variable_equation_function = event_variable_equation_function
        self.state_update_equation_function = state_update_equation_function
        self.state_equations_functions = self._as_list(
            state_equations_functions, n_regions, "state_equations_functions"
        )
        self.output_equations_functions = self._as_list(
            output_equations_functions, n_regions, "output_equations_functions"
        )
        if dim_state > 0 and self.state_equations_functions is None:
            raise ValueError("dim_state > 0 requires state_equations_functions")
        if dim_state == 0 and self.output_equations_functions is None:
            raise ValueError("dim_state == 0 requires output_equations_functions")

        self.condition_idx = None
        self._last_event_t = None

        # Two guards instead of one product over all bounds: the upper
        # bound of the active region, crossed upwards, and its lower bound,
        # crossed downwards. Direction-gating them is what stops the guard
        # we just landed on (it sits at exactly zero) from re-firing in
        # place -- the engine rejects such a stalled event outright.
        super().__init__(
            state_equation_function=(
                self._switched_state if self.state_equations_functions else None
            ),
            output_equation_function=(
                self._switched_output if self.output_equations_functions else None
            ),
            event_equation_function=self._switched_event,
            update_equation_function=self._switched_update,
            dim_state=dim_state,
            dim_input=dim_input,
            dim_output=dim_output,
            num_events=2,
            event_directions=[1, -1],
            initial_condition=initial_condition,
            name=name,
        )

    @staticmethod
    def _as_list(fns, n_regions, label):
        if fns is None:
            return None
        fns = list(np.atleast_1d(np.asarray(fns, dtype=object)).ravel())
        if len(fns) != n_regions:
            raise ValueError(
                f"{label} has {len(fns)} entries; event_bounds implies {n_regions}"
            )
        return fns

    def _region_of(self, value):
        return int(np.searchsorted(self.event_bounds, np.asarray(value).reshape(-1)[0]))

    def _advance_condition(self, value):
        """Step condition_idx across the boundary nearest to `value`.

        SimuPy moves one region at a time; only if the crossed bound is not
        adjacent to the active region do we fall back to a plain lookup.
        """
        value = float(np.asarray(value).reshape(-1)[0])
        j = int(np.argmin(np.abs(self.event_bounds - value)))
        if self.condition_idx == j:
            return j + 1
        if self.condition_idx == j + 1:
            return j
        return self._region_of(value)

    def _ensure_condition(self, t, x, u):
        if self.condition_idx is None:
            self.condition_idx = self._region_of(
                _call(
                    self.event_variable_equation_function,
                    t,
                    x,
                    u,
                    self.dim_state,
                    self.dim_input,
                )
            )
        return self.condition_idx

    def initialize(self):
        self.condition_idx = None
        self._last_event_t = None
        super().initialize()

    # The three functions handed up to DynamicalSystem. They receive the
    # SimuPy-conventional arguments, so unpack accordingly.
    def _args(self, args):
        t = args[0]
        rest = args[1] if len(args) > 1 else None
        if self.dim_state > 0:
            return t, rest, None
        return t, None, rest

    def _switched_state(self, *args):
        t, x, u = self._args(args)
        idx = self._ensure_condition(t, x, u)
        return self.state_equations_functions[idx](*args)

    def _switched_output(self, *args):
        t, x, u = self._args(args)
        idx = self._ensure_condition(t, x, u)
        return self.output_equations_functions[idx](*args)

    def _event_variable(self, t, x, u):
        return float(
            np.asarray(
                _call(
                    self.event_variable_equation_function,
                    t,
                    x,
                    u,
                    self.dim_state,
                    self.dim_input,
                ),
                dtype=float,
            ).reshape(-1)[0]
        )

    def _switched_event(self, *args):
        """[upper-bound guard (rising), lower-bound guard (falling)].

        A guard that cannot be reached from the active region returns a
        constant of the sign its direction ignores, so it never fires.
        """
        t, x, u = self._args(args)
        idx = self._ensure_condition(t, x, u)
        ev = self._event_variable(t, x, u)
        n = self.event_bounds.size
        up = ev - self.event_bounds[idx] if idx < n else -1.0
        down = ev - self.event_bounds[idx - 1] if idx > 0 else 1.0
        return np.array([up, down])

    def _switched_update(self, *args):
        t, x, u = self._args(args)
        # both guards sit at zero at a crossing instant, so the engine may
        # call us twice for one boundary -- switch only on the first.
        if self._last_event_t is not None and abs(t - self._last_event_t) <= 1e-12:
            return x
        self._last_event_t = t
        self.condition_idx = self._advance_condition(self._event_variable(t, x, u))
        if self.state_update_equation_function is not None:
            return self.state_update_equation_function(*args)
        return x


# ==========================================================================
# symbolic layer: sympy expressions in, compiled callables out
# ==========================================================================
def _require_sympy():
    try:
        import sympy
        from sympy.physics.mechanics import dynamicsymbols
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ImportError(
            "the symbolic systems need sympy -- install the optional extra "
            "with `pip install blocksim[symbolic]` (or `uv sync "
            "--extra symbolic`)"
        ) from exc
    return sympy, dynamicsymbols


def _sym_list(obj):
    """Normalise None / one expression / a sequence / a Matrix to a list."""
    if obj is None:
        return []
    if hasattr(obj, "__len__") and not isinstance(obj, str):
        return list(obj)
    if hasattr(obj, "tolist"):  # sympy Matrix
        return list(obj)
    return [obj]


def _symbols_used(sympy, expr):
    """Every free Symbol and applied undefined function in `expr`.

    Dynamic symbols are ``Function('theta')(t)``, so they do not show up in
    ``free_symbols`` -- both sets are needed to tell a declared state apart
    from a constant that was never given a value.
    """
    from sympy.core.function import AppliedUndef

    expr = sympy.sympify(expr)
    return set(expr.free_symbols) | set(expr.atoms(AppliedUndef))


def lambdify_with_vector_args(time_symbol, vector_groups, expr, shape=None):
    """Compile `expr` into ``f(t, v0, v1, ...)`` taking *array* arguments.

    Each entry of `vector_groups` is the sequence of symbols drawn from one
    array argument, so the generated callable keeps blocksim's ``(t, x, u)``
    shape instead of sympy's flat argument list. `shape` reshapes the
    result (used for Jacobians); the default ravels it to 1-D.
    """
    import sympy

    flat = [time_symbol] + [s for group in vector_groups for s in group]
    fn = sympy.lambdify(flat, expr, modules="numpy")
    sizes = [len(group) for group in vector_groups]

    def wrapper(t, *vectors):
        args = [t]
        for size, vec in zip(sizes, vectors):
            if size:
                args.extend(np.atleast_1d(np.asarray(vec, dtype=float))[:size])
        out = np.asarray(fn(*args), dtype=float)
        return out.reshape(shape) if shape is not None else out.ravel()

    return wrapper


class SymbolicDynamicalSystem(DynamicalSystem):
    """A block whose equations are sympy expressions.
    
    The expressions are validated, have `constants_values` substituted into
    them, and are compiled to numeric callables once at construction; from
    then on the block is an ordinary :class:`DynamicalSystem`.
    
    Parameters
    ----------
    state_equation
        sequence of sympy expressions
        ``dx/dt`` when ``dt == 0``, ``x[k+1]`` when ``dt > 0``. One entry
        per state.
    state
        sequence of sympy symbols
        The state vector, usually ``sympy.physics.mechanics.dynamicsymbols``.
    input_
        sequence of sympy symbols
        The input vector. Trailing underscore as in SimuPy, since ``input``
        is a builtin.
    output_equation
        sequence of sympy expressions
        Defaults to `state` (full-state output). For a stateful system it
        may not reference `input_`: as in SimuPy, a system with state has
        no direct feedthrough.
    constants_values : dict
        ``{symbol: value}`` substituted into every equation. Any symbol left
        over after substitution is an error.
    time_symbol
        sympy Symbol
        The independent variable, ``dynamicsymbols._t`` by default.
    dt, initial_condition, name, clock
        As for :class:`DynamicalSystem`.
    
    Attributes
    ----------
    state_jacobian_equation_function : callable
        ``df/dx`` as ``f(t, x, u) -> (dim_state, dim_state)``.
    input_jacobian_equation_function : callable
        ``df/du`` as ``f(t, x, u) -> (dim_state, dim_input)``.
    """

    def __init__(
        self,
        state_equation=None,
        state=None,
        input_=None,
        output_equation=None,
        constants_values=None,
        time_symbol=None,
        dt: float = 0,
        initial_condition=None,
        name: Optional[str] = None,
        clock=None,
    ):
        sympy, dynamicsymbols = _require_sympy()
        self._time_symbol = time_symbol or dynamicsymbols._t
        self._constants_values = dict(constants_values or {})

        state = _sym_list(state)
        input_ = _sym_list(input_)
        state_equation = _sym_list(state_equation)
        output_equation = _sym_list(output_equation)

        if state and not state_equation:
            raise ValueError("a system with a state needs a state_equation")
        if len(state_equation) != len(state):
            raise ValueError(
                f"state_equation has {len(state_equation)} entries but "
                f"state has {len(state)}"
            )
        if not output_equation:
            if not state:
                raise ValueError(
                    "a memoryless system (no state) needs an output_equation"
                )
            output_equation = list(state)

        def substitute(exprs):
            return [sympy.sympify(e).subs(self._constants_values) for e in exprs]

        state_equation = substitute(state_equation)
        output_equation = substitute(output_equation)

        self._check_symbols(sympy, state_equation, state, input_, "state_equation")
        # SimuPy's rule, and what keeps these diagrams loop-free: a stateful
        # system's output map may not read the current input.
        self._check_symbols(
            sympy,
            output_equation,
            state,
            [] if state else input_,
            "output_equation",
            extra_hint=(
                "a system with a state has no direct feedthrough, so its "
                "output_equation may not reference input_"
            )
            if state
            else None,
        )

        self._state = sympy.Matrix(state)
        self._input = sympy.Matrix(input_)
        self._state_equation = sympy.Matrix(state_equation)
        self._output_equation = sympy.Matrix(output_equation)

        n_state, n_input = len(state), len(input_)

        # Each callable is compiled over exactly the vectors its SimuPy
        # signature receives: (t, x, u) for the state equation, (t, x) or
        # (t, u) -- or just (t) -- for the output equation.
        state_groups = [state, input_] if n_input else [state]
        output_groups = [state] if n_state else ([input_] if n_input else [])

        state_equation_function = (
            lambdify_with_vector_args(self._time_symbol, state_groups, state_equation)
            if n_state
            else None
        )
        output_equation_function = lambdify_with_vector_args(
            self._time_symbol, output_groups, output_equation
        )

        if n_state:
            # Jacobians always take the full (t, x, u); the wrapper ignores
            # a vector whose group is empty.
            jac_groups = [state, input_]
            self.state_jacobian_equation_function = lambdify_with_vector_args(
                self._time_symbol,
                jac_groups,
                self._state_equation.jacobian(self._state),
                shape=(n_state, n_state),
            )
            self.input_jacobian_equation_function = (
                lambdify_with_vector_args(
                    self._time_symbol,
                    jac_groups,
                    self._state_equation.jacobian(self._input),
                    shape=(n_state, n_input),
                )
                if n_input
                else None
            )
        else:
            self.state_jacobian_equation_function = None
            self.input_jacobian_equation_function = None

        super().__init__(
            state_equation_function=state_equation_function,
            output_equation_function=output_equation_function,
            dim_state=n_state,
            dim_input=n_input,
            dim_output=len(output_equation),
            dt=dt,
            initial_condition=initial_condition,
            name=name,
            clock=clock,
        )

    def _check_symbols(self, sympy, exprs, state, input_, label, extra_hint=None):
        allowed = set(state) | set(input_) | {self._time_symbol}
        leftover = set()
        for expr in exprs:
            leftover |= _symbols_used(sympy, expr) - allowed
        if leftover:
            names = ", ".join(sorted(str(s) for s in leftover))
            msg = (
                f"{label} references undeclared symbol(s) {names}; declare "
                f"them in state/input_ or give them a value in "
                f"constants_values"
            )
            if extra_hint:
                msg += f" -- {extra_hint}"
            raise ValueError(msg)

    # sympy objects are kept behind properties so Block.get_config(), which
    # serialises every plain attribute, does not trip over them.
    @property
    def state(self):
        return self._state

    @property
    def input(self):
        return self._input

    @property
    def state_equation(self):
        return self._state_equation

    @property
    def output_equation(self):
        return self._output_equation

    @property
    def constants_values(self):
        return dict(self._constants_values)

    @property
    def time_symbol(self):
        return self._time_symbol

    def linearize(self, x_op=None, u_op=None, t_op=0.0):
        """Exact ``(A, B)`` from the symbolic Jacobians at an operating point.

        Unlike a finite-difference linearisation this is differentiated, not
        estimated -- the point of carrying the equations symbolically.
        """
        if self.dim_state == 0:
            raise ValueError(f"{self.name} has no state to linearize")
        x_op = np.zeros(self.dim_state) if x_op is None else np.asarray(x_op, float)
        u_op = np.zeros(self.dim_input) if u_op is None else np.asarray(u_op, float)
        A = self.state_jacobian_equation_function(t_op, x_op, u_op)
        B = (
            self.input_jacobian_equation_function(t_op, x_op, u_op)
            if self.dim_input
            else np.zeros((self.dim_state, 0))
        )
        return A, B


class SymbolicMemorylessSystem(SymbolicDynamicalSystem):
    """A stateless symbolic system: ``y = g(t, u)``."""

    def __init__(
        self,
        output_equation,
        input_=None,
        constants_values=None,
        time_symbol=None,
        dt: float = 0,
        name: Optional[str] = None,
        clock=None,
    ):
        super().__init__(
            output_equation=output_equation,
            input_=input_,
            constants_values=constants_values,
            time_symbol=time_symbol,
            dt=dt,
            name=name,
            clock=clock,
        )


class BlockDiagram:
    """Thin SimuPy-shaped facade over :class:`~blocksim.core.System`.

    Provided so that SimuPy scripts port with minimal edits; the
    underlying blocksim ``System`` is available as ``.system``.
    """

    def __init__(self, *systems):
        self.system = System()
        self.systems = []
        for s in systems:
            self.add_system(s)

    def add_system(self, system):
        self.system.add(system)
        self.systems.append(system)
        return system

    def connect(self, from_system_output, to_system_input, outputs=None, inputs=None):
        """Wire ``from_system_output``'s ports to ``to_system_input``'s.

        ``outputs``/``inputs`` are index selectors, defaulting to all
        output ports and all input ports respectively.
        """
        outs = list(outputs) if outputs else list(range(from_system_output.num_outputs))
        ins = list(inputs) if inputs else list(range(to_system_input.num_inputs))
        if len(outs) != len(ins):
            raise ValueError(f"cannot connect {len(outs)} outputs to {len(ins)} inputs")
        for o, i in zip(outs, ins):
            self.system.connect(from_system_output, o, to_system_input, i)

    def simulate(self, tspan, dt_max=np.inf, record=None, **kwargs):
        """Run the diagram. ``tspan`` is a final time or ``(t0, tF)``.

        ``dt_max`` and ``record`` go to :meth:`Simulator.run`; anything else
        (``solver``, ``method``, ``rtol``, ``atol``) configures the
        :class:`~blocksim.core.Simulator` itself.
        """
        span = np.atleast_1d(np.asarray(tspan, dtype=float))
        t_start, t_final = (0.0, span[0]) if span.size == 1 else (span[0], span[-1])
        self.system.compile()
        return Simulator(self.system, **kwargs).run(
            t_start=t_start, t_final=t_final, dt_max=dt_max, record=record
        )
