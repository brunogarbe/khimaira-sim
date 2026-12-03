"""Contracts the engine owes every block, each one a fixed defect.

These five were reported by the 2026-09-07 core review and reproduced
before being fixed. None of them was caught by the existing suite, and
the reason is the same in every case: the tests drove the BLOCKS
directly, and these are all things the ENGINE does around a block --
what it passes to a callback, in what order it calls them, and what it
guarantees when something goes wrong. Every test here therefore runs a
`Simulator`.
"""

import numpy as np
import pytest

from blocksim import Block, PeriodicClock, Simulator, System
import blocksim.core as core
from blocksim.core import AlgebraicLoopError, FsolveAlgebraicSolver


# ==============================================================================
# 1. a clocked update() gets its OWN state, not the global vector
# ==============================================================================
class StateProbe(Block):
    """Records whatever `x` its clocked update() is handed."""

    def __init__(self, x0, clock, name):
        self.clock = clock
        self.seen = []
        super().__init__(
            num_states=1,
            num_outputs=1,
            clock=clock,
            name=name,
            outputs=[("y", None)],
            states=[("x", None)],
        )
        self.x0 = np.array([float(x0)])
        self.clock.bind(self)

    def initialize(self):
        super().initialize()
        self.seen = []

    def derivative(self, t, x):
        return np.zeros(1)

    def output(self, t, x):
        return np.copy(x)

    def update(self, t, x):
        self.seen.append(np.array(x, dtype=float))


def test_a_clocked_update_receives_block_local_state():
    """`update_blocks` used to hand every block the GLOBAL state vector.

    A block declaring `update(t, x)` then read x[0] -- the first state in
    the diagram, which belongs to whichever block was ordered first. With
    two one-state blocks holding 11 and 22, both saw [11, 22].
    """
    clock = PeriodicClock(period=1.0)
    first = StateProbe(11.0, clock, "first")
    second = StateProbe(22.0, clock, "second")

    sys = System()
    sys.add(first)
    sys.add(second)
    sys.compile()
    Simulator(sys).run(0.0, 2.0)

    assert first.seen and second.seen, "update() never ran"
    assert np.allclose(first.seen[0], [11.0]), (
        f"the first block saw {first.seen[0]}, not its own [11.]"
    )
    assert np.allclose(second.seen[0], [22.0]), (
        f"the second block saw {second.seen[0]}, not its own [22.]"
    )


# ==============================================================================
# 2. the simultaneous-event sweep respects crossing direction
# ==============================================================================
class OneWayRamp(Block):
    """`dx/dt = +1`, so the guard `x - 0.5` is only ever crossed UPWARD.

    Two handlers share that guard, one declared rising-only and one
    falling-only. `register_falling_first` controls the order they are
    registered in, which is the order the sweep walks them.
    """

    def __init__(self, register_falling_first, name="ramp"):
        super().__init__(
            num_states=1,
            num_outputs=1,
            name=name,
            outputs=[("x", None)],
            states=[("x", None)],
        )
        self.x0 = np.zeros(1)
        self.fired = []
        pairs = [
            (self.falling, -1, "falling_only"),
            (self.rising, +1, "rising_only"),
        ]
        if not register_falling_first:
            pairs.reverse()
        for handler, direction, label in pairs:
            self.add_event(self.guard, handler, direction=direction, name=label)

    def initialize(self):
        super().initialize()
        self.fired = []

    def derivative(self, t, x):
        return np.ones(1)

    def output(self, t, x):
        return np.copy(x)

    def guard(self, t, x):
        return x[0] - 0.5

    def falling(self, t, x):
        self.fired.append("falling")
        return np.array([2.0])  # jump clear of the guard

    def rising(self, t, x):
        self.fired.append("rising")
        return np.array([2.0])


@pytest.mark.parametrize("falling_first", [True, False])
def test_only_the_matching_direction_fires(falling_first):
    """The sweep used to dispatch every guard sitting near zero.

    On an upward crossing that ran the `direction=-1` handler. Worse, a
    handler may jump the state -- so once the wrong one had fired, the
    guard was no longer at zero and the RIGHT handler never ran. Which
    one won depended purely on registration order.
    """
    ramp = OneWayRamp(register_falling_first=falling_first)
    sys = System()
    sys.add(ramp)
    sys.compile()
    Simulator(sys).run(0.0, 1.0)

    assert ramp.fired == ["rising"], (
        f"an upward crossing fired {ramp.fired}; a direction=-1 handler "
        f"must not run on it"
    )


# ==============================================================================
# 3. cleanup happens even when the run fails
# ==============================================================================
class Lifecycle(Block):
    """Counts its own lifecycle callbacks, in order."""

    def __init__(self, name="lifecycle"):
        super().__init__(
            num_states=1,
            num_outputs=1,
            name=name,
            outputs=[("y", None)],
            states=[("x", None)],
        )
        self.x0 = np.zeros(1)
        self.calls = []

    def initialize(self):
        super().initialize()
        self.calls.append("initialize")

    def derivative(self, t, x):
        self.calls.append("derivative")
        return np.ones(1)

    def output(self, t, x):
        self.calls.append("output")
        return np.copy(x)

    def finish(self):
        self.calls.append("finish")


def test_finish_runs_when_the_solver_raises(monkeypatch):
    """`finish()` sat after `except StopSimulation: pass`, so any other
    exception skipped it -- leaking whatever `initialize()` acquired. An
    FMU terminates its instance in `finish()`, and without it the block
    cannot be run again."""
    block = Lifecycle()
    sys = System()
    sys.add(block)
    sys.compile()

    def explode(*args, **kwargs):
        raise RuntimeError("solver blew up")

    monkeypatch.setattr(core.ScipySolver, "integrate", explode)
    with pytest.raises(RuntimeError, match="solver blew up"):
        Simulator(sys).run(0.0, 1.0)

    assert block.calls.count("finish") == 1, (
        f"finish() ran {block.calls.count('finish')} times: {block.calls}"
    )


def test_a_failing_finish_does_not_replace_the_real_error(monkeypatch):
    """Cleanup runs while an exception is already on its way out. If a
    block's `finish()` raises there, the original cause disappears."""

    class BadFinish(Lifecycle):
        def finish(self):
            raise ValueError("cleanup exploded")

    sys = System()
    sys.add(BadFinish(name="bad"))
    sys.compile()

    def explode(*args, **kwargs):
        raise RuntimeError("the real problem")

    monkeypatch.setattr(core.ScipySolver, "integrate", explode)
    with pytest.raises(RuntimeError, match="the real problem"):
        Simulator(sys).run(0.0, 1.0)


# ==============================================================================
# 4. nothing is evaluated before initialize()
# ==============================================================================
def test_initialize_precedes_every_evaluation():
    """`method="auto"` probes the right-hand side to estimate stiffness,
    and the mass-matrix check evaluates too -- both used to run BEFORE
    the system was initialized. A block that establishes coefficients in
    `initialize()` was therefore probed in its unbuilt state, and an
    exception from the probe only produced a silent fallback to BDF."""
    block = Lifecycle()
    sys = System()
    sys.add(block)
    sys.compile()
    Simulator(sys).run(0.0, 0.5)  # method="auto" by default

    assert "initialize" in block.calls
    before = block.calls[: block.calls.index("initialize")]
    assert before == [], f"{before} happened before initialize()"
    assert block.calls.count("initialize") == 1, "initialized more than once"
    assert block.calls.count("finish") == 1, "finished more than once"


# ==============================================================================
# 5. a non-finite residual is not a solution
# ==============================================================================
def test_fsolve_solver_rejects_a_non_finite_residual():
    """`nan > ftol` is False, so a residual that is always NaN passed the
    convergence check and the solver returned its own starting guess as
    the answer."""
    solver = FsolveAlgebraicSolver()
    with pytest.raises(AlgebraicLoopError, match="finite"):
        solver.solve(lambda y: np.array([np.nan]), np.array([0.0]))


def test_fsolve_solver_still_accepts_a_real_solution():
    """The check must not reject arithmetic that actually works."""
    solver = FsolveAlgebraicSolver()
    root = solver.solve(lambda y: np.array([y[0] - 2.0]), np.array([0.0]))
    assert root[0] == pytest.approx(2.0)


def test_fsolve_solver_checks_the_residual_even_when_fsolve_is_happy():
    """`ier == 1` is fsolve's opinion of its own convergence test, not a
    guarantee that the residual is small."""
    solver = FsolveAlgebraicSolver(ftol=1e-10)
    with pytest.raises(AlgebraicLoopError):
        # no root anywhere: the residual is 1.0 whatever y is
        solver.solve(lambda y: np.ones(1), np.array([0.0]))


# ==============================================================================
# and two optimizations that had to preserve behaviour exactly
# ==============================================================================
def test_a_port_wired_twice_keeps_the_last_connection():
    """`compile()` used to scan every connection for every block --
    O(blocks x connections), and most of compile()'s time on a large
    diagram. It now buckets connections by destination in one pass.

    The behaviour that had to survive that is this one: connections are
    applied in order, so wiring a port twice leaves it on the LAST
    source. Bucketing preserves order within each destination.
    """
    from blocksim import Constant, Gain

    sys = System()
    first = sys.add(Constant(1.0, name="first"))
    second = sys.add(Constant(2.0, name="second"))
    gain = sys.add(Gain(K=1.0, name="gain"))
    sys.connect(first, 0, gain, 0)
    sys.connect(second, 0, gain, 0)  # same port, wins
    sys.compile()

    result = Simulator(sys).run(0.0, 0.1)
    assert float(np.asarray(result[gain]).ravel()[0]) == pytest.approx(2.0)


class CountingSource(Block):
    """Counts how often its output() is evaluated."""

    def __init__(self, name="counter"):
        super().__init__(num_outputs=1, name=name, outputs=[("y", None)])
        self.evaluations = 0

    def initialize(self):
        super().initialize()
        self.evaluations = 0

    def output(self, t):
        self.evaluations += 1
        return np.array([1.0])


class StateOnlyGuard(Block):
    """Its event condition declares (t, x) and never touches u."""

    def __init__(self, name="guarded"):
        super().__init__(
            num_inputs=1,
            num_states=1,
            num_outputs=1,
            name=name,
            inputs=[("u", None)],
            outputs=[("y", None)],
            states=[("x", None)],
        )
        self.x0 = np.zeros(1)
        self.add_event(self.guard, self.handler, direction=+1, name="never")

    def derivative(self, t, x, u):
        return np.ones(1)

    def output(self, t, x):
        return np.copy(x)

    def guard(self, t, x):
        return x[0] - 1e6  # deliberately never crossed

    def handler(self, t, x):
        return None


def test_a_state_only_guard_does_not_force_an_output_pass():
    """Every event callback used to run `_compute_outputs` over the whole
    diagram, even for a guard that declares only (t, x) and cannot read
    an output. The solver calls these on every trial step."""
    source = CountingSource()
    guarded = StateOnlyGuard()
    sys = System()
    sys.add(source)
    sys.add(guarded)
    sys.connect(source, 0, guarded, 0)
    sys.compile()

    events = sys.get_events_list()
    assert len(events) == 1
    sys.initialize()
    source.evaluations = 0
    for _ in range(10):
        events[0](0.1, np.zeros(sys.total_num_states))
    assert source.evaluations == 0, (
        f"a state-only guard triggered {source.evaluations} output "
        f"evaluations of an unrelated block"
    )


def test_a_guard_that_reads_u_still_gets_real_outputs():
    """The other half of the same change: skipping the output pass must
    only happen for guards that provably cannot use it."""

    class InputGuard(Block):
        def __init__(self):
            super().__init__(
                num_inputs=1,
                num_states=1,
                num_outputs=1,
                name="input_guard",
                inputs=[("u", None)],
                outputs=[("y", None)],
                states=[("x", None)],
            )
            self.x0 = np.zeros(1)
            self.fired = []
            self.add_event(self.guard, self.handler, direction=+1, name="cross")

        def initialize(self):
            super().initialize()
            self.fired = []

        def derivative(self, t, x, u):
            return np.ones(1)

        def output(self, t, x):
            return np.copy(x)

        def guard(self, t, x, u):
            return x[0] - u[0]

        def handler(self, t, x):
            self.fired.append(t)
            return np.array([10.0])

    from blocksim import Constant

    block = InputGuard()
    sys = System()
    sys.add(block)
    source = sys.add(Constant(0.4, name="threshold"))
    sys.connect(source, 0, block, 0)
    sys.compile()
    Simulator(sys).run(0.0, 1.0)

    assert block.fired, "the guard never fired, so it never saw its input"
    assert block.fired[0] == pytest.approx(0.4, abs=1e-6)


# ==============================================================================
# and the sparsity work: same structure, without the n^2 arrays
# ==============================================================================
class Decay(Block):
    """One state, no inputs: dx/dt = -x, independent of everything."""

    def __init__(self, name):
        super().__init__(
            num_states=1,
            num_outputs=1,
            name=name,
            outputs=[("y", None)],
            states=[("x", None)],
        )
        self.x0 = np.ones(1)

    def derivative(self, t, x):
        return -x

    def output(self, t, x):
        return np.copy(x)


def _independent(n):
    sys = System()
    for i in range(n):
        sys.add(Decay(f"d{i}"))
    return sys.compile()


def test_the_sparse_pattern_is_the_dense_one():
    """`jacobian_sparsity(sparse=True)` must be the same structure, not
    an approximation of it -- the dense form is only n^2 bytes of the
    same information."""
    sys = _independent(40)
    dense = sys.jacobian_sparsity()
    sparse = sys.jacobian_sparsity(sparse=True)
    assert sparse.shape == dense.shape
    assert np.array_equal(sparse.toarray(), dense)
    # 40 independent decays: exactly the diagonal
    assert sparse.nnz == 40


def test_the_sparse_pattern_costs_a_fraction_of_the_dense_one():
    """The point of the exercise. The dense pattern is one byte per
    entry whatever the structure; this model's is a diagonal."""
    sys = _independent(200)
    dense = sys.jacobian_sparsity()
    sparse = sys.jacobian_sparsity(sparse=True)
    stored = sparse.data.nbytes + sparse.indices.nbytes + sparse.indptr.nbytes
    assert dense.nbytes == 200 * 200
    assert stored * 10 < dense.nbytes, (
        f"sparse form stores {stored} bytes against the dense {dense.nbytes}"
    )


def test_an_empty_system_still_gives_an_empty_pattern():
    sys = System().compile()
    assert sys.jacobian_sparsity().shape == (0, 0)
    assert sys.jacobian_sparsity(sparse=True).shape == (0, 0)


def test_the_fused_jacobian_is_the_same_dense_or_sparse():
    """`FusedSystem` now differentiates only where a derivative can be
    nonzero, and can hand the result over without building an n^2
    array. Both forms have to be the same numbers."""
    pytest.importorskip("sympy")
    from blocksim import Sine, TransferFunction

    sys = System()
    previous = sys.add(Sine(frequency=0.5, name="u"))
    for i in range(12):
        lag = sys.add(TransferFunction([1.0], [0.5, 1.0], name=f"lag{i}"))
        sys.connect(previous, 0, lag, 0)
        previous = lag
    sys.compile()
    fused = sys.fuse()

    state = np.linspace(-1.0, 1.0, fused.n_states)
    dense = fused.jacobian(0.3, state)
    sparse = fused.jacobian_sparse(0.3, state)
    assert np.array_equal(dense, sparse.toarray())

    # a chain is banded, not dense -- that is what makes this worth doing
    assert sparse.nnz < fused.n_states**2 / 4

    # and the structural pruning must not have dropped a real entry:
    # check against central differences of the fused right-hand side
    numeric = np.zeros_like(dense)
    step = 1e-6
    for j in range(fused.n_states):
        plus, minus = state.copy(), state.copy()
        plus[j] += step
        minus[j] -= step
        numeric[:, j] = (fused.derivative(0.3, plus) - fused.derivative(0.3, minus)) / (
            2 * step
        )
    assert np.max(np.abs(dense - numeric)) < 1e-6


# ==============================================================================
# and the adapter, which now compiles its forwarding call
# ==============================================================================
def test_the_adapter_forwards_by_name_not_position():
    """The adapter emits `_fn(u, t)` for a block that declared them in
    that order, rather than assembling a keyword dict per call. Forwarding
    must still follow the DECLARED NAMES: a block writing
    `def output(self, u, t)` gets its input in `u` and the time in `t`."""
    from blocksim.core import _build_adapter

    class Reversed:
        def output(self, u, t):
            return (u, t)

    adapter = _build_adapter(Reversed().output)
    assert adapter.param_names == ("u", "t")
    assert adapter(0.5, "state", "discrete", "input") == ("input", 0.5)


class SubsetProbe:
    """One hook per declared subset of (t, x, xd, u)."""

    def none(self):
        return ()

    def just_t(self, t):
        return (t,)

    def t_x(self, t, x):
        return (t, x)

    def just_u(self, u):
        return (u,)

    def t_u(self, t, u):
        return (t, u)

    def t_x_u(self, t, x, u):
        return (t, x, u)

    def everything(self, t, x, xd, u):
        return (t, x, xd, u)


@pytest.mark.parametrize(
    "hook, params",
    [
        ("none", ()),
        ("just_t", ("t",)),
        ("t_x", ("t", "x")),
        ("just_u", ("u",)),
        ("t_u", ("t", "u")),
        ("t_x_u", ("t", "x", "u")),
        ("everything", ("t", "x", "xd", "u")),
    ],
)
def test_every_declared_subset_gets_the_right_values(hook, params):
    """One compiled wrapper per signature, so each subset is its own
    generated function -- worth checking all the shapes that occur."""
    from blocksim.core import _build_adapter

    adapter = _build_adapter(getattr(SubsetProbe(), hook))
    assert adapter.param_names == params

    values = {"t": 1.0, "x": "X", "xd": "XD", "u": "U"}
    got = adapter(values["t"], values["x"], values["xd"], values["u"])
    assert got == tuple(values[p] for p in params)


def test_the_adapter_still_refuses_an_unknown_parameter():
    """The validation has to happen BEFORE the source is built -- it is
    what makes generating that source safe."""
    from blocksim.core import _build_adapter

    class Bad:
        def output(self, t, velocity):
            return None

    with pytest.raises(TypeError, match="velocity"):
        _build_adapter(Bad().output)
