"""
`ScaledAlgebraicSolver` -- the loop solver promoted out of the engine
library into the core.

Two ideas are under test. Solve in *relative* terms, so one residual
vector can hold pressures near 1e6 and efficiencies near 1 without the
Newton step seeing only the pascals. And propagate before solving:
blocksim's loop residual is always `g(y) - y`, so adding it to `y` is a
Picard step, and a few of those carry a seeded operating point along the
loop one block per sweep -- which is what turns a vector of zeros into
something Newton can start from.
"""

import numpy as np
import pytest

from blocksim import (
    AlgebraicGroup,
    AlgebraicLoopError,
    Block,
    Constant,
    FsolveAlgebraicSolver,
    Gain,
    ScaledAlgebraicSolver,
    Simulator,
    Sum,
    System,
    WiringError,
)


# --------------------------------------------------------------------------
# fixtures: residuals in blocksim's fixed-point form, g(y) - y
# --------------------------------------------------------------------------
class Counted:
    """A residual that remembers how often it was called."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, y):
        self.calls += 1
        return self.fn(y)


def chain(depth, a=0.6, b=1.0):
    """`y_k = a*y_(k-1) + b`, with `y_-1 = 0`.

    A pure propagation problem: one Picard sweep resolves exactly one
    more link, so `depth` sweeps land on the answer to the last bit.
    Returns (residual, exact solution).
    """

    def residual(y):
        g = np.empty_like(y)
        g[0] = b
        g[1:] = a * y[:-1] + b
        return g - y

    exact = np.empty(depth)
    value = 0.0
    for k in range(depth):
        value = a * value + b
        exact[k] = value
    return residual, exact


def badly_scaled(y):
    """[pressure ~1e6, efficiency ~0.9] in one residual vector."""
    pressure, eta = y
    return np.array([1e6 * eta**2 - pressure, 0.9 - 0.1 * (pressure / 1e6) - eta])


# --------------------------------------------------------------------------
# scaling
# --------------------------------------------------------------------------
def test_scale_is_relative_above_the_floor_and_absolute_below():
    solver = ScaledAlgebraicSolver()
    weights = solver.scale(np.array([1e6, 0.3, -2.0, 0.0]))
    assert np.array_equal(weights, [1e6, 1.0, 2.0, 1.0])


def test_scale_floor_is_configurable():
    """A loop whose signals all live far below 1 wants a lower floor."""
    solver = ScaledAlgebraicSolver(scale_floor=1e-6)
    weights = solver.scale(np.array([1e-3, 1e-9]))
    assert np.array_equal(weights, [1e-3, 1e-6])


def test_a_mixed_unit_loop_converges_in_relative_terms():
    solver = ScaledAlgebraicSolver()
    y = solver.solve(badly_scaled, np.array([1e5, 0.5]))

    residual = np.abs(badly_scaled(y))
    assert np.all(residual / solver.scale(y) <= solver.ftol)
    # and the pressure really is relatively accurate, not just small
    assert residual[0] / abs(y[0]) < 1e-12


# --------------------------------------------------------------------------
# propagation
# --------------------------------------------------------------------------
def test_sweeps_solve_a_chain_that_newton_is_not_given_time_to():
    """With fsolve capped at three evaluations, the sweeps have to do
    all the work -- and on a pure chain they do it exactly."""
    depth = 12
    residual, exact = chain(depth)

    starved = ScaledAlgebraicSolver(sweeps=0, maxfev=3)
    with pytest.raises(AlgebraicLoopError):
        starved.solve(residual, np.zeros(depth))

    propagating = ScaledAlgebraicSolver(sweeps=depth + 2, maxfev=3)
    y = propagating.solve(residual, np.zeros(depth))
    assert np.allclose(y, exact, rtol=0, atol=1e-12)


def oscillating(y):
    """`y = 2(1 - y)`: a real cycle, not a chain. Picard on it is
    `y <- 2 - 2y`, which oscillates away from the root at 2/3, so the
    sweeps can only make things worse here."""
    return 2.0 * (1.0 - y) - y


def test_the_sweeps_stop_once_they_stop_helping():
    solver = ScaledAlgebraicSolver(sweeps=200, patience=3)
    y = solver.solve(oscillating, np.zeros(1))
    assert y[0] == pytest.approx(2.0 / 3.0)


def test_sweeps_can_be_turned_off():
    """The Picard phase assumes blocksim's `g(y) - y` residual form; a
    caller using some other form disables it."""
    residual, exact = chain(6)
    counted = Counted(residual)
    solver = ScaledAlgebraicSolver(sweeps=0)
    y = solver.solve(counted, np.zeros(6))
    assert np.allclose(y, exact)


# --------------------------------------------------------------------------
# what the warm start buys
# --------------------------------------------------------------------------
def test_a_converged_warm_start_costs_one_evaluation():
    """The loop is re-solved constantly during an integration, often at
    a point that has barely moved."""
    residual, exact = chain(8)
    counted = Counted(residual)
    y = ScaledAlgebraicSolver().solve(counted, exact.copy())
    assert counted.calls == 1
    assert np.array_equal(y, exact)


def test_a_warm_start_gives_up_on_unhelpful_sweeps_at_once():
    """Cold, the sweeps have to be waited out. Warm -- below
    `patient_above` -- there is nothing to propagate, so a loop Picard
    cannot help must not spend the full patience on every step of an
    integration."""
    cold = Counted(oscillating)
    ScaledAlgebraicSolver(sweeps=50, patience=8).solve(cold, np.zeros(1))

    warm = Counted(oscillating)
    ScaledAlgebraicSolver(sweeps=50, patience=8).solve(
        warm, np.array([2.0 / 3.0 + 1e-6])
    )

    assert warm.calls < cold.calls


def test_a_warm_start_still_uses_the_cheap_sweeps_when_they_work():
    """A sweep costs one evaluation against Newton's n+1, so on a loop
    that propagates there is no reason to skip them."""
    residual, exact = chain(8)
    warm = Counted(residual)
    y = ScaledAlgebraicSolver(sweeps=50).solve(warm, exact + 1e-6)
    assert np.allclose(y, exact, atol=1e-11)
    assert warm.calls < 10  # never reached Newton


# --------------------------------------------------------------------------
# failure
# --------------------------------------------------------------------------
def test_no_root_is_reported_with_the_scaled_residual():
    def impossible(y):
        return np.array([1.0])  # y - (y + 1) can never be zero

    solver = ScaledAlgebraicSolver()
    with pytest.raises(AlgebraicLoopError, match="scaled residual"):
        solver.solve(impossible, np.zeros(1))


def test_failure_message_is_the_extension_point():
    """How a domain solver says something useful about its own loop
    without reimplementing the numerics."""

    class Domain(ScaledAlgebraicSolver):
        def failure_message(self, norm, ier, msg):
            return f"the compressor surged (residual {norm:.2g})"

    with pytest.raises(AlgebraicLoopError, match="compressor surged"):
        Domain().solve(lambda y: np.array([1.0]), np.zeros(1))


# --------------------------------------------------------------------------
# seeding: Block.initial_output
# --------------------------------------------------------------------------
class Guess(Block):
    """A solver independent, self-wired into its own loop."""

    def __init__(self, guess=None, gain=0.2, name=None):
        self.guess = guess
        self.gain = float(gain)
        super().__init__(num_inputs=2, num_outputs=1, name=name)
        self[0] >> self[0]

    def output(self, u):
        return np.array([u[0] + self.gain * u[1]])

    def initial_output(self):
        return None if self.guess is None else np.array([float(self.guess)])


class Square(Block):
    """err = target - w**2."""

    def __init__(self, target=9.0, name=None):
        self.target = float(target)
        super().__init__(num_inputs=1, num_outputs=1, name=name)

    def output(self, u):
        return np.array([self.target - u[0] ** 2])


def seeded_system(guess):
    sys = System()
    unknown = sys.add(Guess(guess, name="w"))
    law = sys.add(Square(9.0, name="law"))
    sys.connect(unknown, 0, law, 0)
    sys.connect(law, 0, unknown, 1)
    sys.compile()
    group = next(s for s in sys.eval_plan if isinstance(s, AlgebraicGroup))
    return sys, unknown, group


def offset_of(group, block):
    """Where `block`'s outputs start inside the group's warm-start vector."""
    pos = 0
    for data in group.blocks:
        if data.model is block:
            return pos
        pos += len(data.output_index)
    raise AssertionError("block is not in the group")


def test_compile_plants_the_guess_in_the_warm_start():
    sys, unknown, group = seeded_system(4.0)
    assert group.last_y[offset_of(group, unknown)] == 4.0


def test_no_guess_leaves_the_slot_alone():
    sys, unknown, group = seeded_system(None)
    assert group.last_y[offset_of(group, unknown)] == 0.0


def test_recompiling_re_seeds():
    """compile() builds fresh groups, so there is never a converged
    warm start here to destroy."""
    sys, unknown, group = seeded_system(4.0)
    sys.output(0.0, np.zeros(0))
    assert group.last_y[offset_of(group, unknown)] == pytest.approx(3.0)

    sys.compile()
    group = next(s for s in sys.eval_plan if isinstance(s, AlgebraicGroup))
    assert group.last_y[offset_of(group, unknown)] == 4.0


def test_a_wrong_sized_guess_is_rejected():
    class Bad(Guess):
        def initial_output(self):
            return np.array([1.0, 2.0])  # but num_outputs is 1

    sys = System()
    unknown = sys.add(Bad(1.0, name="w"))
    law = sys.add(Square(9.0, name="law"))
    sys.connect(unknown, 0, law, 0)
    sys.connect(law, 0, unknown, 1)
    with pytest.raises(WiringError, match="initial_output"):
        sys.compile()


def test_the_seeded_loop_finds_its_root():
    sys, unknown, _ = seeded_system(4.0)
    out = sys.output(0.0, np.zeros(0))
    assert out[sys.blocks_spec[unknown].output_index[0]] == pytest.approx(3.0)


# --------------------------------------------------------------------------
# the default, and the old behaviour still available
# --------------------------------------------------------------------------
def test_scaled_is_now_the_default():
    assert isinstance(System().algebraic_solver, ScaledAlgebraicSolver)


def test_the_textbook_loop_still_gives_the_textbook_answer():
    """y = G(c - y) with c = 1, G = 2 has the fixed point y = 2/3 --
    and Picard on it diverges, so the sweeps must not spoil it."""
    sys = System()
    src = sys.add(Constant(1.0, name="c"))
    err = sys.add(Sum(signs="+-", name="e"))
    gain = sys.add(Gain(K=2.0, name="G"))
    sys.connect(src, 0, err, 0)
    sys.connect(gain, 0, err, 1)
    sys.connect(err, 0, gain, 0)
    sys.compile()

    res = Simulator(sys).run(0.0, 1.0)
    assert np.allclose(res.y[sys.blocks_spec[gain].output_index[0], :], 2.0 / 3.0)
    assert np.allclose(res.y[sys.blocks_spec[err].output_index[0], :], 1.0 / 3.0)


def test_an_unsolvable_loop_still_refuses():
    """y = c + y has no consistent signal at all."""
    sys = System()
    src = sys.add(Constant(1.0, name="c"))
    total = sys.add(Sum(signs="++", name="sum"))
    sys.connect(src, 0, total, 0)
    sys.connect(total, 0, total, 1)
    sys.compile()

    with pytest.raises(AlgebraicLoopError):
        Simulator(sys).run(0.0, 1.0)


def test_the_plain_fsolve_backend_is_still_selectable():
    sys = System(algebraic_solver=FsolveAlgebraicSolver())
    src = sys.add(Constant(1.0, name="c"))
    err = sys.add(Sum(signs="+-", name="e"))
    gain = sys.add(Gain(K=2.0, name="G"))
    sys.connect(src, 0, err, 0)
    sys.connect(gain, 0, err, 1)
    sys.connect(err, 0, gain, 0)
    sys.compile()

    res = Simulator(sys).run(0.0, 1.0)
    assert np.allclose(res.y[sys.blocks_spec[gain].output_index[0], :], 2.0 / 3.0)


# --------------------------------------------------------------------------
# the engine solver is now a tuning of the core one
# --------------------------------------------------------------------------
def test_engine_solver_is_a_tuned_core_solver():
    from blocksim import EngineLoopSolver

    engine = EngineLoopSolver()
    assert isinstance(engine, ScaledAlgebraicSolver)
    assert engine.ftol == 1e-6  # design-point, not inner-loop
    assert engine.sweeps == 60  # a turbofan flow path is deep
    assert engine.patient_above == 0.0  # always fully patient


def test_engine_solver_keeps_its_own_advice():
    from blocksim import EngineLoopSolver

    with pytest.raises(AlgebraicLoopError, match="Balance guesses"):
        EngineLoopSolver().solve(lambda y: np.array([1.0]), np.zeros(1))
