"""
Symbolic fusion: the whole diagram collapsed into one expression.

The load-bearing test is `verify()` -- the fused form is supposed to be
the *same* model, so every difference from the block-by-block engine
should be round-off. Everything else here checks that a block's
equations were written down correctly, that the analytic Jacobian is the
derivative of them, and that a diagram which cannot be fused says so
instead of being fused wrongly.
"""

import numpy as np
import pytest

from blocksim import (
    Abs,
    AlgebraicGroup,
    Block,
    Constant,
    DeadZone,
    Delay,
    Gain,
    Integrator,
    MathFunction,
    PIDController,
    PeriodicClock,
    Ramp,
    Saturation,
    ScipySolver,
    SecondOrderIntegrator,
    Sign,
    Simulator,
    Sine,
    StateSpace,
    Step,
    Sum,
    System,
    TransferFunction,
)
from blocksim.fusion import FusedSystem, FusionError

pytest.importorskip("sympy")

TOL = 1e-11


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def control_loop():
    """PID around a second-order plant, with a saturation and a
    disturbance -- one of most of the fusible block kinds at once."""
    sys = System()
    ref = sys.add(Step(step_time=1.0, step_value=2.0, name="ref"))
    err = sys.add(Sum(signs="+-", name="e"))
    pid = sys.add(PIDController(Kp=2.0, Ki=0.5, Kd=0.1, tau=0.05, name="pid"))
    sat = sys.add(Saturation(limit_min=-5.0, limit_max=5.0, name="sat"))
    plant = sys.add(TransferFunction([1.0], [1.0, 0.8, 1.0], name="plant"))
    dist = sys.add(Sine(amplitude=0.1, frequency=3.0, name="d"))
    mix = sys.add(Sum(signs="++", name="mix"))
    sys.connect(ref, 0, err, 0)
    sys.connect(plant, 0, err, 1)
    sys.connect(err, 0, pid, 0)
    sys.connect(pid, 0, sat, 0)
    sys.connect(sat, 0, mix, 0)
    sys.connect(dist, 0, mix, 1)
    sys.connect(mix, 0, plant, 0)
    return sys.compile(), plant


def driven(block, driver=None, extra=None):
    """`driver -> block`, compiled. Used to check one block's equations."""
    sys = System()
    target = sys.add(block)
    if block.num_inputs:
        source = sys.add(driver if driver is not None else Sine(name="drive"))
        for port in range(block.num_inputs):
            sys.connect(source, port % source.num_outputs, target, port)
    if extra is not None:
        extra(sys, target)
    return sys.compile()


def assert_fusion_is_faithful(system, samples=30, scale=1.0, t_span=(0.0, 4.0)):
    fused = system.fuse()
    dx_err, y_err = fused.verify(samples=samples, scale=scale, t_span=t_span)
    assert dx_err < TOL, f"derivative differs by {dx_err:.3g}"
    assert y_err < TOL, f"output differs by {y_err:.3g}"
    return fused


# --------------------------------------------------------------------------
# it is the same model
# --------------------------------------------------------------------------
def test_a_whole_control_loop_fuses_faithfully():
    sys, _ = control_loop()
    fused = assert_fusion_is_faithful(sys, samples=50, scale=2.0)
    assert fused.n_states == 4  # 2 for the PID, 2 for the plant
    assert isinstance(fused, FusedSystem)


def test_the_jacobian_is_the_derivative_of_the_fused_equations():
    sys, _ = control_loop()
    fused = sys.fuse()
    x = np.array([0.3, -0.2, 0.5, 0.1])
    t = 2.0

    analytic = fused.jacobian(t, x)
    numeric = np.empty_like(analytic)
    f0 = fused.derivative(t, x)
    for j in range(x.size):
        step = 1e-7
        xp = x.copy()
        xp[j] += step
        numeric[:, j] = (fused.derivative(t, xp) - f0) / step

    assert np.allclose(analytic, numeric, atol=1e-6)


def test_the_jacobian_respects_a_saturated_path():
    """A clipped saturation has zero gradient, and the exact Jacobian
    should say so rather than smearing a finite difference across the
    corner."""
    sys, _ = control_loop()
    fused = sys.fuse()
    # at this point the PID demand is far past the +5 limit
    jac = fused.jacobian(2.0, np.array([0.3, -0.2, 0.5, 0.1]))
    assert np.allclose(jac[:, 0], 0.0)  # the integral state is cut off


def test_fusing_a_diagram_with_no_states():
    sys = System()
    src = sys.add(Constant(2.0, name="c"))
    gain = sys.add(Gain(K=3.0, name="g"))
    sys.connect(src, 0, gain, 0)
    sys.compile()

    fused = sys.fuse()
    assert fused.n_states == 0
    assert fused.derivative(0.0, np.zeros(0)).size == 0
    assert np.allclose(fused.output(0.0, np.zeros(0)), sys.output(0.0, np.zeros(0)))


# --------------------------------------------------------------------------
# one block at a time
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "block, driver",
    [
        (Gain(K=2.5), None),
        (Gain(K=[1.0, -2.0]), Constant([0.7, 1.3])),
        (Gain(K=[[1.0, 2.0], [3.0, -1.0]]), Constant([0.7, 1.3])),
        (Sum(signs="+-+"), None),
        (Sum(signs="+-", width=2), Constant([1.0, 2.0, 3.0, 4.0])),
        (Abs(), None),
        (Sign(), None),
        (MathFunction("square"), None),
        (MathFunction("sqrt"), Constant(2.0)),
        (MathFunction("exp"), None),
        (MathFunction("log"), Constant(3.0)),
        (MathFunction("sin"), None),
        (MathFunction("cos"), None),
        (MathFunction("reciprocal"), Constant(4.0)),
        (Saturation(limit_min=-0.4, limit_max=0.6), None),
        (DeadZone(limit_min=-0.3, limit_max=0.3), None),
        (Integrator(initial_value=[0.0, 1.0]), Constant([0.5, -0.5])),
        (SecondOrderIntegrator(), None),
        (
            StateSpace(
                [[-1.0, 0.5], [0.0, -2.0]], [[1.0], [0.0]], [[1.0, 1.0]], [[0.3]]
            ),
            None,
        ),
        (TransferFunction([2.0, 1.0], [1.0, 3.0, 2.0]), None),
        (PIDController(Kp=1.5, Ki=0.4, Kd=0.2, tau=0.1), None),
    ],
    ids=lambda v: type(v).__name__ if isinstance(v, Block) else "",
)
def test_each_block_writes_itself_down_correctly(block, driver):
    assert_fusion_is_faithful(driven(block, driver), scale=0.7)


@pytest.mark.parametrize(
    "source",
    [
        Constant(1.25),
        Constant([1.0, -2.0]),
        Step(step_time=1.5, initial_value=0.5, step_value=2.5),
        Step(step_time=[0.5, 1.0, 2.0], step_value=[1.0, 2.0, 3.0]),
        Ramp(slope=2.0, start_time=1.0, initial_value=0.5),
        Sine(amplitude=1.5, frequency=2.0, phase=0.3, bias=-0.2),
    ],
    ids=lambda v: type(v).__name__,
)
def test_each_source_writes_itself_down_correctly(source):
    sys = System()
    src = sys.add(source)
    sink = sys.add(Integrator(initial_value=[0.0] * source.num_outputs, name="i"))
    sys.connect(src, 0, sink, 0)
    if source.num_outputs > 1:
        sys.connect(src, 1, sink, 1)
    sys.compile()
    assert_fusion_is_faithful(sys, t_span=(0.0, 3.0))


def test_a_step_jumps_at_exactly_its_step_time():
    """The block takes the new value at `t >= step_time`, so the fused
    Heaviside has to be pinned to 1 at zero, not to the usual 1/2."""
    sys = System()
    src = sys.add(Step(step_time=1.0, initial_value=0.0, step_value=4.0, name="s"))
    sink = sys.add(Integrator(name="i"))
    sys.connect(src, 0, sink, 0)
    sys.compile()
    fused = sys.fuse()

    idx = sys.blocks_spec[src].output_index[0]
    for t, expected in ((0.999, 0.0), (1.0, 4.0), (1.001, 4.0)):
        assert fused.output(t, np.zeros(1))[idx] == pytest.approx(expected)
        assert fused.output(t, np.zeros(1))[idx] == sys.output(t, np.zeros(1))[idx]


# --------------------------------------------------------------------------
# algebraic loops, solved rather than iterated
# --------------------------------------------------------------------------
def unity_loop(gain=2.0, command=1.0):
    """`y = G(c - y)`, the smallest real algebraic loop there is."""
    sys = System()
    src = sys.add(Constant(command, name="c"))
    err = sys.add(Sum(signs="+-", name="e"))
    blk = sys.add(Gain(K=gain, name="G"))
    sys.connect(src, 0, err, 0)
    sys.connect(blk, 0, err, 1)
    sys.connect(err, 0, blk, 0)
    sys.compile()
    return sys, blk


def test_a_linear_loop_is_solved_in_closed_form():
    """`y = G(c - y)` has the answer `Gc/(1+G)`, and fusion writes that
    down instead of iterating to it."""
    sys, blk = unity_loop(gain=2.0)
    fused = sys.fuse()
    index = sys.blocks_spec[blk].output_index[0]
    assert fused.output(0.0, np.zeros(0))[index] == pytest.approx(2.0 / 3.0)


def test_the_closed_form_agrees_with_what_the_solver_iterates_to():
    """The load-bearing property: a fused loop is the same model, not a
    second one that happens to look similar.

    The tolerance here is the *iterated* answer's, not the closed form's.
    `Gc/(1+G)` is exact to the last bit; Newton stops when its residual
    is small enough, a few parts in 1e12 out. Fusing a loop is one of
    the rare optimisations that makes the answer better rather than
    only faster.
    """
    for gain in (0.25, 2.0, 50.0):
        sys, blk = unity_loop(gain=gain)
        fused = sys.fuse()
        index = sys.blocks_spec[blk].output_index[0]
        assert fused.output(0.0, np.zeros(0))[index] == pytest.approx(
            sys.output(0.0, np.zeros(0))[index], rel=1e-8
        )
        assert fused.output(0.0, np.zeros(0))[index] == pytest.approx(
            gain / (1.0 + gain), rel=1e-15
        )


def closed_plant():
    """A plant with direct feedthrough, closed on itself.

    An integrator in the forward path would break the loop -- that is
    what integrators are for -- so the plant here has a `D` term, which
    is what makes the ring genuinely simultaneous while still carrying a
    state through it.

        x' = -x + u,  y = -x + 2u,  u = 1 - y
    """
    sys = System()
    cmd = sys.add(Constant(1.0, name="c"))
    err = sys.add(Sum(signs="+-", name="e"))
    plant = sys.add(StateSpace([[-1.0]], [[1.0]], [[-1.0]], D=[[2.0]], name="P"))
    sys.connect(cmd, 0, err, 0)
    sys.connect(plant, 0, err, 1)
    sys.connect(err, 0, plant, 0)
    sys.compile()
    assert any(isinstance(s, AlgebraicGroup) for s in sys.eval_plan)
    return sys, plant


def test_a_loop_around_a_state_still_carries_the_state():
    """The loop solution depends on x, so it has to survive into the
    derivative and into the Jacobian rather than being frozen."""
    sys, plant = closed_plant()
    fused = sys.fuse()
    state_error, output_error = fused.verify(samples=8)
    assert state_error < 1e-9 and output_error < 1e-9

    # solving the ring by hand: y = (2c - x)/3, so x' = -2x/3 + c/3
    index = sys.blocks_spec[plant].output_index[0]
    for x in (0.0, 0.3, -1.7):
        state = np.array([x])
        assert fused.output(0.0, state)[index] == pytest.approx((2.0 - x) / 3.0)
        assert fused.derivative(0.0, state)[0] == pytest.approx(-2.0 * x / 3.0 + 1 / 3)
    assert fused.jacobian(0.0, np.array([0.3]))[0, 0] == pytest.approx(-2.0 / 3.0)


def test_fusing_a_loop_removes_it_from_the_work():
    """The point of doing this at all: the fused right-hand side never
    calls the blocks, because there is nothing left to iterate."""
    sys, _ = closed_plant()
    fused = sys.fuse()

    calls = []
    original = Sum.output
    Sum.output = lambda self, t, u: (calls.append(1), original(self, t, u))[1]
    try:
        fused.derivative(0.0, np.array([0.2]))
        fused.output(0.0, np.array([0.2]))
    finally:
        Sum.output = original
    assert calls == []


def test_a_loop_of_several_blocks_is_solved_together():
    """Two gains and two junctions in one ring: four unknowns, one LU."""
    sys = System()
    cmd = sys.add(Constant(6.0, name="c"))
    err = sys.add(Sum(signs="+-", name="e"))
    fwd = sys.add(Gain(K=3.0, name="G"))
    inner = sys.add(Sum(signs="++", name="s"))
    back = sys.add(Gain(K=0.5, name="H"))
    sys.connect(cmd, 0, err, 0)
    sys.connect(back, 0, err, 1)
    sys.connect(err, 0, fwd, 0)
    sys.connect(fwd, 0, inner, 0)
    sys.connect(cmd, 0, inner, 1)
    sys.connect(inner, 0, back, 0)
    sys.compile()

    fused = sys.fuse()
    _, output_error = fused.verify(samples=4)
    assert output_error < 1e-12

    # by hand: y = 3(6 - 0.5(y + 6)) = 9 - 1.5y, so y = 3.6
    assert fused.output(0.0, np.zeros(0))[
        sys.blocks_spec[fwd].output_index[0]
    ] == pytest.approx(3.6)


def test_a_nonlinear_loop_is_refused_by_name():
    """sympy could sometimes solve one, and would sometimes hand back
    several branches with no way to tell which the run is on. The numeric
    solver keeps these."""

    class Squarer(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=1, num_outputs=1, name=name)

        def output(self, t, u):
            return np.array([0.1 * u[0] ** 2])

        def symbolic_output(self, t, x, u):
            return [0.1 * u[0] ** 2]

    sys = System()
    src = sys.add(Constant(1.0, name="c"))
    err = sys.add(Sum(signs="+-", name="e"))
    sqr = sys.add(Squarer(name="q"))
    sys.connect(src, 0, err, 0)
    sys.connect(sqr, 0, err, 1)
    sys.connect(err, 0, sqr, 0)
    sys.compile()

    with pytest.raises(FusionError, match="nonlinear in its own outputs"):
        sys.fuse()


def test_a_singular_loop_is_refused_with_the_reason():
    """Unity positive feedback around a gain of one: no consistent signal
    exists, and `analysis.feedback` refuses the same thing from the
    linear-algebra end."""
    sys = System()
    src = sys.add(Constant(1.0, name="c"))
    total = sys.add(Sum(signs="++", name="s"))
    blk = sys.add(Gain(K=1.0, name="G"))
    sys.connect(src, 0, total, 0)
    sys.connect(blk, 0, total, 1)
    sys.connect(total, 0, blk, 0)
    sys.compile()

    with pytest.raises(FusionError, match="singular"):
        sys.fuse()


# --------------------------------------------------------------------------
# what it refuses, and why
# --------------------------------------------------------------------------
def test_a_clocked_block_is_held_rather_than_refused():
    """A discrete state used to make the whole diagram unfusible. It
    does change the equations -- but only at a tick, and the scheduler
    already cuts the timeline there, so the block becomes the CUT and
    the continuous subgraph around it is fused as usual."""
    sys = System()
    clock = PeriodicClock(period=0.1)
    src = sys.add(Constant(1.0, name="c"))
    delay = sys.add(Delay(clock=clock, name="d"))
    sys.connect(src, 0, delay, 0)
    sys.compile()

    fused = sys.fuse()
    assert [b.name for b in fused.held_blocks] == ["d"]
    assert fused.n_held == 1


def test_an_event_handler_is_refused():
    class Bouncing(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=0, num_outputs=1, num_states=1, name=name)
            self.x0 = np.array([1.0])
            self.add_event(lambda t, x: x[0], lambda t, x: -x)

        def derivative(self, t, x):
            return -x

        def output(self, t, x):
            return x

    sys = System()
    sys.add(Bouncing(name="ball"))
    sys.compile()
    with pytest.raises(FusionError, match="event handlers"):
        sys.fuse()


def test_a_mass_matrix_is_refused():
    class Implicit(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=0, num_outputs=1, num_states=1, name=name)
            self.x0 = np.array([1.0])

        def derivative(self, t, x):
            return -x

        def output(self, t, x):
            return x

        def mass_matrix(self):
            return np.array([[2.0]])

    sys = System()
    sys.add(Implicit(name="m"))
    sys.compile()
    with pytest.raises(FusionError, match="mass matrix"):
        sys.fuse()


def test_a_block_that_cannot_be_written_down_names_itself():
    class Opaque(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=1, num_outputs=1, name=name)

        def output(self, t, u):
            return np.array([np.interp(u[0], [0.0, 1.0], [2.0, 3.0])])

    sys = System()
    src = sys.add(Constant(0.5, name="c"))
    opaque = sys.add(Opaque(name="table"))
    sys.connect(src, 0, opaque, 0)
    sys.compile()

    with pytest.raises(FusionError, match="table.*cannot be written"):
        sys.fuse()


# --------------------------------------------------------------------------
# extending it
# --------------------------------------------------------------------------
def test_a_block_can_supply_its_own_equations():
    class Cubic(Block):
        """y = k u^3, dx/dt = -x + y."""

        def __init__(self, k=2.0, name=None):
            self.k = float(k)
            super().__init__(num_inputs=1, num_outputs=1, num_states=1, name=name)
            self.x0 = np.array([0.0])

        def derivative(self, t, x, u):
            return -x + self.k * u[0] ** 3

        def output(self, t, x):
            return x

        def symbolic_derivative(self, t, x, u):
            return [-x[0] + self.k * u[0] ** 3]

        def symbolic_output(self, t, x, u):
            return [x[0]]

    assert_fusion_is_faithful(driven(Cubic(name="cubic")), scale=0.5)


def test_the_method_hook_beats_the_registry():
    """Which is how you correct a block you subclassed."""

    class WrongGain(Gain):
        def symbolic_output(self, t, x, u):
            return [u[0] * 0 + 42]

    sys = System()
    src = sys.add(Constant(1.0, name="c"))
    gain = sys.add(WrongGain(K=3.0, name="g"))
    sys.connect(src, 0, gain, 0)
    sys.compile()

    fused = sys.fuse()
    idx = sys.blocks_spec[gain].output_index[0]
    assert fused.output(0.0, np.zeros(0))[idx] == 42.0  # not 3.0


def test_the_wrong_number_of_expressions_is_caught():
    class TooMany(Gain):
        def symbolic_output(self, t, x, u):
            return [u[0], u[0]]

    sys = System()
    src = sys.add(Constant(1.0, name="c"))
    gain = sys.add(TooMany(K=3.0, name="g"))
    sys.connect(src, 0, gain, 0)
    sys.compile()

    with pytest.raises(FusionError, match="returned 2 expression"):
        sys.fuse()


# --------------------------------------------------------------------------
# using it
# --------------------------------------------------------------------------
def test_the_simulator_integrates_on_the_fused_form():
    sys, plant = control_loop()
    native = Simulator(sys, method="RK45", rtol=1e-10, atol=1e-12).run(0.0, 10.0)

    fused_sys, fused_plant = control_loop()
    fused_sys.fuse()
    fused_run = Simulator(fused_sys, method="RK45", rtol=1e-10, atol=1e-12).run(
        0.0, 10.0
    )

    a = native.y[sys.blocks_spec[plant].output_index[0], :]
    b = fused_run.y[fused_sys.blocks_spec[fused_plant].output_index[0], :]
    assert np.allclose(a, np.interp(native.t, fused_run.t, b), atol=1e-6)


def test_an_implicit_solver_takes_the_analytic_jacobian():
    """And then has no use for a sparsity pattern."""
    sys, _ = control_loop()
    sys.fuse()

    solver = ScipySolver(method="BDF")
    solver.prepare(sys, (0.0, 10.0))
    assert solver.jacobian is not None
    assert solver.jac_sparsity is None

    jac = solver.jacobian(2.0, np.array([0.3, -0.2, 0.5, 0.1]))
    assert jac.shape == (4, 4)


def test_an_explicit_solver_asks_for_neither():
    sys, _ = control_loop()
    sys.fuse()
    solver = ScipySolver(method="RK45")
    solver.prepare(sys, (0.0, 10.0))
    assert solver.jacobian is None
    assert solver.jac_sparsity is None


def test_recompiling_drops_a_stale_fusion():
    """The plan just changed; the old expressions describe the old
    diagram."""
    sys, _ = control_loop()
    sys.fuse()
    assert sys._fused is not None

    sys.compile()
    assert sys._fused is None


# ==============================================================================
# recording through the fused expressions
# ==============================================================================
def _fused_and_plain(build):
    plain, _ = build()
    fused_system, _ = build()
    fused = fused_system.fuse()
    return plain, fused_system, fused


def _lag_chain(n=8):
    from blocksim import Sine, TransferFunction

    sys = System()
    previous = sys.add(Sine(frequency=0.5, name="u"))
    for i in range(n):
        lag = sys.add(TransferFunction([1.0], [0.5, 1.0], name=f"lag{i}"))
        sys.connect(previous, 0, lag, 0)
        previous = lag
    return sys.compile(), previous


def _stepped():
    from blocksim import Step, TransferFunction

    sys = System()
    source = sys.add(Step(step_time=1.0, step_value=2.0, name="step"))
    plant = sys.add(TransferFunction([1.0], [1.0, 0.8, 1.0], name="plant"))
    sys.connect(source, 0, plant, 0)
    return sys.compile(), plant


def _algebraic_loop():
    from blocksim import Gain, Step, Sum, TransferFunction

    sys = System()
    source = sys.add(Step(step_time=0.5, step_value=1.0, name="u"))
    junction = sys.add(Sum(signs="+-", name="junction"))
    gain = sys.add(Gain(K=4.0, name="k"))
    plant = sys.add(TransferFunction([1.0], [1.0, 0.6, 1.0], name="plant"))
    sys.connect(source, 0, junction, 0)
    sys.connect(gain, 0, junction, 1)
    sys.connect(junction, 0, gain, 0)
    sys.connect(junction, 0, plant, 0)
    return sys.compile(), plant


def _zero_state():
    from blocksim import Gain, Sine

    sys = System()
    source = sys.add(Sine(frequency=1.0, name="u"))
    gain = sys.add(Gain(K=3.0, name="g"))
    sys.connect(source, 0, gain, 0)
    return sys.compile(), gain


@pytest.mark.parametrize(
    "build, span",
    [
        (_lag_chain, (0.0, 3.0)),
        (_stepped, (0.0, 4.0)),
        (_algebraic_loop, (0.0, 4.0)),
        (_zero_state, (0.0, 3.0)),
    ],
)
def test_the_fused_output_is_the_diagram_output(build, span):
    """A run used to integrate on the fused right-hand side and then
    record every stored sample through the ordinary per-block pass --
    paying the fused price for derivatives and the unfused price for
    output, of which there is more.

    Recording through `fused.output` is only sound if it is the same
    function. That includes ON a source discontinuity, where the fused
    form carries a Piecewise, and THROUGH an algebraic loop, where it
    carries the closed-form solution rather than a Newton iteration.
    """
    system, _ = build()
    fused = system.fuse()

    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        t = float(rng.uniform(*span))
        x = rng.normal(size=fused.n_states) if fused.n_states else np.zeros(0)
        worst = max(
            worst, float(np.max(np.abs(fused.output(t, x) - system.output(t, x))))
        )

    # and straddling the discontinuities the sources declare
    for t in (0.499999, 0.5, 0.500001, 0.999999, 1.0, 1.000001):
        x = rng.normal(size=fused.n_states) if fused.n_states else np.zeros(0)
        worst = max(
            worst, float(np.max(np.abs(fused.output(t, x) - system.output(t, x))))
        )

    assert worst < 1e-12, f"fused output differs from the diagram by {worst:.3g}"


def test_recording_falls_back_when_an_output_is_overridden():
    """`analysis.trim` and `linearize` pin a port on the SYSTEM. The
    fused expressions know nothing about that, so a run with an override
    in place has to record the ordinary way."""
    from blocksim.core import _fused_recorder

    system, last = _lag_chain(4)
    fused = system.fuse()

    # bound methods are built fresh on every attribute access, so these
    # compare by (__self__, __func__) rather than by identity
    assert _fused_recorder(system, fused) == fused.output
    assert _fused_recorder(system, None) == system.output

    system._output_override = {last: {0: 1.0}}
    assert _fused_recorder(system, fused) == system.output


def test_a_fused_run_records_what_the_unfused_one_does():
    """End to end, including `record=` selecting a single channel."""
    plain, last_plain = _lag_chain(8)
    plain_result = Simulator(plain).run(0.0, 2.0)

    fused_system, last_fused = _lag_chain(8)
    fused_system.fuse()
    fused_result = Simulator(fused_system).run(0.0, 2.0)

    assert np.array_equal(plain_result.t, fused_result.t)
    assert np.array_equal(
        np.asarray(plain_result[last_plain]), np.asarray(fused_result[last_fused])
    )

    selective, last_selective = _lag_chain(8)
    selective.fuse()
    narrow = Simulator(selective).run(0.0, 2.0, record=last_selective)
    assert np.array_equal(
        np.asarray(narrow[last_selective]).ravel(),
        np.asarray(fused_result[last_fused]).ravel(),
    )


# --------------------------------------------------------------------------
# clocked diagrams: the continuous subgraph between the holds
# --------------------------------------------------------------------------
# The models that gain most from fusion are the sampled-data ones -- a
# region is a millisecond long and the integrator evaluates the diagram
# eight times inside it -- and those were exactly the ones `fuse()` used
# to refuse. Inside a region a held value is a constant, so the
# continuous blocks between the clocked ones do have one fixed set of
# equations; the held values are compiled in as parameters and rebound
# at each boundary.


def sampled_loop(period=0.02, kp=2.0, ki=5.0):
    """Step -> error -> discrete PID -> second-order plant, closed."""
    from blocksim.discrete import DiscretePIDController

    s = System()
    ref = s.add(Step(step_time=0.05, step_value=1.0, name="ref"))
    err = s.add(Sum(signs="+-", name="err"))
    pid = s.add(DiscretePIDController(Kp=kp, Ki=ki, Kd=0.0, period=period, name="pid"))
    plant = s.add(TransferFunction([1.0], [1.0, 0.8, 1.0], name="plant"))
    s.connect(ref, 0, err, 0)
    s.connect(plant, 0, err, 1)
    s.connect(err, 0, pid, 0)
    s.connect(pid, 0, plant, 0)
    return s.compile(), plant


def test_the_held_block_becomes_a_free_parameter():
    system, _ = sampled_loop()
    fused = system.fuse()

    assert [b.name for b in fused.held_blocks] == ["pid"]
    assert fused.n_held == 1
    # the plant's dx/dt mentions the parameter, not the controller's maths
    symbols = set().union(*(e.free_symbols for e in fused.derivative_expr))
    assert fused.p[0] in symbols
    assert fused.x[0] in symbols


def test_the_fused_run_matches_the_unfused_one():
    """The load-bearing test: same model, so the trajectories agree to
    round-off and the integrator does the same amount of work."""
    plain, plant_a = sampled_loop()
    fused_system, plant_b = sampled_loop()
    fused_system.fuse()

    a = Simulator(plain).run(0.0, 3.0)
    b = Simulator(fused_system).run(0.0, 3.0)

    ya = np.atleast_2d(np.asarray(a[plant_a]))
    yb = np.atleast_2d(np.asarray(b[plant_b]))
    assert ya.shape == yb.shape
    assert np.max(np.abs(ya - yb)) < TOL
    assert a.stats.nfev == b.stats.nfev
    assert a.stats.regions == b.stats.regions


def test_fusing_removes_the_per_evaluation_output_pass():
    """What the fusion is FOR. The clocked blocks still go through the
    ordinary path once per tick -- that is where the sample is taken --
    but the integrator no longer walks the diagram at every stage."""
    plain, _ = sampled_loop()
    fused_system, _ = sampled_loop()
    fused_system.fuse()

    a = Simulator(plain).run(0.0, 3.0)
    b = Simulator(fused_system).run(0.0, 3.0)

    assert b.stats.output_passes < a.stats.output_passes / 5
    # one interpreted pass per tick, for the samplers, and no more
    assert b.stats.output_passes <= b.stats.regions + 5


def test_the_held_value_is_rebound_at_every_region():
    """A stale parameter would integrate the first sample forever, and
    the trajectory would still look plausible -- so this checks the
    value actually moves, region by region."""
    system, _ = sampled_loop()
    fused = system.fuse()
    system.initialize()

    seen = []
    for t in np.arange(0.0, 1.0, 0.02):
        system.update_blocks(fused.held_blocks[0].clock.blocks, t, system.initial())
        seen.append(float(fused.refresh_held(t)[0]))
    assert len(set(seen)) > 5, f"the held value never changed: {seen}"


def test_the_fused_output_reports_the_held_channel_too():
    """`fused.output` fills the whole global vector, the clocked block's
    own channel included, because the recorder uses it."""
    system, _ = sampled_loop()
    fused = system.fuse()
    system.initialize()
    system.update_blocks(fused.held_blocks[0].clock.blocks, 0.1, system.initial())
    fused.refresh_held(0.1)

    x = np.array([0.3, -0.2])
    assert np.allclose(fused.output(0.1, x), system.output(0.1, x))


def test_verify_agrees_on_a_clocked_diagram():
    system, _ = sampled_loop()
    fused = system.fuse()
    worst_dx, worst_y = fused.verify(samples=20)
    assert worst_dx < TOL
    assert worst_y < TOL


def test_the_jacobian_holds_the_parameter_fixed():
    """df/dx at fixed p is the right Jacobian inside a region, and the
    integrator never uses one across a boundary -- it restarts there."""
    system, _ = sampled_loop()
    fused = system.fuse()
    # d/dx of [p0 - 0.8 x0 - x1, x0] is independent of p0
    fused.held[0] = 0.0
    first = fused.jacobian(0.5, np.array([0.3, -0.2]))
    fused.held[0] = 17.0
    assert np.array_equal(first, fused.jacobian(0.5, np.array([0.3, -0.2])))
    assert np.allclose(first, [[-0.8, -1.0], [1.0, 0.0]])


def test_an_implicit_method_runs_on_the_fused_clocked_jacobian():
    plain, plant_a = sampled_loop()
    fused_system, plant_b = sampled_loop()
    fused_system.fuse()

    a = Simulator(plain, method="BDF").run(0.0, 2.0)
    b = Simulator(fused_system, method="BDF").run(0.0, 2.0)
    ya = np.atleast_2d(np.asarray(a[plant_a]))
    yb = np.atleast_2d(np.asarray(b[plant_b]))
    assert np.max(np.abs(ya - yb)) < 1e-6
    assert b.stats.njev > 0


def test_a_purely_discrete_diagram_still_fuses():
    """No continuous states at all: every output is a held parameter,
    and the zero-state simulate path has to rebind them too."""
    from blocksim.discrete import DiscreteTimeIntegrator

    def build():
        s = System()
        src = s.add(Constant(2.0, name="c"))
        acc = s.add(DiscreteTimeIntegrator(period=0.1, name="acc"))
        s.connect(src, 0, acc, 0)
        return s.compile(), acc

    plain, acc_a = build()
    fused_system, acc_b = build()
    fused = fused_system.fuse()
    assert fused.n_states == 0 and fused.n_held == 1

    a = Simulator(plain).run(0.0, 1.0, dt_max=0.01)
    b = Simulator(fused_system).run(0.0, 1.0, dt_max=0.01)
    ya = np.atleast_2d(np.asarray(a[acc_a]))
    yb = np.atleast_2d(np.asarray(b[acc_b]))
    assert np.max(np.abs(ya - yb)) < TOL
    assert ya.max() > 1.0, "the accumulator should have accumulated"


def test_a_clock_without_a_tick_action_is_not_a_cut():
    """`Step` keeps a clock only so the solver lands on its
    discontinuity. It changes no equations, so it is fused, not held --
    which is what it always was."""
    s = System()
    src = s.add(Step(step_time=0.5, step_value=1.0, name="ref"))
    plant = s.add(TransferFunction([1.0], [0.5, 1.0], name="plant"))
    s.connect(src, 0, plant, 0)
    s.compile()

    fused = s.fuse()
    assert fused.held_blocks == []
    assert fused.n_held == 0


def test_a_held_value_is_a_constant_inside_an_algebraic_loop():
    """The closed form of a loop is solved in the unknowns only; a held
    parameter sits on the right-hand side, like any other constant."""
    from blocksim.discrete import ZeroOrderHolder

    def build():
        s = System()
        src = s.add(Step(step_time=0.2, step_value=1.0, name="ref"))
        hold = s.add(ZeroOrderHolder(period=0.05, initial_value=[0.0], name="zoh"))
        junction = s.add(Sum(signs="+-", name="junction"))
        gain = s.add(Gain(K=3.0, name="k"))
        plant = s.add(TransferFunction([1.0], [1.0, 0.6, 1.0], name="plant"))
        s.connect(src, 0, hold, 0)
        s.connect(hold, 0, junction, 0)
        s.connect(gain, 0, junction, 1)
        s.connect(junction, 0, gain, 0)
        s.connect(junction, 0, plant, 0)
        return s.compile(), plant

    plain, plant_a = build()
    fused_system, plant_b = build()
    fused = fused_system.fuse()

    assert [b.name for b in fused.held_blocks] == ["zoh"]
    assert any(isinstance(step, AlgebraicGroup) for step in plain.eval_plan)

    a = Simulator(plain).run(0.0, 2.0)
    b = Simulator(fused_system).run(0.0, 2.0)
    ya = np.atleast_2d(np.asarray(a[plant_a]))
    yb = np.atleast_2d(np.asarray(b[plant_b]))
    assert np.max(np.abs(ya - yb)) < TOL
    # The integrator never iterates the loop any more: it was solved in
    # closed form, with the hold standing in as a constant. What is left
    # is one solve per tick, from the interpreted pass that takes the
    # sample -- and there is one of those per region, not per stage.
    assert b.stats.algebraic_solves <= b.stats.regions + 5
    assert b.stats.algebraic_solves < a.stats.algebraic_solves / 5


def test_a_second_run_rebinds_from_the_reinitialised_blocks():
    """A held parameter is mutable state on the fused system, so a
    re-run must not inherit the last value of the previous one."""
    system, plant = sampled_loop()
    system.fuse()
    simulator = Simulator(system)
    first = np.atleast_2d(np.asarray(simulator.run(0.0, 2.0)[plant]))
    second = np.atleast_2d(np.asarray(simulator.run(0.0, 2.0)[plant]))
    assert np.array_equal(first, second)


# ---- what is still refused, and why --------------------------------------
def test_a_clocked_block_with_continuous_states_is_refused():
    class Hybrid(Block):
        def __init__(self, clock, name=None):
            super().__init__(
                num_inputs=1,
                num_outputs=1,
                num_states=1,
                num_discrete=1,
                clock=clock,
                name=name,
            )
            self.x0 = np.zeros(1)
            self.xd = np.zeros(1)
            clock.bind(self)

        def derivative(self, t, x, u):
            return -x + u

        def update(self, t, u):
            self.xd = np.asarray(u, dtype=float)

        def output(self, t, x):
            return x

    s = System()
    src = s.add(Constant(1.0, name="c"))
    blk = s.add(Hybrid(PeriodicClock(period=0.1), name="hy"))
    s.connect(src, 0, blk, 0)
    s.compile()
    with pytest.raises(FusionError, match="continuous state"):
        s.fuse()


def test_a_clocked_block_that_reads_its_input_continuously_is_refused():
    """A held value has to be settled at the tick. A block that computes
    its output from the CURRENT input is not held across the region, it
    follows the plant -- and compiling it in as a constant would be a
    different model."""

    class Leaky(Block):
        def __init__(self, clock, name=None):
            super().__init__(
                num_inputs=1, num_outputs=1, num_discrete=1, clock=clock, name=name
            )
            self.xd = np.zeros(1)
            clock.bind(self)

        def update(self, t, u):
            self.xd = np.asarray(u, dtype=float)

        def output(self, t, u):
            return self.xd + 0.5 * np.asarray(u, dtype=float)

    s = System()
    src = s.add(Constant(1.0, name="c"))
    blk = s.add(Leaky(PeriodicClock(period=0.1), name="leaky"))
    s.connect(src, 0, blk, 0)
    s.compile()
    with pytest.raises(FusionError, match="reads its inputs"):
        s.fuse()


def test_an_interpolating_hold_is_refused_because_it_is_not_constant():
    """Nothing in the type system separates a zero-order hold from a
    first-order one, so the constancy is probed rather than assumed."""

    class FirstOrderHold(Block):
        def __init__(self, clock, name=None):
            super().__init__(
                num_inputs=1, num_outputs=1, num_discrete=2, clock=clock, name=name
            )
            self.xd = np.array([0.0, 1.0])  # value, slope
            self.t_tick = 0.0
            clock.bind(self)

        def update(self, t, u):
            self.t_tick = t
            self.xd = np.array([float(np.ravel(u)[0]), 1.0])

        def output(self, t):
            return np.array([self.xd[0] + self.xd[1] * (t - self.t_tick)])

    s = System()
    src = s.add(Constant(1.0, name="c"))
    blk = s.add(FirstOrderHold(PeriodicClock(period=0.1), name="foh"))
    s.connect(src, 0, blk, 0)
    s.compile()
    with pytest.raises(FusionError, match="changes with time between ticks"):
        s.fuse()


def test_a_tick_handler_is_still_refused():
    """A handler can change anything about the model at a tick,
    including a coefficient that was compiled in."""
    from blocksim.core import DynamicClock, ListClock
    from blocksim.discrete import DiscreteTimeIntegrator

    def diagram(clock):
        s = System()
        src = s.add(Constant(1.0, name="c"))
        acc = s.add(DiscreteTimeIntegrator(clock=clock, name="acc"))
        s.connect(src, 0, acc, 0)
        s.compile()
        return s

    listed = ListClock(times=[0.1, 0.2], name="lc")
    listed.at(0.1, lambda t: None)
    with pytest.raises(FusionError, match="tick handlers"):
        diagram(listed).fuse()

    # a DynamicClock keeps ONE handler under a different name, and
    # missing it would have let arbitrary code run inside a fused run
    dynamic = DynamicClock(first_tick=0.1, handler=lambda t: None, name="dc")
    with pytest.raises(FusionError, match="tick handlers"):
        diagram(dynamic).fuse()


# --------------------------------------------------------------------------
# what the expressions are compiled against
# --------------------------------------------------------------------------
# sympy's NumPy printer generates ARRAY code, and every branch it emits
# builds intermediate arrays and runs a ufunc to pick one float out of
# them: 15-21 us for a `Heaviside` or a `Piecewise` against 0.8 us for
# plain arithmetic. A fused right-hand side is a few microseconds all
# told, so one `Step`, `Saturation` or `DeadZone` used to cost more than
# every other block in the diagram put together.
#
# blocksim never evaluates these on arrays -- `lambdify` unpacks the
# state vector into scalars before the expression runs -- so the
# branches are printed as ordinary Python conditionals instead.


def source_of(fn):
    import inspect

    return inspect.getsource(fn)


def test_a_step_does_not_compile_to_numpy_select():
    """`Step` writes itself down with `Heaviside`, which the NumPy
    printer expands into `select([...], [...], default=nan)`."""
    s = System()
    src = s.add(Step(step_time=0.5, step_value=2.0, name="u"))
    plant = s.add(TransferFunction([1.0], [0.5, 1.0], name="plant"))
    s.connect(src, 0, plant, 0)
    s.compile()
    fused = s.fuse()

    text = source_of(fused._derivative)
    assert "select" not in text, f"the branch was expanded:\n{text}"
    assert " if " in text and " else " in text, f"expected a conditional:\n{text}"


def test_a_saturation_does_not_compile_to_an_array_reduction():
    """`Saturation` writes itself as Min(Max(u, lo), hi), which the
    NumPy printer emits as `amin`/`amax` -- reductions over a list it
    has to build first."""
    s = System()
    src = s.add(Sine(frequency=1.0, name="u"))
    sat = s.add(Saturation(limit_min=-0.5, limit_max=0.5, name="sat"))
    plant = s.add(TransferFunction([1.0], [0.5, 1.0], name="plant"))
    s.connect(src, 0, sat, 0)
    s.connect(sat, 0, plant, 0)
    s.compile()
    fused = s.fuse()

    text = source_of(fused._derivative)
    assert "amin" not in text and "amax" not in text, text
    assert "min(" in text or "max(" in text, text


def test_a_deadzone_does_not_compile_to_numpy_select():
    s = System()
    src = s.add(Sine(frequency=1.0, name="u"))
    dz = s.add(DeadZone(limit_min=-0.2, limit_max=0.2, name="dz"))
    plant = s.add(TransferFunction([1.0], [0.5, 1.0], name="plant"))
    s.connect(src, 0, dz, 0)
    s.connect(dz, 0, plant, 0)
    s.compile()
    fused = s.fuse()

    text = source_of(fused._derivative)
    assert "select" not in text, f"the branch was expanded:\n{text}"


def test_a_comparison_is_not_a_ufunc_call():
    """`numpy.less(a, b)` to decide a branch costs as much as the branch
    saved -- the conditional has to be printed with a plain `<` too."""
    s = System()
    src = s.add(Step(step_time=0.5, step_value=2.0, name="u"))
    plant = s.add(TransferFunction([1.0], [0.5, 1.0], name="plant"))
    s.connect(src, 0, plant, 0)
    s.compile()
    fused = s.fuse()
    assert "less(" not in source_of(fused._derivative)


@pytest.mark.parametrize(
    "make_block",
    [
        lambda: Saturation(limit_min=-0.6, limit_max=0.6, name="nl"),
        lambda: DeadZone(limit_min=-0.3, limit_max=0.3, name="nl"),
        lambda: Sign(name="nl"),
        lambda: Abs(name="nl"),
    ],
)
def test_a_branching_block_fuses_to_the_same_values(make_block):
    """The whole point of the fast printing is that it changes nothing
    but the cost, so every branch is checked on both sides of itself."""
    s = System()
    src = s.add(Sine(frequency=0.8, amplitude=2.0, name="u"))
    nl = s.add(make_block())
    plant = s.add(TransferFunction([1.0], [0.5, 1.0], name="plant"))
    s.connect(src, 0, nl, 0)
    s.connect(nl, 0, plant, 0)
    s.compile()
    fused = s.fuse()

    for t in np.linspace(0.0, 2.0, 41):
        for x in (-2.0, -0.6, -0.3, 0.0, 0.3, 0.6, 2.0):
            state = np.array([x])
            assert np.allclose(fused.output(t, state), s.output(t, state)), (t, x)
            assert np.allclose(fused.derivative(t, state), s.derivative(t, state))


def test_the_step_still_steps_where_it_should():
    """The discontinuity included -- `Heaviside(0, 1)` is 1, which is
    what makes the step land on its own edge."""
    s = System()
    src = s.add(Step(step_time=0.5, step_value=2.0, initial_value=-1.0, name="u"))
    plant = s.add(TransferFunction([1.0], [0.5, 1.0], name="plant"))
    s.connect(src, 0, plant, 0)
    s.compile()
    fused = s.fuse()

    x = np.array([0.25])
    for t in (0.0, 0.4999, 0.5, 0.5001, 2.0):
        assert np.allclose(fused.output(t, x), s.output(t, x)), f"at t={t}"
        assert np.allclose(fused.derivative(t, x), s.derivative(t, x)), f"at t={t}"


def test_min_and_max_compare_rather_than_reduce():
    """`min` inside a lambdified function resolves to `numpy.min`, a
    reduction over ONE array -- handed two scalars it raises. These are
    the two-argument comparisons the expression means."""
    from blocksim.fusion import _max, _min

    assert _min(3.0, 1.0, 2.0) == 1.0
    assert _max(3.0, 1.0, 2.0) == 3.0
    assert np.array_equal(
        _min(np.array([1.0, 5.0]), np.array([3.0, 2.0])), np.array([1.0, 2.0])
    )
    assert np.array_equal(
        _max(np.array([1.0, 5.0]), np.array([3.0, 2.0])), np.array([3.0, 5.0])
    )


def switching_plant():
    """A sign nonlinearity in the feedback path, over a state."""
    s = System()
    src = s.add(Sine(frequency=1.0, name="u"))
    junction = s.add(Sum(signs="+-", name="e"))
    sign = s.add(Sign(name="sgn"))
    plant = s.add(TransferFunction([1.0], [1.0, 0.5, 1.0], name="plant"))
    s.connect(src, 0, junction, 0)
    s.connect(plant, 0, junction, 1)
    s.connect(junction, 0, sign, 0)
    s.connect(sign, 0, plant, 0)
    return s.compile(), plant


def test_a_differentiated_switch_evaluates_instead_of_raising():
    """Differentiating `sign(u)` gives `DiracDelta(u)`, and nothing in
    numpy is called that: the compiled Jacobian raised `NameError` the
    first time it was called. RK45 never calls it, so this only showed
    up on the implicit methods.
    """
    system, _ = switching_plant()
    fused = system.fuse()

    jac = fused.jacobian(0.3, np.array([0.2, -0.1]))
    assert jac.shape == (2, 2)
    assert np.all(np.isfinite(jac))


def test_the_switch_contributes_nothing_to_the_jacobian():
    """Zero is the derivative almost everywhere, and it is what a
    finite-difference Jacobian reports anywhere but exactly on the
    crossing -- so the two have to agree there."""
    system, _ = switching_plant()
    fused = system.fuse()

    t, x = 0.3, np.array([0.4, -0.1])  # away from the switch
    analytic = fused.jacobian(t, x)
    step = 1e-6
    numeric = np.zeros_like(analytic)
    for j in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[j] += step
        xm[j] -= step
        numeric[:, j] = (fused.derivative(t, xp) - fused.derivative(t, xm)) / (2 * step)
    assert np.max(np.abs(analytic - numeric)) < 1e-6


def test_an_implicit_method_runs_through_a_switch():
    """The whole point: BDF asks for the Jacobian, and used to get an
    exception instead of one."""
    plain, probe_a = switching_plant()
    other, probe_b = switching_plant()
    other.fuse()

    a = Simulator(plain, method="BDF").run(0.0, 2.0)
    b = Simulator(other, method="BDF").run(0.0, 2.0)
    assert b.stats.njev > 0, "BDF did not form a Jacobian"

    # The fused run has the EXACT Jacobian and the unfused one a
    # finite-differenced estimate, so BDF makes different step choices
    # and the two land on different grids. Compare the trajectories, not
    # the sample arrays.
    ya = np.atleast_2d(np.asarray(a[probe_a]))[0]
    yb = np.atleast_2d(np.asarray(b[probe_b]))[0]
    grid = np.linspace(0.2, 2.0, 50)
    assert np.max(np.abs(np.interp(grid, a.t, ya) - np.interp(grid, b.t, yb))) < 1e-3


def test_the_dirac_delta_stub_keeps_its_shape():
    from blocksim.fusion import _dirac_delta

    assert _dirac_delta(0.5) == 0.0
    assert _dirac_delta(0.0) == 0.0
    assert np.array_equal(_dirac_delta(np.array([1.0, 0.0, -1.0])), np.zeros(3))
