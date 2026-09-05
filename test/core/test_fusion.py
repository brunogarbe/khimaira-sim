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

from khimsim import (
    Abs,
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
from khimsim.fusion import FusedSystem, FusionError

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
# what it refuses, and why
# --------------------------------------------------------------------------
def test_an_algebraic_loop_cannot_be_substituted():
    sys = System()
    src = sys.add(Constant(1.0, name="c"))
    err = sys.add(Sum(signs="+-", name="e"))
    gain = sys.add(Gain(K=2.0, name="G"))
    sys.connect(src, 0, err, 0)
    sys.connect(gain, 0, err, 1)
    sys.connect(err, 0, gain, 0)
    sys.compile()

    with pytest.raises(FusionError, match="algebraic loop"):
        sys.fuse()


def test_a_discrete_state_is_refused():
    sys = System()
    clock = PeriodicClock(period=0.1)
    src = sys.add(Constant(1.0, name="c"))
    delay = sys.add(Delay(clock=clock, name="d"))
    sys.connect(src, 0, delay, 0)
    sys.compile()

    with pytest.raises(FusionError, match="discrete state"):
        sys.fuse()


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
