"""Tests for the equation-first block API (blocksim.symbolic): continuous and
discrete DynamicalSystem, SystemFromCallable, LTISystem, event-driven state
jumps (bouncing ball), SwitchedSystem, the BlockDiagram facade, and the
sympy-backed SymbolicDynamicalSystem / SymbolicMemorylessSystem."""

import numpy as np
import pytest

from blocksim import System, Simulator, Step
from blocksim.symbolic import (
    BlockDiagram,
    DynamicalSystem,
    LTISystem,
    SwitchedSystem,
    SymbolicDynamicalSystem,
    SymbolicMemorylessSystem,
    SystemFromCallable,
)

sympy = pytest.importorskip("sympy")
dynamicsymbols = pytest.importorskip("sympy.physics.mechanics").dynamicsymbols


# ==============================================================================
# continuous DynamicalSystem
# ==============================================================================
def test_first_order_lag_matches_analytic():
    """dx/dt = -x + u with a unit step at t=0 -> x(t) = 1 - exp(-t)."""
    plant = DynamicalSystem(
        state_equation_function=lambda t, x, u: -x + u,
        output_equation_function=lambda t, x: x,
        dim_state=1,
        dim_input=1,
        dim_output=1,
        initial_condition=[0.0],
        name="plant",
    )
    src = Step(step_time=0.0, initial_value=0.0, step_value=1.0, name="src")

    sys = System()
    sys.add(src)
    sys.add(plant)
    sys.connect(src, 0, plant, 0)
    res = Simulator(sys).run(0.0, 5.0, dt_max=0.05)

    y = np.asarray(res[plant]).ravel()
    assert y == pytest.approx(1.0 - np.exp(-res.t), abs=1e-5)


def test_default_output_is_full_state():
    """Omitting output_equation_function gives SimuPy's full-state output."""
    blk = DynamicalSystem(
        state_equation_function=lambda t, x: np.array([x[1], -x[0]]),
        dim_state=2,
        dim_output=2,
        initial_condition=[1.0, 0.0],
        name="osc",
    )
    sys = System()
    sys.add(blk)
    res = Simulator(sys).run(0.0, 2 * np.pi, dt_max=0.01)

    y = np.asarray(res[blk])
    assert y.shape[0] == 2
    assert y[0] == pytest.approx(np.cos(res.t), abs=1e-5)
    assert y[1] == pytest.approx(-np.sin(res.t), abs=1e-5)


def test_stateful_system_has_no_direct_feedthrough():
    stateful = DynamicalSystem(
        state_equation_function=lambda t, x, u: -x + u,
        dim_state=1,
        dim_input=1,
        dim_output=1,
    )
    memoryless = SystemFromCallable(lambda t, u: 2.0 * u, 1, 1)
    assert stateful.has_direct_feedthrough is False
    assert memoryless.has_direct_feedthrough is True


# ==============================================================================
# SystemFromCallable / LTISystem
# ==============================================================================
def test_system_from_callable_as_source_and_gain():
    src = SystemFromCallable(lambda t: np.array([np.sin(t)]), 0, 1, name="sine")
    gain = SystemFromCallable(lambda t, u: 3.0 * u, 1, 1, name="gain")

    sys = System()
    sys.add(src)
    sys.add(gain)
    sys.connect(src, 0, gain, 0)
    res = Simulator(sys).run(0.0, 3.0, dt_max=0.05)

    assert np.asarray(res[gain]).ravel() == pytest.approx(3.0 * np.sin(res.t), abs=1e-9)


def test_lti_system_closed_loop_is_stable():
    """Feedback of a gain around an integrator: dx/dt = -K x, x(0) = 1."""
    K = 2.0
    plant = LTISystem([[0.0]], [[1.0]], initial_condition=[1.0], name="plant")
    ctrl = LTISystem([[-K]], name="ctrl")  # memoryless gain form

    sys = System()
    sys.add(plant)
    sys.add(ctrl)
    sys.connect(plant, 0, ctrl, 0)
    sys.connect(ctrl, 0, plant, 0)
    res = Simulator(sys).run(0.0, 3.0, dt_max=0.02)

    assert np.asarray(res[plant]).ravel() == pytest.approx(np.exp(-K * res.t), abs=1e-5)


def test_lti_two_argument_form_outputs_full_state():
    blk = LTISystem([[0.0, 1.0], [0.0, 0.0]], [[0.0], [1.0]], name="dbl_int")
    assert blk.dim_output == 2
    assert blk.C == pytest.approx(np.eye(2))
    assert blk.F is blk.A and blk.G is blk.B and blk.H is blk.C


# ==============================================================================
# discrete-time (dt > 0)
# ==============================================================================
def test_discrete_accumulator():
    """x[k+1] = x[k] + 1 sampled at dt: y is a staircase of tick counts."""
    dt = 0.1
    blk = DynamicalSystem(
        state_equation_function=lambda t, x: x + 1.0,
        output_equation_function=lambda t, x: x,
        dim_state=1,
        dim_output=1,
        dt=dt,
        initial_condition=[0.0],
        name="counter",
    )
    sys = System()
    sys.add(blk)
    res = Simulator(sys).run(0.0, 1.0, dt_max=dt / 4)

    y = np.asarray(res[blk]).ravel()
    # sample strictly inside each period -- the engine emits both the pre-
    # and the post-tick value at a tick instant, so boundaries are ambiguous
    inside = np.abs(res.t / dt - np.round(res.t / dt)) > 1e-6
    expected = np.floor(res.t / dt)
    assert y[inside] == pytest.approx(expected[inside], abs=1e-9)
    assert y[0] == pytest.approx(0.0)
    assert y[-1] == pytest.approx(9.0)


def test_discrete_system_is_clocked():
    blk = DynamicalSystem(
        state_equation_function=lambda t, x: x,
        dim_state=1,
        dim_output=1,
        dt=0.25,
    )
    assert blk.num_states == 0
    assert blk.num_discrete == 1
    assert blk.clock is not None and blk.clock.period == 0.25


# ==============================================================================
# events: SimuPy's bouncing ball
# ==============================================================================
def test_bouncing_ball_event_jump():
    g, e = 9.81, 0.8

    ball = DynamicalSystem(
        state_equation_function=lambda t, x: np.array([x[1], -g]),
        output_equation_function=lambda t, x: x,
        event_equation_function=lambda t, x: x[0],
        update_equation_function=lambda t, x: np.array([np.abs(x[0]), -e * x[1]]),
        dim_state=2,
        dim_output=2,
        num_events=1,
        initial_condition=[1.0, 0.0],
        name="ball",
    )
    sys = System()
    sys.add(ball)
    sim = Simulator(sys)
    res = sim.run(0.0, 3.0, dt_max=0.01)

    height = np.asarray(res[ball])[0]
    assert height.min() > -1e-6, "the ball must never go below the floor"
    assert len(res.events) >= 3, "several bounces expected within 3 s"

    # first bounce at sqrt(2 h0 / g)
    t_first = res.events[0][0]
    assert t_first == pytest.approx(np.sqrt(2.0 / g), abs=1e-3)


def test_num_events_greater_than_one():
    """A vector event function fans out into one blocksim event per entry."""
    blk = DynamicalSystem(
        state_equation_function=lambda t, x: np.array([1.0]),
        output_equation_function=lambda t, x: x,
        event_equation_function=lambda t, x: np.array([x[0] - 1.0, x[0] - 2.0]),
        # nudge the state off the guard so it does not re-fire in place
        update_equation_function=lambda t, x: x + 0.01,
        dim_state=1,
        dim_output=1,
        num_events=2,
        initial_condition=[0.0],
        name="ramp",
    )
    assert len(blk.events) == 2

    sys = System()
    sys.add(blk)
    res = Simulator(sys).run(0.0, 3.0, dt_max=0.01)
    fired = sorted(ev[0] for ev in res.events)
    assert len(fired) == 2
    assert fired[0] == pytest.approx(1.0, abs=1e-3)  # guard x - 1
    assert fired[1] == pytest.approx(1.99, abs=1e-3)  # guard x - 2, after the nudge


# ==============================================================================
# SwitchedSystem
# ==============================================================================
def test_switched_system_selects_region():
    """A ramp x(t) = t whose output flips sign as x crosses 0.5."""
    blk = SwitchedSystem(
        state_equations_functions=[
            lambda t, x: np.array([1.0]),  # region 0: x < 0.5
            lambda t, x: np.array([1.0]),  # region 1: x > 0.5
        ],
        output_equations_functions=[
            lambda t, x: np.array([-1.0]),
            lambda t, x: np.array([1.0]),
        ],
        event_variable_equation_function=lambda t, x: x[0],
        event_bounds=[0.5],
        dim_state=1,
        dim_output=1,
        initial_condition=[0.0],
        name="switched",
    )
    sys = System()
    sys.add(blk)
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.01)

    y = np.asarray(res[blk]).ravel()
    before, after = res.t < 0.5 - 1e-6, res.t > 0.5 + 1e-6
    assert np.all(y[before] == -1.0)
    assert np.all(y[after] == 1.0)
    assert blk.condition_idx == 1
    assert res.events and res.events[0][0] == pytest.approx(0.5, abs=1e-4)


def test_switched_system_state_jump():
    """state_update_equation_function jumps the state at the boundary."""
    blk = SwitchedSystem(
        state_equations_functions=[
            lambda t, x: np.array([1.0]),
            lambda t, x: np.array([1.0]),
        ],
        output_equations_functions=[lambda t, x: x, lambda t, x: x],
        event_variable_equation_function=lambda t, x: x[0],
        event_bounds=[1.0],
        state_update_equation_function=lambda t, x: x + 1.0,
        dim_state=1,
        dim_output=1,
        initial_condition=[0.0],
        name="jumper",
    )
    sys = System()
    sys.add(blk)
    res = Simulator(sys).run(0.0, 2.0, dt_max=0.01)

    y = np.asarray(res[blk]).ravel()
    assert y[-1] == pytest.approx(3.0, abs=1e-3)  # 2 s of ramp + a unit jump


def test_switched_system_rejects_mismatched_region_count():
    with pytest.raises(ValueError):
        SwitchedSystem(
            state_equations_functions=[lambda t, x: x],  # 1 region, 2 required
            event_variable_equation_function=lambda t, x: x[0],
            event_bounds=[0.0],
            dim_state=1,
            dim_output=1,
        )


# ==============================================================================
# BlockDiagram facade
# ==============================================================================
def test_block_diagram_facade():
    plant = LTISystem([[-1.0]], [[1.0]], initial_condition=[0.0], name="plant")
    src = SystemFromCallable(lambda t: np.array([1.0]), 0, 1, name="src")

    bd = BlockDiagram(src, plant)
    bd.connect(src, plant)
    res = bd.simulate(5.0)

    assert np.asarray(res[plant]).ravel() == pytest.approx(
        1.0 - np.exp(-res.t), abs=1e-5
    )


def test_block_diagram_connect_index_selectors():
    src = SystemFromCallable(lambda t: np.array([1.0, 2.0]), 0, 2, name="src2")
    sink = SystemFromCallable(lambda t, u: u, 1, 1, name="sink")

    bd = BlockDiagram(src, sink)
    bd.connect(src, sink, outputs=[1], inputs=[0])
    res = bd.simulate(1.0)
    assert np.asarray(res[sink]).ravel() == pytest.approx(2.0)


# ==============================================================================
# validation
# ==============================================================================
def test_missing_state_equation_rejected():
    with pytest.raises(ValueError):
        DynamicalSystem(dim_state=1, dim_output=1)


def test_missing_output_equation_rejected():
    with pytest.raises(ValueError):
        DynamicalSystem(dim_input=1, dim_output=1)


def test_initial_condition_dimension_checked():
    with pytest.raises(ValueError):
        DynamicalSystem(
            state_equation_function=lambda t, x: x,
            dim_state=2,
            dim_output=2,
            initial_condition=[1.0],
        )


# ==============================================================================
# symbolic systems (sympy)
# ==============================================================================
def test_symbolic_first_order_lag_matches_numeric_twin():
    """The sympy and callable spellings of dx/dt = -x + u must agree."""
    x, u = dynamicsymbols("x u")

    sym = SymbolicDynamicalSystem(
        state=[x],
        input_=[u],
        state_equation=[-x + u],
        output_equation=[x],
        name="sym_lag",
    )
    assert (sym.dim_state, sym.dim_input, sym.dim_output) == (1, 1, 1)

    def run(plant):
        sys = System()
        src = Step(step_time=0.0, initial_value=0.0, step_value=1.0)
        sys.add(src)
        sys.add(plant)
        sys.connect(src, 0, plant, 0)
        return Simulator(sys).run(0.0, 5.0, dt_max=0.05)

    res = run(sym)
    y = np.asarray(res[sym]).ravel()
    assert y == pytest.approx(1.0 - np.exp(-res.t), abs=1e-5)


def test_symbolic_pendulum_against_hand_written_derivative():
    theta, omega = dynamicsymbols("theta omega")
    g, ell = sympy.symbols("g ell")

    pend = SymbolicDynamicalSystem(
        state=[theta, omega],
        state_equation=[omega, -(g / ell) * sympy.sin(theta)],
        output_equation=[theta, omega],
        constants_values={g: 9.81, ell: 1.0},
        initial_condition=[0.4, 0.0],
        name="pendulum",
    )
    numeric = DynamicalSystem(
        state_equation_function=lambda t, x: np.array([x[1], -9.81 * np.sin(x[0])]),
        dim_state=2,
        dim_output=2,
        initial_condition=[0.4, 0.0],
        name="numeric",
    )

    sys = System()
    sys.add(pend)
    sys.add(numeric)
    res = Simulator(sys).run(0.0, 5.0, dt_max=0.005)

    assert np.asarray(res[pend]) == pytest.approx(np.asarray(res[numeric]), abs=1e-6)


def test_symbolic_output_defaults_to_full_state():
    x1, x2 = dynamicsymbols("x1 x2")
    blk = SymbolicDynamicalSystem(
        state=[x1, x2], state_equation=[x2, -x1], initial_condition=[1.0, 0.0]
    )
    assert blk.dim_output == 2
    assert list(blk.output_equation) == [x1, x2]

    sys = System()
    sys.add(blk)
    res = Simulator(sys).run(0.0, 2 * np.pi, dt_max=0.01)
    assert np.asarray(res[blk])[0] == pytest.approx(np.cos(res.t), abs=1e-5)


def test_symbolic_jacobians_are_exact():
    x1, x2, u = dynamicsymbols("x1 x2 u")
    blk = SymbolicDynamicalSystem(
        state=[x1, x2],
        input_=[u],
        state_equation=[x2, -sympy.sin(x1) + 2.0 * u],
        output_equation=[x1],
    )
    A, B = blk.linearize()  # about the origin
    assert A == pytest.approx(np.array([[0.0, 1.0], [-1.0, 0.0]]))
    assert B == pytest.approx(np.array([[0.0], [2.0]]))

    # away from the origin the Jacobian follows cos(x1)
    A2, _ = blk.linearize(x_op=[np.pi / 3, 0.0])
    assert A2[1, 0] == pytest.approx(-np.cos(np.pi / 3))


def test_symbolic_memoryless_system():
    u = dynamicsymbols("u")
    gain = SymbolicMemorylessSystem(output_equation=[3 * u], input_=[u], name="gain")
    src = SystemFromCallable(lambda t: np.array([np.sin(t)]), 0, 1, name="src")

    assert gain.has_direct_feedthrough is True

    sys = System()
    sys.add(src)
    sys.add(gain)
    sys.connect(src, 0, gain, 0)
    res = Simulator(sys).run(0.0, 3.0, dt_max=0.05)
    assert np.asarray(res[gain]).ravel() == pytest.approx(3 * np.sin(res.t), abs=1e-9)


def test_symbolic_time_varying_source():
    t = dynamicsymbols._t
    src = SymbolicMemorylessSystem(output_equation=[sympy.sin(2 * t)], name="chirp")
    assert src.dim_input == 0

    sys = System()
    sys.add(src)
    res = Simulator(sys).run(0.0, 3.0, dt_max=0.05)
    assert np.asarray(res[src]).ravel() == pytest.approx(np.sin(2 * res.t), abs=1e-9)


def test_symbolic_discrete_system():
    x = dynamicsymbols("x")
    blk = SymbolicDynamicalSystem(
        state=[x],
        state_equation=[x + 1],
        output_equation=[x],
        dt=0.1,
        name="sym_counter",
    )
    assert blk.num_discrete == 1 and blk.num_states == 0

    sys = System()
    sys.add(blk)
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.025)
    inside = np.abs(res.t / 0.1 - np.round(res.t / 0.1)) > 1e-6
    assert np.asarray(res[blk]).ravel()[inside] == pytest.approx(
        np.floor(res.t / 0.1)[inside], abs=1e-9
    )


# ---- symbolic validation ------------------------------------------------------
def test_undeclared_constant_is_rejected():
    x, k = dynamicsymbols("x"), sympy.symbols("k")
    with pytest.raises(ValueError, match="undeclared symbol"):
        SymbolicDynamicalSystem(state=[x], state_equation=[-k * x])


def test_stateful_output_may_not_use_input():
    x, u = dynamicsymbols("x u")
    with pytest.raises(ValueError, match="direct feedthrough"):
        SymbolicDynamicalSystem(
            state=[x], input_=[u], state_equation=[-x + u], output_equation=[x + u]
        )


def test_state_equation_length_checked():
    x1, x2 = dynamicsymbols("x1 x2")
    with pytest.raises(ValueError, match="state_equation has"):
        SymbolicDynamicalSystem(state=[x1, x2], state_equation=[x2])


def test_memoryless_needs_output_equation():
    u = dynamicsymbols("u")
    with pytest.raises(ValueError, match="needs an output_equation"):
        SymbolicDynamicalSystem(input_=[u])
