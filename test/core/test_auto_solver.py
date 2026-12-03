"""
`method="auto"`: picking an explicit or implicit integrator from the
model rather than from the user's guess.

The rule under test is span-relative. A model is stiff over an interval
when it holds a mode far faster than the interval itself -- one that has
long since died, but whose time constant an explicit method is stuck
with for the whole run. Oscillation does not count: a lightly damped
mode has to be resolved for accuracy either way.
"""

import numpy as np
import pytest

from blocksim import (
    Block,
    Constant,
    Gain,
    Integrator,
    ScipySolver,
    SecondOrderIntegrator,
    Simulator,
    Step,
    Sum,
    System,
    TransferFunction,
)


def first_order_lag(tau):
    """A single pole at -1/tau."""
    sys = System()
    src = sys.add(Constant(1.0, name="c"))
    err = sys.add(Sum(signs="+-", name="e"))
    gain = sys.add(Gain(K=1.0 / tau, name="k"))
    integ = sys.add(Integrator(name="x"))
    sys.connect(src, 0, err, 0)
    sys.connect(integ, 0, err, 1)
    sys.connect(err, 0, gain, 0)
    sys.connect(gain, 0, integ, 0)
    return sys.compile()


class VanDerPol(Block):
    def __init__(self, mu, name=None):
        self.mu = mu
        super().__init__(num_inputs=0, num_outputs=2, num_states=2, name=name)
        self.x0 = np.array([2.0, 0.0])

    def derivative(self, t, x):
        return np.array([x[1], self.mu * (1.0 - x[0] ** 2) * x[1] - x[0]])

    def output(self, t, x):
        return x


def van_der_pol(mu):
    sys = System()
    sys.add(VanDerPol(mu, name="vdp"))
    return sys.compile()


def chosen(system, t_span):
    return ScipySolver(method="auto").choose_method(system, t_span)[0]


# --------------------------------------------------------------------------
# the decision
# --------------------------------------------------------------------------
def test_a_fast_mode_over_a_long_span_is_stiff():
    assert chosen(first_order_lag(1e-4), (0.0, 10.0)) == "BDF"


def test_the_same_model_over_a_short_span_is_not():
    """Stiffness is a property of the model AND the interval. Over one
    time constant there is nothing to skip past."""
    assert chosen(first_order_lag(1e-4), (0.0, 1e-3)) == "RK45"


def test_ordinary_dynamics_stay_explicit():
    assert chosen(first_order_lag(0.3), (0.0, 5.0)) == "RK45"


def test_fast_oscillation_is_not_stiffness():
    """omega = 100 undamped: |lambda| is large but Re(lambda) is zero,
    and an explicit method is the right tool."""
    sys = System()
    osc = sys.add(SecondOrderIntegrator(name="osc"))
    gain = sys.add(Gain(K=-1e4, name="k"))
    sys.connect(osc, 0, gain, 0)
    sys.connect(gain, 0, osc, 0)
    osc.x0 = np.array([1.0, 0.0])
    sys.compile()
    assert chosen(sys, (0.0, 10.0)) == "RK45"


def test_van_der_pol_crosses_over_with_mu():
    assert chosen(van_der_pol(1.0), (0.0, 20.0)) == "RK45"
    assert chosen(van_der_pol(1000.0), (0.0, 3000.0)) == "BDF"


def test_stiff_relaxation_between_two_time_scales():
    """A 200 rad/s actuator driving a 1 rad/s airframe over 20 s."""
    sys = System()
    cmd = sys.add(Step(step_time=1.0, step_value=1.0, name="cmd"))
    act = sys.add(TransferFunction([200.0], [1.0, 200.0], name="actuator"))
    airframe = sys.add(TransferFunction([1.0], [1.0, 0.8, 1.0], name="airframe"))
    sys.connect(cmd, 0, act, 0)
    sys.connect(act, 0, airframe, 0)
    sys.compile()
    assert chosen(sys, (0.0, 20.0)) == "BDF"


# --------------------------------------------------------------------------
# degenerate inputs
# --------------------------------------------------------------------------
def test_no_states_no_probe():
    sys = System()
    src = sys.add(Constant(1.0, name="c"))
    gain = sys.add(Gain(K=2.0, name="g"))
    sys.connect(src, 0, gain, 0)
    sys.compile()
    method, reason = ScipySolver(method="auto").choose_method(sys, (0.0, 1.0))
    assert method == "RK45"
    assert "no continuous states" in reason


@pytest.mark.parametrize("span", [None, (0.0, 0.0), (0.0, np.inf)])
def test_unusable_span_falls_back_to_explicit(span):
    assert chosen(first_order_lag(1e-4), span) == "RK45"


def test_big_models_skip_the_probe_and_go_implicit():
    """Above the probe limit a dense Jacobian plus an eigendecomposition
    costs more than it saves, and a model that large is usually stiff."""
    solver = ScipySolver(method="auto")
    solver.AUTO_PROBE_LIMIT = 1  # the lag has 1 state, so 1 is not over it
    assert solver.choose_method(first_order_lag(0.3), (0.0, 5.0))[0] == "RK45"

    solver.AUTO_PROBE_LIMIT = 0
    method, reason = solver.choose_method(first_order_lag(0.3), (0.0, 5.0))
    assert method == "BDF"
    assert "probe limit" in reason


# --------------------------------------------------------------------------
# plumbing
# --------------------------------------------------------------------------
def test_auto_is_the_default():
    sim = Simulator(first_order_lag(0.3))
    assert sim.solver.method == "auto"


def test_an_explicit_choice_is_never_second_guessed():
    """A named method must survive prepare(), stiff model or not."""
    sys = first_order_lag(1e-4)
    solver = ScipySolver(method="RK45")
    solver.prepare(sys, (0.0, 10.0))
    assert solver.resolved_method == "RK45"


def test_run_records_what_it_resolved_to():
    sim = Simulator(first_order_lag(1e-4))
    sim.run(0.0, 10.0)
    assert sim.solver.method == "auto"
    assert sim.solver.resolved_method == "BDF"


def test_auto_agrees_with_the_method_it_picks():
    """Same answer as running BDF by name, on a model RK45 could not
    finish in reasonable time."""
    auto = Simulator(van_der_pol(1000.0), method="auto")
    res_auto = auto.run(0.0, 3000.0)
    assert auto.solver.resolved_method == "BDF"

    named = Simulator(van_der_pol(1000.0), method="BDF")
    res_named = named.run(0.0, 3000.0)

    assert res_auto.y[0, -1] == pytest.approx(res_named.y[0, -1], rel=1e-4, abs=1e-6)


def test_a_stiff_choice_still_gets_the_sparsity_pattern():
    """The two features have to compose: auto resolves to BDF, and BDF
    is what decides whether a pattern is worth building."""
    sys = System()
    up = sys.add(Constant(1.0, name="c"))
    for k in range(6):
        err = sys.add(Sum(signs="+-", name=f"e{k}"))
        gain = sys.add(Gain(K=1e4, name=f"g{k}"))  # tau = 1e-4, stiff over 10 s
        integ = sys.add(Integrator(name=f"x{k}"))
        sys.connect(up, 0, err, 0)
        sys.connect(integ, 0, err, 1)
        sys.connect(err, 0, gain, 0)
        sys.connect(gain, 0, integ, 0)
        up = integ
    sys.compile()

    solver = ScipySolver(method="auto")
    solver.prepare(sys, (0.0, 10.0))
    assert solver.resolved_method == "BDF"
    assert solver.jac_sparsity is not None
    assert solver.jac_sparsity.nnz == 11  # diagonal plus one subdiagonal
