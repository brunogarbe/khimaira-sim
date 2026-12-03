"""Tests for SimulatorClaude: the scipy-free integration stack
(ClaudeSolver RK45/RK4/Euler, brentq, ClaudeAlgebraicSolver)."""

import numpy as np
import pytest

from blocksim import (
    System,
    Simulator,
    SimulatorClaude,
    ClaudeSolver,
    ClaudeAlgebraicSolver,
    AlgebraicLoopError,
    Block,
    Constant,
    Sum,
    Gain,
    Sine,
    Integrator,
    StateSpace,
    ZeroOrderHolder,
    Relay,
    SecondOrderIntegrator,
)
from blocksim.simulator_claude import brentq


# ==============================================================================
# root finder
# ==============================================================================
def test_brentq_basics():
    assert abs(brentq(np.cos, 0.0, 2.0) - np.pi / 2) < 1e-14
    assert abs(brentq(lambda x: x**3 - 2, 0.0, 2.0) - 2 ** (1 / 3)) < 1e-14
    assert brentq(lambda x: x, 0.0, 1.0) == 0.0  # root at bracket end
    with pytest.raises(ValueError):
        brentq(lambda x: x + 1.0, 0.0, 1.0)  # no sign change


# ==============================================================================
# smooth accuracy: analytic solutions, adaptive RK45
# ==============================================================================
def test_rk45_sine_integrator():
    sys = System()
    src = sys.add(Sine(amplitude=2.0, frequency=3.0, name="src"))
    integ = sys.add(Integrator(name="i"))
    sys.connect(src, 0, integ, 0)
    res = SimulatorClaude(sys).run(0.0, 10.0, dt_max=0.05)
    y_exact = 2.0 * (1 - np.cos(3.0 * res.t)) / 3.0
    assert np.max(np.abs(res[integ] - y_exact)) < 1e-6


def test_rk45_harmonic_oscillator():
    wn, zeta, x0 = 2.0, 0.1, 1.0
    A = [[0.0, 1.0], [-(wn**2), -2 * zeta * wn]]
    sys = System()
    osc = sys.add(
        StateSpace(
            A,
            [[0.0], [0.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0], [0.0]],
            x0=[x0, 0.0],
            name="osc",
        )
    )
    res = SimulatorClaude(sys).run(0.0, 15.0, dt_max=0.02)
    wd = wn * np.sqrt(1 - zeta**2)
    env = x0 * np.exp(-zeta * wn * res.t)
    pos = env * (np.cos(wd * res.t) + (zeta * wn / wd) * np.sin(wd * res.t))
    assert np.max(np.abs(res[osc][0] - pos)) < 1e-6


def test_closed_loop_expression():
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = Integrator(name="plant")
    4.0 * (ref[0] - plant[0]) >> plant[0]
    res = SimulatorClaude(sys).run(0.0, 2.0, dt_max=0.01)
    assert np.max(np.abs(res[plant] - (1 - np.exp(-4 * res.t)))) < 1e-6


# ==============================================================================
# fixed-step methods
# ==============================================================================
def test_rk4_fixed_step():
    sys = System()
    src = sys.add(Sine(amplitude=1.0, frequency=1.0, name="src"))
    integ = sys.add(Integrator(name="i"))
    sys.connect(src, 0, integ, 0)
    res = SimulatorClaude(sys, method="RK4").run(0.0, 6.0, dt_max=0.01)
    assert np.max(np.abs(res[integ] - (1 - np.cos(res.t)))) < 1e-6  # O(h^4)


def test_euler_fixed_step():
    sys = System()
    src = sys.add(Sine(amplitude=1.0, frequency=1.0, name="src"))
    integ = sys.add(Integrator(name="i"))
    sys.connect(src, 0, integ, 0)
    res = SimulatorClaude(sys, method="Euler").run(0.0, 6.0, dt_max=0.001)
    assert np.max(np.abs(res[integ] - (1 - np.cos(res.t)))) < 5e-3  # O(h)


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        ClaudeSolver(method="BDF")


# ==============================================================================
# events: terminal zero-crossings with direction semantics
# ==============================================================================
class _Ball(Block):
    def __init__(self, h0=1.0, e=0.8, g=9.81):
        self.e, self.g, self.stopped = e, g, False
        super().__init__(num_outputs=2, num_states=2, name="ball")
        self.x0 = np.array([h0, 0.0])
        self.add_event(self.hit, self.bounce, direction=+1, name="impact")

    def initialize(self):
        super().initialize()
        self.stopped = False

    def derivative(self, t, x):
        return np.array([x[1], -self.g]) if not self.stopped else np.zeros(2)

    def output(self, t, x):
        return x

    def hit(self, t, x):
        return -x[0] if not self.stopped else -1.0

    def bounce(self, t, x):
        x = np.array(x, dtype=float)
        if abs(x[1]) < 0.02:
            self.stopped = True
            return np.zeros(2)
        return np.array([0.0, -self.e * x[1]])


def test_bouncing_ball_event_location():
    h0, e, g, T = 1.0, 0.8, 9.81, 3.5
    sys = System()
    ball = sys.add(_Ball(h0=h0, e=e, g=g))
    sim = SimulatorClaude(sys)
    res = sim.run(0.0, T, dt_max=0.005)

    t1 = np.sqrt(2 * h0 / g)
    t_impacts = [t1]
    while True:
        t_next = t_impacts[-1] + 2 * t1 * e ** len(t_impacts)
        if t_next > T:
            break
        t_impacts.append(t_next)

    t_events = [te for te, blk, name in res.events if name == "impact"]
    assert len(t_events) == len(t_impacts)
    assert np.max(np.abs(np.array(t_events) - t_impacts)) < 1e-6
    assert np.min(res[ball][0]) > -1e-7  # never through the floor


def test_relay_switching_times():
    # relay on 2 sin(t): thresholds +-1 cross at pi/6, 7pi/6, 13pi/6
    sys = System()
    src = sys.add(Sine(amplitude=2.0, frequency=1.0, name="src"))
    relay = sys.add(
        Relay(
            switch_on=1.0,
            switch_off=-1.0,
            on_output=2.0,
            off_output=-2.0,
            initial_state=False,
            name="relay",
        )
    )
    integ = sys.add(Integrator(name="i"))
    sys.connect(src, 0, relay, 0)
    sys.connect(relay, 0, integ, 0)
    res = SimulatorClaude(sys).run(0.0, 8.0, dt_max=0.01)
    t_expected = [np.pi / 6, 7 * np.pi / 6, 13 * np.pi / 6]
    t_events = [te for te, blk, name in res.events]
    assert len(t_events) == 3
    assert np.max(np.abs(np.array(t_events) - t_expected)) < 1e-6


# ==============================================================================
# clocks / discrete blocks / the sampled path
# ==============================================================================
def test_sampled_p_control_exact_recurrence():
    r, Kp, Ts = 1.0, 2.0, 0.2
    sys = System()
    ref = sys.add(Constant(r, name="ref"))
    err = sys.add(Sum(signs="+-", name="err"))
    zoh = sys.add(ZeroOrderHolder(period=Ts, name="zoh"))
    g = sys.add(Gain(Kp, name="g"))
    plant = sys.add(Integrator(name="plant"))
    sys.connect(ref, 0, err, 0)
    sys.connect(plant, 0, err, 1)
    sys.connect(err, 0, zoh, 0)
    sys.connect(zoh, 0, g, 0)
    sys.connect(g, 0, plant, 0)
    res = SimulatorClaude(sys).run(0.0, 3.0, dt_max=0.01)
    k = np.floor(res.t / Ts + 1e-9).astype(int)
    y_k = r * (1 - (1 - Kp * Ts) ** k)
    y_exact = y_k + Kp * (r - y_k) * (res.t - k * Ts)
    assert np.max(np.abs(res[plant] - y_exact)) < 1e-7


def test_nostates_path_inherited():
    sys = System()
    a = sys.add(Constant(2.0, name="a"))
    g = sys.add(Gain(3.0, name="g"))
    sys.connect(a, 0, g, 0)
    res = SimulatorClaude(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[g], 6.0)


# ==============================================================================
# algebraic loops without scipy
# ==============================================================================
def _loop_system(solver):
    sys = System(algebraic_solver=solver)
    c = sys.add(Constant(1.0, name="c"))
    s = sys.add(Sum(signs="+-", name="s"))
    g = sys.add(Gain(2.0, name="g"))
    sys.connect(c, 0, s, 0)
    sys.connect(g, 0, s, 1)
    sys.connect(s, 0, g, 0)
    return sys, g


def test_claude_algebraic_solver():
    sys, g = _loop_system(ClaudeAlgebraicSolver())
    res = SimulatorClaude(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[g], 2.0 / 3.0, atol=1e-8)


def test_claude_algebraic_solver_rejects_unsolvable():
    sys = System(algebraic_solver=ClaudeAlgebraicSolver())
    c = sys.add(Constant(1.0, name="c"))
    s = sys.add(Sum(signs="++", name="s"))
    u = sys.add(Gain(1.0, name="u"))
    sys.connect(c, 0, s, 0)
    sys.connect(u, 0, s, 1)
    sys.connect(s, 0, u, 0)  # y = y + 1: no solution
    with pytest.raises(AlgebraicLoopError):
        SimulatorClaude(sys).run(0.0, 1.0, dt_max=0.1)


# ==============================================================================
# parity with the scipy-backed Simulator
# ==============================================================================
def test_parity_with_scipy_simulator():
    class VanDerPol(Block):
        def __init__(self):
            super().__init__(num_outputs=2, num_states=2, name="vdp")
            self.x0 = np.array([2.0, 0.0])

        def derivative(self, t, x):
            return np.array([x[1], (1 - x[0] ** 2) * x[1] - x[0]])

        def output(self, t, x):
            return x

    def run_with(sim_cls):
        sys = System()
        vdp = sys.add(VanDerPol())
        res = sim_cls(sys).run(0.0, 10.0, dt_max=0.02)
        return res.t, res[vdp][0]

    t_c, x_c = run_with(SimulatorClaude)
    t_s, x_s = run_with(Simulator)
    x_s_i = np.interp(t_c, t_s, x_s)
    assert np.max(np.abs(x_c - x_s_i)) < 1e-5


# ==============================================================================
# the integration path really avoids scipy
# ==============================================================================
def test_no_scipy_in_integration_path(monkeypatch):
    # core imports these lazily, at the call site, so patching them on
    # scipy itself catches ANY path that reaches them -- not just core's
    # own binding, which no longer exists (see blocksim/__init__.py).
    import scipy.integrate
    import scipy.optimize

    def boom(*args, **kwargs):
        raise AssertionError("scipy routine called by SimulatorClaude path")

    monkeypatch.setattr(scipy.integrate, "solve_ivp", boom)  # ScipySolver
    monkeypatch.setattr(scipy.optimize, "fsolve", boom)  # FsolveAlgebraicSolver

    # hybrid run: continuous states + relay events + algebraic loop
    sys = System(algebraic_solver=ClaudeAlgebraicSolver())
    src = sys.add(Sine(amplitude=2.0, frequency=1.0, name="src"))
    relay = sys.add(
        Relay(
            switch_on=1.0,
            switch_off=-1.0,
            on_output=2.0,
            off_output=-2.0,
            initial_state=False,
            name="relay",
        )
    )
    integ = sys.add(Integrator(name="i"))
    sys.connect(src, 0, relay, 0)
    sys.connect(relay, 0, integ, 0)
    res = SimulatorClaude(sys).run(0.0, 4.0, dt_max=0.01)
    assert len(res.events) >= 2  # events located and handled

    # ... whereas the scipy-backed Simulator must now blow up
    sys2 = System()
    sys2.add(Sine(name="s2"))
    i2 = sys2.add(Integrator(name="i2"))
    sys2.connect(sys2.blocks[0], 0, i2, 0)
    with pytest.raises(AssertionError):
        Simulator(sys2).run(0.0, 1.0, dt_max=0.1)


# ==============================================================================
# interface parity: SimulationResult, record, multi-output blocks
# ==============================================================================
def test_result_interface():
    sys = System()
    src = sys.add(Constant(1.0, name="src"))
    soi = sys.add(SecondOrderIntegrator(name="soi"))
    sys.connect(src, 0, soi, 0)
    res = SimulatorClaude(sys).run(0.0, 2.0, dt_max=0.01, record=[soi])
    t, y = res  # tuple unpacking
    assert y.shape[0] == 2  # selective recording
    assert np.max(np.abs(res[soi[0]] - 0.5 * res.t**2)) < 1e-7
    assert np.max(np.abs(res["soi"][1] - res.t)) < 1e-7
    with pytest.raises(KeyError):
        res[src]  # not recorded
