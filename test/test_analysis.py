import pytest
import numpy as np
from khimsim import (System, Simulator, Block, Integrator, Gain, Sum,
                     Constant, trim, steady_state, linearize, sensitivity)

def test_serialization():
    sys = System()
    gain = Gain(K=2.5, name="g")
    c = Constant(value=1.2, name="c")
    sys.add(gain)
    sys.add(c)
    c[0] >> gain[0]
    
    config = sys.to_dict()
    assert len(config["blocks"]) == 2
    assert config["blocks"][0]["name"] == "g"
    assert config["blocks"][0]["params"]["K"] == 2.5
    assert len(config["connections"]) == 1
    assert config["connections"][0]["output_block"] == "c"


def test_trim_and_linearize():
    # Model: dx/dt = u - x
    sys = System()
    u_block = Constant(value=0.0, name="u")  # Unconnected input port will be overridden
    sum_blk = Sum(signs="+-", name="sum")
    intg = Integrator(initial_value=0.0, name="intg")
    
    sys.add(u_block)
    sys.add(sum_blk)
    sys.add(intg)
    
    u_block[0] >> sum_blk[0]   # sum port 0 is u
    intg[0] >> sum_blk[1]      # sum port 1 is -x (feedback)
    sum_blk[0] >> intg[0]      # dx/dt = u - x
    
    # We want to trim with:
    # - Free input: u_block output port index 0 (value of the Constant source)
    # - Guess: x = 0.0, u = 0.0
    # - Target output: x (intg output) == 1.5
    
    x_trim, u_trim = trim(
        system=sys,
        x_guess=np.array([0.0]),
        inputs=[(u_block, 0)],
        u_guess=np.array([0.0]),
        y_targets=[(intg, 0, 1.5)]
    )
    
    # At steady state dx/dt = u - x = 0 => x == u. Since target x == 1.5, u must be 1.5
    assert np.allclose(x_trim, [1.5], rtol=1e-3, atol=1e-3)
    assert np.allclose(u_trim, [1.5], rtol=1e-3, atol=1e-3)
    
    # Linearize around trimmed point
    A, B, C, D = linearize(
        system=sys,
        x0=x_trim,
        inputs=[(u_block, 0)],
        u0=u_trim,
        outputs=[(intg, 0)]
    )
    
    # dx/dt = u - x => A = -1.0, B = 1.0, C = 1.0, D = 0.0
    assert np.allclose(A, [[-1.0]], rtol=1e-3, atol=1e-3)
    assert np.allclose(B, [[1.0]], rtol=1e-3, atol=1e-3)
    assert np.allclose(C, [[1.0]], rtol=1e-3, atol=1e-3)
    assert np.allclose(D, [[0.0]], rtol=1e-3, atol=1e-3)


# ==============================================================================
# tighter verification on a nonlinear plant with analytic answers
# ==============================================================================
G_L, C_DAMP = 9.81 / 0.5, 0.4


class _Pendulum(Block):
    """dth = w; dw = -(g/L) sin(th) - c w + u"""
    def __init__(self):
        super().__init__(num_inputs=1, num_outputs=2, num_states=2,
                         name="pend")
        self.x0 = np.zeros(2)

    def derivative(self, t, x, u):
        return np.array([x[1], -G_L * np.sin(x[0]) - C_DAMP * x[1] + u[0]])

    def output(self, t, x):
        return x


def _pendulum_system():
    sys = System()
    torque = sys.add(Constant(0.0, name="torque"))
    pend = sys.add(_Pendulum())
    sys.connect(torque, 0, pend, 0)
    return sys, torque, pend


def test_trim_pendulum_exact():
    sys, torque, pend = _pendulum_system()
    theta = np.pi / 4
    x_trim, u_trim = trim(sys, x_guess=np.array([0.5, 0.1]),
                          inputs=[(torque, 0)], u_guess=np.array([1.0]),
                          y_targets=[(pend, 0, theta)])
    # least-squares trim is exact, not penalty-limited
    assert abs(x_trim[0] - theta) < 1e-9
    assert abs(x_trim[1]) < 1e-9
    assert abs(u_trim[0] - G_L * np.sin(theta)) < 1e-8


def test_trim_unreachable_target_raises():
    # dx/dt = -x has only x* = 0: demanding x = 1.5 with NO free input
    # must fail loudly, not return a compromise silently
    sys = System()
    intg = sys.add(Integrator(name="intg"))
    g = sys.add(Gain(-1.0, name="g"))
    sys.connect(intg, 0, g, 0)
    sys.connect(g, 0, intg, 0)
    with pytest.raises(RuntimeError, match="did not converge"):
        trim(sys, x_guess=np.array([0.0]), y_targets=[(intg, 0, 1.5)])


def test_steady_state_as_wired():
    # dx/dt = 2 - x  =>  x* = 2, found from the system exactly as wired
    sys = System()
    src = sys.add(Constant(2.0, name="src"))
    err = sys.add(Sum(signs="+-", name="err"))
    intg = sys.add(Integrator(name="intg"))
    sys.connect(src, 0, err, 0)
    sys.connect(intg, 0, err, 1)
    sys.connect(err, 0, intg, 0)
    x_eq = steady_state(sys, x_guess=np.array([0.0]))
    assert abs(x_eq[0] - 2.0) < 1e-9


def test_linearize_pendulum_analytic_jacobian():
    sys, torque, pend = _pendulum_system()
    theta = np.pi / 4
    u_eq = G_L * np.sin(theta)
    A, B, C, D = linearize(sys, x0=np.array([theta, 0.0]),
                           inputs=[(torque, 0)], u0=np.array([u_eq]),
                           outputs=[(pend, 0), (pend, 1)])
    A_exact = np.array([[0.0, 1.0], [-G_L * np.cos(theta), -C_DAMP]])
    assert np.max(np.abs(A - A_exact)) < 1e-6
    assert np.max(np.abs(B - [[0.0], [1.0]])) < 1e-6
    assert np.max(np.abs(C - np.eye(2))) < 1e-6
    assert np.max(np.abs(D)) < 1e-9


# ==============================================================================
# parameter sensitivities (finite-difference "AD" over whole simulations)
# ==============================================================================
class _Decay(Block):
    """dx/dt = -k x, x(0) = 1  =>  x = e^(-k t), dx/dk = -t e^(-k t)"""
    def __init__(self, k):
        self.k = k
        super().__init__(num_outputs=1, num_states=1, name="decay")
        self.x0 = np.array([1.0])

    def derivative(self, t, x):
        return -self.k * x

    def output(self, t, x):
        return x


def test_sensitivity_analytic():
    def factory(k, a):
        sys = System()
        d = sys.add(_Decay(k))
        g = sys.add(Gain(a, name="scaled"))
        sys.connect(d, 0, g, 0)
        return sys

    k0, a0 = 1.3, 2.0
    sres = sensitivity(factory, {"k": k0, "a": a0},
                       t_final=3.0, dt_max=0.01, record=["scaled"])

    # y = a e^(-k t):  dy/dk = -a t e^(-k t),  dy/da = e^(-k t)
    t = sres.t
    assert sres.labels == ["scaled.y0"]
    assert np.max(np.abs(sres.y[0] - a0 * np.exp(-k0 * t))) < 1e-6
    dy_dk = sres.channel("k", "scaled.y0")
    dy_da = sres.channel("a", "scaled.y0")
    assert np.max(np.abs(dy_dk - (-a0 * t * np.exp(-k0 * t)))) < 1e-4
    assert np.max(np.abs(dy_da - np.exp(-k0 * t))) < 1e-5


def test_sensitivity_unstable_channels_raise():
    calls = {"n": 0}

    def factory(k):
        calls["n"] += 1
        sys = System()
        # a DIFFERENT block name per call -> channels not comparable
        sys.add(_Decay(k))
        sys.blocks[0].name = f"decay{calls['n']}"
        return sys

    with pytest.raises(ValueError, match="names must be stable"):
        sensitivity(factory, {"k": 1.0}, t_final=1.0, dt_max=0.1)
