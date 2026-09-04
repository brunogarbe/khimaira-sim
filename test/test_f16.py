"""Tests for the nonlinear 6-DOF F-16 model: trim, straight-and-level flight,
physically-correct flight modes, and control responses."""
import numpy as np
import pytest

from khimsim import System, Simulator, Constant, F16
from khimsim.analysis import linearize

RAD = np.pi / 180.0


def _trimmed_system(vt=500.0, h=10000.0):
    ac = F16(name="ac")
    x0, ctrl = ac.trim_level(vt, h)
    ac.x0 = x0.copy()
    sys = System()
    th = sys.add(Constant(ctrl[0], name="throttle"))
    el = sys.add(Constant(ctrl[1], name="elevator"))
    ai = sys.add(Constant(0.0, name="aileron"))
    ru = sys.add(Constant(0.0, name="rudder"))
    sys.add(ac)
    sys.connect(th, 0, ac, 0)
    sys.connect(el, 0, ac, 1)
    sys.connect(ai, 0, ac, 2)
    sys.connect(ru, 0, ac, 3)
    return sys, ac, (th, el, ai, ru), x0, ctrl


# ==============================================================================
# trim
# ==============================================================================
def test_trim_level_residual():
    ac = F16()
    x0, ctrl = ac.trim_level(vt=500.0, h=10000.0)
    dx = ac.derivative(0.0, x0, ctrl)
    # vt_dot, alpha_dot, Q_dot must all vanish at trim
    assert np.max(np.abs(dx[[0, 1, 7]])) < 1e-8
    thtl, el = ctrl[0], ctrl[1]
    assert 0.0 < thtl < 1.0                      # a sane throttle setting
    assert -10.0 < el < 10.0                      # a sane elevator setting
    assert 0.0 < np.degrees(x0[1]) < 10.0         # a few degrees AoA


def test_trim_at_two_conditions():
    ac = F16()
    for vt, h in [(400.0, 5000.0), (600.0, 20000.0)]:
        x0, ctrl = ac.trim_level(vt, h)
        dx = ac.derivative(0.0, x0, ctrl)
        assert np.max(np.abs(dx[[0, 1, 7]])) < 1e-7
        # higher altitude / different speed needs more AoA or throttle,
        # but must remain within the flight envelope
        assert 0.0 < ctrl[0] < 1.0


# ==============================================================================
# straight-and-level flight
# ==============================================================================
def test_straight_and_level_holds():
    sys, ac, _, x0, _ = _trimmed_system()
    res = Simulator(sys).run(0.0, 30.0, dt_max=0.05)
    alt = res[ac][11]
    spd = res[ac][0]
    beta = res[ac][2]
    assert np.max(np.abs(alt - alt[0])) < 1.0     # holds altitude (ft)
    assert np.max(np.abs(spd - spd[0])) < 0.5     # holds speed (ft/s)
    assert np.max(np.abs(beta)) < 1e-6            # stays coordinated


# ==============================================================================
# flight modes from a linearization about trim
# ==============================================================================
def test_flight_modes_are_physical():
    sys, ac, (th, el, ai, ru), x0, ctrl = _trimmed_system()
    A, B, C, D = linearize(sys, x0=x0, inputs=[(th, 0), (el, 0), (ai, 0), (ru, 0)],
                           u0=ctrl, outputs=[(ac, i) for i in range(13)])
    eig = np.linalg.eigvals(A)
    comp = [e for e in eig if e.imag > 1e-4]      # complex pairs (upper half)
    reals = sorted(e.real for e in eig if abs(e.imag) <= 1e-4)

    def find(wmin, wmax):
        cand = [e for e in comp if wmin <= abs(e) <= wmax]
        assert cand, f"no oscillatory mode with wn in [{wmin}, {wmax}]"
        return max(cand, key=lambda e: abs(e))    # best-damped-freq match

    # short period and dutch roll: ~2-3 rad/s, both stable
    fast = [e for e in comp if 1.5 <= abs(e) <= 4.0]
    assert len(fast) >= 2, "expected short-period and dutch-roll modes"
    for e in fast:
        assert e.real < 0.0                       # stable
        assert 0.05 < (-e.real / abs(e)) < 0.9    # sensible damping

    # phugoid: slow, lightly damped
    phug = find(0.03, 0.3)
    assert phug.real < 0.05                        # not strongly divergent

    # roll subsidence: a fast stable real pole
    assert min(reals) < -1.0, "no roll-subsidence pole"
    # spiral: a slow (near-neutral) real pole
    assert any(abs(r) < 0.1 for r in reals)


# ==============================================================================
# control responses
# ==============================================================================
def test_short_period_pitch_oscillation_decays():
    sys, ac, _, x0, _ = _trimmed_system()
    # perturb the angle of attack off trim, hold trim controls
    ac.x0 = x0.copy()
    ac.x0[1] += 3.0 * RAD
    res = Simulator(sys).run(0.0, 12.0, dt_max=0.02)
    alpha = res[ac][1]
    a_trim = x0[1]
    # bounded, and the perturbation decays back toward trim (stable SP)
    assert np.all(np.isfinite(alpha))
    assert abs(alpha[-1] - a_trim) < abs(alpha[0] - a_trim) * 0.4
    assert np.max(np.abs(alpha - a_trim)) < 6.0 * RAD   # no divergence


def test_aileron_produces_roll():
    sys, ac, (th, el, ai, ru), x0, ctrl = _trimmed_system()
    ai.value = np.array([5.0])                    # 5 deg aileron
    res = Simulator(sys).run(0.0, 3.0, dt_max=0.02)
    phi = res[ac][3]                              # roll angle
    P = res[ac][6]                                # roll rate
    assert abs(phi[-1]) > 5.0 * RAD               # the aircraft rolled
    assert np.max(np.abs(P)) > 0.1                # a real roll rate developed


def test_thrust_speeds_up():
    # full throttle from a level trim must accelerate the aircraft
    sys, ac, (th, el, ai, ru), x0, ctrl = _trimmed_system()
    th.value = np.array([1.0])                    # max throttle
    res = Simulator(sys).run(0.0, 10.0, dt_max=0.05)
    spd = res[ac][0]
    assert spd[-1] > spd[0] + 20.0                # gained airspeed


# ==============================================================================
# structural
# ==============================================================================
def test_state_and_output_layout():
    ac = F16()
    assert ac.num_states == 13 and ac.num_outputs == 13 and ac.num_inputs == 4
    assert [p.name for p in ac.outputs][:3] == ["vt", "alpha", "beta"]
