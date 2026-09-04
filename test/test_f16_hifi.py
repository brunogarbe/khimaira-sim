"""Tests for the high-fidelity (NASA TP-1538 lookup-table) F-16 model:
trim, the built-in numerical linearization, and the aircraft's characteristic
RELAXED STATIC STABILITY (an unstable bare-airframe pitch root)."""
import numpy as np
import pytest

from khimsim import F16, F16Hifi
from khimsim.table import LookupTable1D, LookupTable2D

LON = [0, 1, 4, 7]        # longitudinal states: vt, alpha, theta, Q


def _trim(vt=500.0, h=15000.0):
    ac = F16Hifi()
    x0, ctrl = ac.trim_level(vt, h)
    return ac, x0, ctrl


# ==============================================================================
# construction: the model really uses the library's lookup blocks
# ==============================================================================
def test_hifi_uses_lookup_blocks():
    ac = F16Hifi()
    assert isinstance(ac._cx, LookupTable2D)      # CX(alpha, el)
    assert isinstance(ac._cz, LookupTable1D)      # CZ(alpha)
    assert isinstance(ac._cl, LookupTable2D)      # Cl(alpha, |beta|)
    assert isinstance(ac._damp["Cmq"], LookupTable1D)
    assert isinstance(ac._t_mil, LookupTable2D)   # thrust(alt, mach)
    # CZ table endpoints match the published Nguyen data
    assert abs(ac._cz.output(0, np.array([-10.0]))[0] - 0.770) < 1e-9
    assert abs(ac._cz.output(0, np.array([45.0]))[0] - (-2.229)) < 1e-9


# ==============================================================================
# trim
# ==============================================================================
def test_hifi_trim_residual_and_sanity():
    ac, x0, ctrl = _trim()
    dx = ac.derivative(0.0, x0, ctrl)
    assert np.max(np.abs(dx[[0, 1, 7]])) < 1e-8
    assert 0.0 < ctrl[0] < 1.0                    # throttle
    assert -10.0 < ctrl[1] < 10.0                 # elevator (deg)
    assert 0.0 < np.degrees(x0[1]) < 12.0         # a few degrees AoA

    # the trim lift must support the weight: at alpha ~ 4 deg the CZ table
    # gives the correct lift, so the trim AoA is physically anchored
    assert 2.0 < np.degrees(x0[1]) < 8.0


def test_hifi_trim_two_conditions():
    ac = F16Hifi()
    for vt, h in [(400.0, 5000.0), (600.0, 25000.0)]:
        x0, ctrl = ac.trim_level(vt, h)
        dx = ac.derivative(0.0, x0, ctrl)
        assert np.max(np.abs(dx[[0, 1, 7]])) < 1e-7


# ==============================================================================
# numerical linearization
# ==============================================================================
def test_hifi_linearize_shapes_and_control_power():
    ac, x0, ctrl = _trim()
    A, B = ac.linearize(x0, ctrl)
    assert A.shape == (13, 13) and B.shape == (13, 4)
    # elevator (input 1) must produce a pitch-acceleration (Qdot, state 7)
    assert abs(B[7, 1]) > 1e-3
    # aileron (input 2) must produce a roll-acceleration (Pdot, state 6)
    assert abs(B[6, 2]) > 1e-3


# ==============================================================================
# the F-16 signature: relaxed (negative) static stability
# ==============================================================================
def test_hifi_relaxed_static_stability():
    ac, x0, ctrl = _trim()
    A, _ = ac.linearize(x0, ctrl)
    lon_eig = np.linalg.eigvals(A[np.ix_(LON, LON)])
    # the bare airframe has an UNSTABLE longitudinal root (relaxed static
    # stability -- the reason the F-16 needs its flight control system)
    assert np.max(lon_eig.real) > 0.0, \
        "high-fidelity F-16 must show relaxed (unstable) static stability"
    # the unstable root is a slow divergence (doubling time of a few seconds)
    unstable = max(lon_eig.real)
    assert 0.02 < unstable < 1.0


def test_hifi_contrasts_with_representative_model():
    # the representative model (example base F16) is STABLE in pitch; the
    # high-fidelity table model is UNSTABLE -- a decisive difference proving
    # the real Nguyen aerodynamics are in play
    rep = F16()
    x0r, cr = rep.trim_level(500.0, 15000.0)
    Ar, _ = rep.linearize(x0r, cr)
    assert np.max(np.linalg.eigvals(Ar[np.ix_(LON, LON)]).real) < 0.0  # stable

    hifi = F16Hifi()
    x0h, ch = hifi.trim_level(500.0, 15000.0)
    Ah, _ = hifi.linearize(x0h, ch)
    assert np.max(np.linalg.eigvals(Ah[np.ix_(LON, LON)]).real) > 0.0  # unstable


# ==============================================================================
# lateral / directional modes are physical
# ==============================================================================
def test_hifi_lateral_modes():
    ac, x0, ctrl = _trim()
    A, _ = ac.linearize(x0, ctrl)
    eig = np.linalg.eigvals(A)
    # dutch roll: a lightly-damped oscillation ~2-4 rad/s
    dr = [e for e in eig if e.imag > 1e-4 and 1.5 <= abs(e) <= 4.0]
    assert dr, "no dutch-roll mode"
    assert all(e.real < 0 for e in dr)            # stable
    # roll subsidence: a fast stable real pole
    reals = sorted(e.real for e in eig if abs(e.imag) <= 1e-4)
    assert min(reals) < -1.0
    # spiral: a slow near-neutral real pole
    assert any(abs(r) < 0.1 for r in reals)


# ==============================================================================
# open-loop divergence (the instability is real, not a linearization artefact)
# ==============================================================================
def test_hifi_open_loop_pitch_diverges():
    from khimsim import System, Simulator, Constant
    ac, x0, ctrl = _trim()
    A, _ = ac.linearize(x0, ctrl)
    Alon = A[np.ix_(LON, LON)]
    w, V = np.linalg.eig(Alon)
    iu = int(np.argmax(w.real))
    assert w[iu].real > 0.0                       # the unstable mode
    v = np.real(V[:, iu])
    v = v / np.linalg.norm(v)

    # perturb the longitudinal states ALONG the unstable eigenvector, so the
    # departure grows monotonically (a pure-alpha kick would first be pulled
    # back by the fast STABLE root and mask the slow divergence)
    ac.x0 = x0.copy()
    ac.x0[LON] = ac.x0[LON] + 0.3 * v
    sys = System()
    srcs = [sys.add(Constant(ctrl[i], name=f"u{i}")) for i in range(4)]
    sys.add(ac)
    for i, s in enumerate(srcs):
        sys.connect(s, 0, ac, i)
    res = Simulator(sys).run(0.0, 10.0, dt_max=0.02)

    scale = np.array([500.0, 0.1, 0.1, 0.1])      # vt, alpha, theta, Q refs
    lon = res[ac][LON]
    dev = np.linalg.norm((lon - x0[LON][:, None]) / scale[:, None], axis=0)
    i2 = int(np.argmin(np.abs(res.t - 2.0)))
    assert dev[-1] > dev[i2] > 0.0                # departs, doesn't settle
