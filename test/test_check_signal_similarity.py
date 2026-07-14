"""Tests for auxiliar.check_signal_similarity across success, failure and
error conditions."""
import numpy as np
import pytest

from khimsim.auxiliar import check_signal_similarity as sim


# ==============================================================================
# SUCCESS: signals that must be reported similar
# ==============================================================================
def test_identical_signals():
    t = np.linspace(0, 10, 200)
    y = np.sin(t)
    assert sim(t, y, t, y) is True


def test_within_absolute_tolerance():
    t = np.linspace(0, 5, 100)
    y = np.cos(t)
    assert sim(t, y, t, y + 5e-9) is True          # < default atol=1e-8


def test_within_relative_tolerance():
    t = np.linspace(0, 5, 100)
    y = 100.0 + np.cos(t)                            # ~O(100)
    assert sim(t, y, t, y * (1 + 1e-6)) is True     # < default rtol=1e-5


def test_different_time_grids_same_function():
    # same underlying signal sampled on DIFFERENT grids -> interpolated match.
    # a smooth, low-curvature signal so linear interpolation from the coarser
    # grid stays well within tolerance (the point being grid-independence, not
    # interpolation accuracy)
    t1 = np.linspace(0, 10, 500)
    t2 = np.linspace(0, 10, 250)                     # coarser grid
    f = lambda t: np.exp(-0.3 * t) * np.sin(0.5 * t)
    assert sim(t1, f(t1), t2, f(t2), atol=1e-3) is True


def test_partial_overlap_matching_on_overlap():
    # signals overlap only on [1, 2]; identical there -> similar
    t1 = np.linspace(0, 2, 100)
    t2 = np.linspace(1, 3, 100)
    f = lambda t: 2 * t + 1
    assert sim(t1, f(t1), t2, f(t2)) is True


def test_2d_singleton_shape_squeezed():
    # SimulationResult-style (1, N) rows are squeezed and compared to 1-D
    t = np.linspace(0, 3, 80)
    y = np.sin(t)
    assert sim(t, y.reshape(1, -1), t, y) is True
    assert sim(t, y.reshape(1, -1), t, y.reshape(1, -1)) is True


def test_2d_multisignal_all_match():
    t = np.linspace(0, 3, 80)
    y = np.vstack([np.sin(t), np.cos(t)])           # (2, N)
    assert sim(t, y, t, y.copy()) is True


def test_loose_tolerance_accepts_small_difference():
    t = np.linspace(0, 5, 100)
    y = np.sin(t)
    # a 1e-3 offset fails the default tol but passes a loose one
    assert sim(t, y, t, y + 1e-3) is False
    assert sim(t, y, t, y + 1e-3, atol=1e-2) is True


# ==============================================================================
# FAILURE: signals that must be reported NOT similar
# ==============================================================================
def test_clearly_different_signals():
    t = np.linspace(0, 10, 200)
    assert sim(t, np.sin(t), t, np.cos(t)) is False


def test_constant_offset_beyond_atol():
    t = np.linspace(0, 5, 100)
    y = np.zeros_like(t)
    assert sim(t, y, t, y + 1e-3) is False


def test_scaled_beyond_rtol():
    t = np.linspace(0, 5, 100)
    y = 1.0 + np.cos(t)
    assert sim(t, y, t, y * 1.01) is False          # 1% >> rtol=1e-5


def test_tight_tolerance_rejects_difference():
    t = np.linspace(0, 5, 100)
    y = np.sin(t)
    assert sim(t, y, t, y + 1e-6, atol=1e-9, rtol=0.0) is False


def test_2d_multisignal_one_row_off():
    t = np.linspace(0, 3, 80)
    y1 = np.vstack([np.sin(t), np.cos(t)])
    y2 = np.vstack([np.sin(t), np.cos(t) + 0.1])    # second row differs
    assert sim(t, y1, t, y2) is False


def test_local_spike_detected():
    t = np.linspace(0, 5, 200)
    y1 = np.sin(t)
    y2 = y1.copy()
    y2[100] += 0.5                                   # a single large deviation
    assert sim(t, y1, t, y2) is False


# ==============================================================================
# ERRORS: invalid comparisons
# ==============================================================================
def test_no_time_overlap_raises():
    t1 = np.array([0.0, 1.0, 2.0])
    t2 = np.array([5.0, 6.0, 7.0])
    y1 = np.zeros(3)
    y2 = np.zeros(3)
    with pytest.raises(ValueError, match="no overlapping"):
        sim(t1, y1, t2, y2)


def test_touching_endpoints_is_no_overlap():
    # t_end of signal 1 equals t_start of signal 2 -> zero-width overlap
    t1 = np.array([0.0, 1.0, 2.0])
    t2 = np.array([2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        sim(t1, np.zeros(3), t2, np.zeros(3))


# ==============================================================================
# tolerance-parameter behaviour is exactly numpy allclose semantics
# ==============================================================================
def test_allclose_boundary_semantics():
    # allclose: |a - b| <= atol + rtol*|b|
    t = np.array([0.0, 1.0])
    b = np.array([1.0, 1.0])
    a_ok = b + 1e-8                                  # exactly at atol (rtol=0)
    a_bad = b + 2e-8
    assert sim(t, a_ok, t, b, atol=1e-8, rtol=0.0) is True
    assert sim(t, a_bad, t, b, atol=1e-8, rtol=0.0) is False
