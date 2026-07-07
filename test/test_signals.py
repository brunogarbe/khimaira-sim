import pytest
import numpy as np

def signals_are_similar(t1, y1, t2, y2, rtol=1e-5, atol=1e-8):
    """
    Compares two time-series signals to determine if they are similar within a tolerance.
    Interpolates y2 onto the timebase of t1 for accurate point-by-point comparison.

    Args:
        t1 (array_like): Time array for the first signal.
        y1 (array_like): Data array for the first signal.
        t2 (array_like): Time array for the second signal.
        y2 (array_like): Data array for the second signal.
        rtol (float): Relative tolerance parameter (default: 1e-5).
        atol (float): Absolute tolerance parameter (default: 1e-8).

    Returns:
        bool: True if the signals are similar, False otherwise.
    """
    t1, y1 = np.asarray(t1), np.asarray(y1)
    t2, y2 = np.asarray(t2), np.asarray(y2)

    # 1. Find the overlapping time window
    t_start = max(t1[0], t2[0])
    t_end = min(t1[-1], t2[-1])

    if t_start >= t_end:
        raise ValueError("The two signals have no overlapping time regions to compare.")

    # 2. Extract the points of signal 1 that fall within the overlapping window
    mask = (t1 >= t_start) & (t1 <= t_end)
    t_common = t1[mask]
    y1_common = y1[mask]

    # 3. Interpolate signal 2 onto the common timebase
    # np.interp performs fast linear interpolation
    y2_interp = np.interp(t_common, t2, y2)

    # 4. Compare the arrays using numpy's built-in floating point comparison
    # Equation used by allclose: absolute(a - b) <= (atol + rtol * absolute(b))
    return bool(np.allclose(y1_common, y2_interp, rtol=rtol, atol=atol))
    
    
    
from khimsim.auxiliar import check_signal_similirarity

def test_oscillator_simulation():
    # 1. Generate the "Expected" analytical signal (dense timebase)
    t_expected = np.linspace(0, 10, 1000)
    y_expected = np.sin(t_expected)

    # 2. Get the "Simulated" signal from your library
    # (Imagine this has a coarser, adaptive timebase)
    t_sim = np.array([0, 1.2, 2.5, 4.1, 5.0, 7.3, 8.8, 10.0])
    
    # Adding a tiny bit of noise to simulate solver numerical drift
    y_sim = np.sin(t_sim) + np.random.normal(0, 1e-6, size=t_sim.shape) 

    # 3. Assert they are similar
    # We set a slightly looser absolute tolerance (1e-4) to account for ODE solver error
    is_valid = check_signal_similirarity(
        t_sim, y_sim, 
        t_expected, y_expected, 
        atol=1e-4
    )
    
    assert is_valid, "Simulated oscillator diverged from the expected analytical result."

def test_check_signal_similarity_2d_and_1d():
    # Simulate a 2D output (shape (1, N)) and a 1D reference (shape (N,))
    t_sim = np.linspace(0, 5, 51)
    y_sim = np.sin(t_sim).reshape(1, -1)  # 2D shape (1, 51)

    t_ref = np.linspace(0, 5, 501)
    y_ref = np.sin(t_ref)                 # 1D shape (501,)

    assert check_signal_similirarity(t_sim, y_sim, t_ref, y_ref, rtol=1e-5, atol=1e-8)