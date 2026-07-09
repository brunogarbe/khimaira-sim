import numpy as np

__all__ = ['check_signal_similarity', 'check_signal_similirarity2']

def check_signal_similarity(t1, y1, t2, y2, rtol=1e-5, atol=1e-8):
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

        # Handle 2D signals from SimulationResult (shape (1, N) or (n_signals, N))
        # by squeezing any singleton signal dimension, but keep at least 1D.
        if y1.ndim > 1 and y1.shape[0] == 1:
                y1 = np.squeeze(y1, axis=0)
        if y2.ndim > 1 and y2.shape[0] == 1:
                y2 = np.squeeze(y2, axis=0)

        # 1. Find the overlapping time window
        t_start = max(t1[0], t2[0])
        t_end = min(t1[-1], t2[-1])

        if t_start >= t_end:
                raise ValueError("The two signals have no overlapping time regions to compare.")

        # 2. Extract the points of signal 1 that fall within the overlapping window
        mask = (t1 >= t_start) & (t1 <= t_end)
        t_common = t1[mask]
        y1_common = y1[..., mask]

        # 3. Interpolate signal 2 onto the common timebase
        # np.interp performs fast linear interpolation for 1D arrays;
        # for multidimensional arrays, interpolate row-by-row.
        if y2.ndim == 1:
                y2_interp = np.interp(t_common, t2, y2)
        else:
                flat_y2 = y2.reshape((-1, y2.shape[-1]))
                interpolated = np.vstack([
                        np.interp(t_common, t2, row)
                        for row in flat_y2
                ])
                y2_interp = interpolated.reshape(y2.shape[:-1] + (len(t_common),))

        # 4. Compare the arrays using numpy's built-in floating point comparison
        # Equation used by allclose: absolute(a - b) <= (atol + rtol * absolute(b))
        return bool(np.allclose(y1_common, y2_interp, rtol=rtol, atol=atol))

def check_signal_similirarity2(
    t1,
    y1,
    t2,
    y2,
    *,
    rtol=1e-5,
    atol=1e-8,
    time_tol=1e-9,
    axis=-1,
    duplicate="last",
):
    """
    Compare two time signals y1(t1) and y2(t2).

    Parameters
    ----------
    t1, t2:
        1D numpy arrays with sample times.

    y1, y2:
        Signal arrays. The time axis is given by `axis`.

        Common shapes:
            y.shape == (n_samples,)
            y.shape == (n_signals, n_samples) with axis=-1
            y.shape == (n_samples, n_signals) with axis=0

    rtol, atol:
        Relative and absolute value tolerances, same idea as np.allclose.

    time_tol:
        Tolerance used when checking start/end times and duplicate times.

    axis:
        Axis of y1/y2 corresponding to time.

    duplicate:
        How to handle repeated time samples:
            "last"  -> keep last sample at repeated time
            "first" -> keep first sample at repeated time
            "error" -> repeated times are invalid

        For hybrid simulations with event resets, "last" is often useful
        because t_event^- and t_event^+ may have the same timestamp.

    Returns
    -------
    bool
        True if the two signals are similar within tolerance.
    """

    t1, y1 = _prepare_time_signal(t1, y1, axis=axis, duplicate=duplicate, time_tol=time_tol)
    t2, y2 = _prepare_time_signal(t2, y2, axis=axis, duplicate=duplicate, time_tol=time_tol)

    if y1.shape[:-1] != y2.shape[:-1]:
        return False

    if len(t1) < 2 or len(t2) < 2:
        return False

    if not np.isclose(t1[0], t2[0], atol=time_tol, rtol=0.0):
        return False

    if not np.isclose(t1[-1], t2[-1], atol=time_tol, rtol=0.0):
        return False

    # Compare on the union of both time grids.
    t_start = max(t1[0], t2[0])
    t_end = min(t1[-1], t2[-1])

    grid = np.union1d(t1, t2)
    grid = grid[(grid >= t_start - time_tol) & (grid <= t_end + time_tol)]

    y1i = _interp_signal(t1, y1, grid)
    y2i = _interp_signal(t2, y2, grid)

    return bool(np.allclose(y1i, y2i, rtol=rtol, atol=atol))


def _prepare_time_signal(t, y, *, axis, duplicate, time_tol):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    if t.ndim != 1:
        raise ValueError("time array must be 1D")

    if y.shape[axis] != len(t):
        raise ValueError(
            f"time length {len(t)} does not match signal shape {y.shape} "
            f"on axis {axis}"
        )

    if not np.all(np.isfinite(t)):
        raise ValueError("time array contains NaN or Inf")

    if not np.all(np.isfinite(y)):
        raise ValueError("signal array contains NaN or Inf")

    # Move time axis to the last axis.
    y = np.moveaxis(y, axis, -1)

    # Sort by time.
    order = np.argsort(t)
    t = t[order]
    y = y[..., order]

    # Collapse duplicate or almost-duplicate times.
    t_new = []
    y_new = []

    i = 0
    while i < len(t):
        j = i + 1

        while j < len(t) and abs(t[j] - t[i]) <= time_tol:
            j += 1

        if j - i > 1:
            if duplicate == "error":
                raise ValueError(f"duplicate time value near t={t[i]}")
            elif duplicate == "first":
                idx = i
            elif duplicate == "last":
                idx = j - 1
            else:
                raise ValueError("duplicate must be 'last', 'first', or 'error'")
        else:
            idx = i

        t_new.append(t[idx])
        y_new.append(y[..., idx])
        i = j

    t = np.asarray(t_new)
    y = np.stack(y_new, axis=-1)

    if np.any(np.diff(t) <= 0):
        raise ValueError("time array must be strictly increasing after duplicate handling")

    return t, y


def _interp_signal(t, y, grid):
    """
    Interpolate a signal whose time axis is the last axis.
    """
    if y.ndim == 1:
        return np.interp(grid, t, y)

    flat = y.reshape((-1, y.shape[-1]))

    interpolated = np.vstack([
        np.interp(grid, t, row)
        for row in flat
    ])

    return interpolated.reshape(y.shape[:-1] + (len(grid),))
