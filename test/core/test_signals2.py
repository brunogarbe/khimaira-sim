import numpy as np


def signals_similar(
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

    t1, y1 = _prepare_time_signal(
        t1, y1, axis=axis, duplicate=duplicate, time_tol=time_tol
    )
    t2, y2 = _prepare_time_signal(
        t2, y2, axis=axis, duplicate=duplicate, time_tol=time_tol
    )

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
            f"time length {len(t)} does not match signal shape {y.shape} on axis {axis}"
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
        raise ValueError(
            "time array must be strictly increasing after duplicate handling"
        )

    return t, y


def _interp_signal(t, y, grid):
    """
    Interpolate a signal whose time axis is the last axis.
    """
    if y.ndim == 1:
        return np.interp(grid, t, y)

    flat = y.reshape((-1, y.shape[-1]))

    interpolated = np.vstack([np.interp(grid, t, row) for row in flat])

    return interpolated.reshape(y.shape[:-1] + (len(grid),))


def test_signal_simulation():
    t_expected = np.linspace(0, 10, 1001)
    y_expected = np.sin(t_expected)

    t_sim = np.linspace(0, 10, 137)
    y_sim = np.sin(t_sim)  # + 1e-7 * np.random.randn(len(t_sim))

    assert signals_similar(
        t_expected,
        y_expected,
        t_sim,
        y_sim,
        rtol=1e-3,
        atol=1e-3,
    )
