"""
SimulatorClaude: a Simulator that owes nothing to scipy.

Same aim and interface as khimsim.Simulator, but every numerical routine
that Simulator borrows from scipy is implemented here from scratch:

* ClaudeSolver          -- ODE integration backend:
                             "RK45"  adaptive Dormand-Prince 5(4) with
                                     PI-free step control (default)
                             "RK4"   classic fixed-step Runge-Kutta
                             "Euler" fixed-step forward Euler
                           with cubic-Hermite dense output and full
                           solve_ivp-compatible EVENT semantics (terminal
                           events, direction filters, root location).
* brentq                -- Brent's method root finder (event location).
* ClaudeAlgebraicSolver -- damped-Newton resolver for algebraic loops
                           (numpy only), a drop-in for the default
                           fsolve-based one:
                               System(algebraic_solver=ClaudeAlgebraicSolver())

SimulatorClaude subclasses Simulator, so the hybrid region/clock/event
engine loop is shared -- that loop contains no scipy calls; scipy enters
only through the default ScipySolver backend, which this module replaces.

Usage is identical to Simulator:

    sim = SimulatorClaude(sys)                    # adaptive RK45
    res = sim.run(0.0, 10.0, dt_max=0.01)
    sim = SimulatorClaude(sys, method="RK4")      # fixed step = dt_max
"""
import numpy as np

from .core import AlgebraicSolver, AlgebraicLoopError, Simulator, Solver, \
    SolverResult

_EPS = float(np.finfo(float).eps)


# ==============================================================================
# Brent's method (root finding for event location)
# ==============================================================================
def brentq(f, a, b, xtol=4 * _EPS, rtol=4 * _EPS, maxiter=100):
    """Find a root of f in [a, b] by Brent's method (inverse-quadratic /
    secant steps safeguarded by bisection). f(a) and f(b) must not have
    the same strict sign."""
    fa, fb = f(a), f(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0.0:
        raise ValueError("f(a) and f(b) must have different signs")

    c, fc = a, fa
    d = e = b - a
    for _ in range(maxiter):
        if fb * fc > 0.0:
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 0.5 * xtol + rtol * abs(b)
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0.0:
            return b
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            # try inverse quadratic interpolation / secant
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a, fa = b, fb
        b += d if abs(d) > tol1 else (tol1 if xm > 0 else -tol1)
        fb = f(b)
    return b


# ==============================================================================
# Dense output: cubic Hermite interpolant over one accepted step
# ==============================================================================
def _hermite(t0, y0, f0, t1, y1, f1):
    """C1 interpolant matching value and slope at both step ends. Its
    interior error is O(h^4), far below event-location tolerances for
    solver-sized steps."""
    h = t1 - t0

    def sol(t):
        x = (t - t0) / h
        x2 = x * x
        x3 = x2 * x
        return ((2 * x3 - 3 * x2 + 1) * y0 + (x3 - 2 * x2 + x) * h * f0
                + (-2 * x3 + 3 * x2) * y1 + (x3 - x2) * h * f1)
    return sol


# ==============================================================================
# Dormand-Prince 5(4) tableau (the classic RK45 pair, FSAL)
# ==============================================================================
_DP_C = (1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0)
_DP_A = (
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
)
_DP_B = np.array([35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84])
#: 5th-order minus embedded 4th-order weights (error estimator)
_DP_E = np.array([71 / 57600, 0.0, -71 / 16695, 71 / 1920,
                  -17253 / 339200, 22 / 525, -1 / 40])

_SAFETY = 0.9
_MIN_FACTOR = 0.2
_MAX_FACTOR = 10.0
_ERR_EXPONENT = -0.2                      # -1 / (4 + 1)


def _rms_norm(v):
    return float(np.sqrt(np.mean(v * v))) if v.size else 0.0


def _initial_step(fun, t0, y0, f0, t_bound, max_step, rtol, atol):
    """Hairer's starting-step heuristic (as used by solve_ivp)."""
    if y0.size == 0:
        return t_bound - t0
    scale = atol + np.abs(y0) * rtol
    d0 = _rms_norm(y0 / scale)
    d1 = _rms_norm(f0 / scale)
    h0 = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
    y1 = y0 + h0 * f0
    f1 = fun(t0 + h0, y1)
    d2 = _rms_norm((f1 - f0) / scale) / h0
    if d1 <= 1e-15 and d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max(d1, d2)) ** 0.2
    return min(100 * h0, h1, t_bound - t0, max_step)


# ==============================================================================
# The scipy-free Solver backend
# ==============================================================================
class ClaudeSolver(Solver):
    """
    ODE integration backend implemented from scratch (numpy only).

    method : "RK45"  adaptive Dormand-Prince 5(4), FSAL, error-controlled
                     steps (rtol/atol) -- the default, equivalent in use
                     to ScipySolver's default;
             "RK4" / "Euler"  fixed-step methods; the step is max_step
                     (i.e. Simulator.run's dt_max) or (t1-t0)/1000 when
                     dt_max is not given.
    rtol, atol : adaptive error control tolerances ("RK45" only).

    Event handling mirrors scipy.solve_ivp exactly -- sign-change
    detection between accepted steps (up = g0 <= 0 <= g1, down = g0 >= 0
    >= g1, filtered by each event's .direction), root location on the
    dense interpolant with Brent's method, stop at the earliest terminal
    root -- because the engine's hybrid loop and the mode-gated blocks
    were designed against those exact semantics.
    """

    def __init__(self, method="RK45", rtol=1e-8, atol=1e-10):
        method = method.upper()
        if method not in ("RK45", "RK4", "EULER"):
            raise ValueError(f"unknown method {method!r} "
                             f"(choose RK45, RK4 or Euler)")
        self.method = method
        self.rtol = rtol
        self.atol = atol

    # ---- single steps -------------------------------------------------------
    def _dp_step(self, fun, t, y, h, f0):
        """One Dormand-Prince step: returns (y_new, f_new, error_estimate);
        f_new is the FSAL stage, reusable as the next step's f0."""
        K = np.empty((7, y.size))
        K[0] = f0
        for i, (c, a_row) in enumerate(zip(_DP_C, _DP_A), start=1):
            K[i] = fun(t + c * h, y + h * (np.asarray(a_row) @ K[:i]))
        y_new = y + h * (_DP_B @ K[:6])
        K[6] = fun(t + h, y_new)
        err = h * (_DP_E @ K)
        return y_new, K[6], err

    def _fixed_step(self, fun, t, y, h, f0):
        if self.method == "EULER":
            y_new = y + h * f0
        else:                                        # classic RK4
            k1 = f0
            k2 = fun(t + h / 2, y + h / 2 * k1)
            k3 = fun(t + h / 2, y + h / 2 * k2)
            k4 = fun(t + h, y + h * k3)
            y_new = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y_new, fun(t + h, y_new)

    # ---- event helpers ------------------------------------------------------
    @staticmethod
    def _find_active(g_old, g_new, directions):
        active = []
        for i, (g0, g1) in enumerate(zip(g_old, g_new)):
            up = g0 <= 0.0 <= g1
            down = g0 >= 0.0 >= g1
            d = directions[i]
            if (up and d > 0) or (down and d < 0) or ((up or down) and d == 0):
                active.append(i)
        return active

    # ---- main driver ---------------------------------------------------------
    def integrate(self, fun, t_span, y0, events=None, max_step=np.inf) -> SolverResult:
        t0, t_bound = t_span
        y = np.array(y0, dtype=float).ravel()
        events = list(events) if events else []
        directions = [getattr(ev, "direction", 0) for ev in events]
        terminals = [bool(getattr(ev, "terminal", False)) for ev in events]

        ts = [t0]
        ys = [y.copy()]
        t_events = [[] for _ in events]
        y_events = [[] for _ in events]

        f = fun(t0, y)
        g_old = [float(ev(t0, y)) for ev in events]

        adaptive = self.method == "RK45"
        if adaptive:
            h = _initial_step(fun, t0, y, f, t_bound, max_step,
                              self.rtol, self.atol)
        else:
            h = max_step if np.isfinite(max_step) else (t_bound - t0) / 1000.0

        t = t0
        status = 0
        message = "The solver successfully reached the end of the "
        message += "integration interval."

        while t < t_bound:
            min_h = 10.0 * _EPS * max(abs(t), 1.0)
            if t_bound - t <= min_h:
                # the final step rarely lands exactly on t_bound in float
                # arithmetic; a sub-resolution leftover means we are DONE,
                # not failing (genuine error-control collapse is caught
                # inside the rejection loop below)
                break
            h = min(h, t_bound - t)

            # ---- take one (possibly retried) step --------------------------
            if adaptive:
                while True:
                    y_new, f_new, err = self._dp_step(fun, t, y, h, f)
                    scale = self.atol + self.rtol * np.maximum(np.abs(y),
                                                               np.abs(y_new))
                    err_norm = _rms_norm(err / scale)
                    if err_norm <= 1.0:
                        factor = (_MAX_FACTOR if err_norm == 0.0 else
                                  min(_MAX_FACTOR,
                                      _SAFETY * err_norm ** _ERR_EXPONENT))
                        h_next = min(h * factor, max_step)
                        break
                    h *= max(_MIN_FACTOR, _SAFETY * err_norm ** _ERR_EXPONENT)
                    if h < min_h:
                        return SolverResult(
                                t=np.array(ts), y=np.array(ys).T, status=-1,
                                success=False,
                                message=f"required step size fell below the "
                                        f"resolvable minimum at t={t:.6g}",
                                t_events=[np.array(l) for l in t_events],
                                y_events=[np.array(l) for l in y_events])
            else:
                y_new, f_new = self._fixed_step(fun, t, y, h, f)
                h_next = h

            t_new = t + h

            # ---- event detection on the accepted step -----------------------
            if events:
                dense = _hermite(t, y, f, t_new, y_new, f_new)
                g_new = [float(ev(t_new, y_new)) for ev in events]
                active = self._find_active(g_old, g_new, directions)
                if active:
                    roots = []
                    for i in active:
                        gi = events[i]
                        root = brentq(lambda tt: float(gi(tt, dense(tt))),
                                      t, t_new)
                        roots.append((root, i))
                    term_roots = [r for r, i in roots if terminals[i]]
                    t_stop = min(term_roots) if term_roots else None
                    for root, i in sorted(roots):
                        if t_stop is None or root <= t_stop + 1e-15:
                            t_events[i].append(root)
                            y_events[i].append(np.array(dense(root)))
                    if t_stop is not None:
                        y_stop = np.array(dense(t_stop))
                        ts.append(t_stop)
                        ys.append(y_stop)
                        status = 1
                        message = "A termination event occurred."
                        break
                g_old = g_new

            ts.append(t_new)
            ys.append(y_new.copy())
            t, y, f = t_new, y_new, f_new
            h = h_next

        return SolverResult(
                t=np.array(ts), y=np.array(ys).T, status=status,
                success=True, message=message,
                t_events=[np.array(l) for l in t_events],
                y_events=[np.array(l) for l in y_events])


# ==============================================================================
# scipy-free algebraic-loop resolver (optional; System uses fsolve by default)
# ==============================================================================
class ClaudeAlgebraicSolver(AlgebraicSolver):
    """
    Damped Newton iteration with a forward-difference Jacobian (numpy's
    linear solver only). Drop-in for the default fsolve-based resolver:

        sys = System(algebraic_solver=ClaudeAlgebraicSolver())
    """

    def __init__(self, tol=1e-10, maxiter=50, fd_eps=1e-8):
        self.tol = tol
        self.maxiter = maxiter
        self.fd_eps = fd_eps

    def solve(self, residual, y0):
        y = np.atleast_1d(np.array(y0, dtype=float))
        n = y.size
        for _ in range(self.maxiter):
            r = np.atleast_1d(np.asarray(residual(y), dtype=float))
            if np.max(np.abs(r)) < self.tol:
                return y
            J = np.empty((n, n))
            for j in range(n):
                step = self.fd_eps * max(1.0, abs(y[j]))
                yp = y.copy()
                yp[j] += step
                J[:, j] = (np.atleast_1d(residual(yp)) - r) / step
            try:
                dy = np.linalg.solve(J, -r)
            except np.linalg.LinAlgError:
                raise AlgebraicLoopError(
                        "algebraic loop Jacobian is singular")
            # damped line search: halve until the residual improves
            r_norm = np.max(np.abs(r))
            alpha = 1.0
            for _ in range(30):
                y_try = y + alpha * dy
                r_try = np.max(np.abs(np.atleast_1d(residual(y_try))))
                if r_try < r_norm:
                    break
                alpha *= 0.5
            else:
                raise AlgebraicLoopError(
                        "algebraic loop failed to converge "
                        "(Newton step cannot reduce the residual)")
            y = y + alpha * dy
        r = np.max(np.abs(np.atleast_1d(residual(y))))
        if r < self.tol * 1e3:            # accept near-converged
            return y
        raise AlgebraicLoopError(
                f"algebraic loop failed to converge "
                f"(max|residual|={r:.3g} after {self.maxiter} iterations)")


# ==============================================================================
# The Simulator
# ==============================================================================
class SimulatorClaude(Simulator):
    """
    Drop-in replacement for Simulator whose integration path uses NO scipy:
    the adaptive RK45 integrator, dense output, event root finding and
    (optionally, via ClaudeAlgebraicSolver on the System) algebraic-loop
    resolution are all implemented in this module.

    Parameters mirror Simulator:
    ----------
    system : System (compiled or not -- run() compiles if needed)
    solver : a Solver instance; defaults to ClaudeSolver(method, rtol, atol)
    method : "RK45" (adaptive, default), "RK4" or "Euler" (fixed step)
    rtol, atol : forwarded to the default ClaudeSolver

    Everything else -- run(), record=..., SimulationResult, the hybrid
    region/clock/event loop, the no-states sampled path -- is inherited
    unchanged from Simulator (that machinery is scipy-free; scipy enters
    Simulator only through its default ScipySolver backend, which this
    class swaps out).
    """

    def __init__(self,
                 system,
                 solver=None,
                 method: str = "RK45",
                 rtol: float = 1e-8,
                 atol: float = 1e-10):
        super().__init__(system,
                         solver=solver or ClaudeSolver(method=method,
                                                       rtol=rtol, atol=atol))
