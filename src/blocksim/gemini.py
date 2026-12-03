"""
A second, self-contained simulator, kept as a cross-check.

`SimulatorGemini` integrates a compiled `System` using its own
fixed-structure Runge-Kutta 4(5) stepper, its own Newton solver for
algebraic loops, and its own region loop -- sharing nothing with
`blocksim.core.ScipySolver` but the `System` it is given and the
`SimulationResult` it returns.

Why keep a second one
---------------------
Because a simulator that only ever agrees with itself proves nothing.
Everything in `core` -- the evaluation order, the loop condensation, the
scheduler's region boundaries -- is exercised from a completely different
integration path here, and the two are compared in
`test/simulator/test_gemini.py`.

`blocksim.simulator_claude` is a third, on the same principle and with its
own `test_simulator_claude.py`. Three implementations is not
redundancy: a defect in the shared part shows up as all three agreeing on
a wrong answer, and a defect in one integrator shows up as disagreement.
Only the second kind is easy to find, which is what these are for.

It is deliberately simpler than the scipy path: no stiff methods, no
dense output, no event location, no sparsity. Use `Simulator` for real
work. Use this when the question is whether `Simulator` is right.
"""

import numpy as np
from .core import SimulationResult, Scheduler, StopSimulation
from ._logging import get_logger

__all__ = [
    "GeminiAlgebraicSolver",
    "GeminiSolverResult",
    "SimulatorGemini",
    "fsolve_gemini",
    "integrate_gemini",
    "rk45_step",
]

logger = get_logger("gemini")


def fsolve_gemini(func, x0, xtol=1e-10, maxfev=400, ftol=1e-8):
    """
    Pure-Python Newton-Raphson solver for non-linear systems of equations.
    """
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    if n == 0:
        return x

    for _ in range(maxfev):
        f = func(x)
        f_norm = np.max(np.abs(f))
        if f_norm < ftol:
            return x

        # Compute numerical Jacobian
        J = np.zeros((n, n))
        eps = 1e-8
        for j in range(n):
            x_eps = x.copy()
            x_eps[j] += eps
            f_eps = func(x_eps)
            J[:, j] = (f_eps - f) / eps

        # Solve J * dx = -f
        try:
            dx = np.linalg.solve(J + 1e-12 * np.eye(n), -f)
        except np.linalg.LinAlgError:
            dx = np.linalg.pinv(J) @ (-f)

        x += dx
        if np.max(np.abs(dx)) < xtol:
            return x

    return x


def rk45_step(fun, t, y, dt):
    """
    Single step of Runge-Kutta-Fehlberg 4(5) (RK45) adaptive time integrator.
    """
    c = [0.0, 1 / 4, 3 / 8, 12 / 13, 1.0, 1 / 2]
    a2 = [1 / 4]
    a3 = [3 / 32, 9 / 32]
    a4 = [1932 / 2197, -7200 / 2197, 7296 / 2197]
    a5 = [439 / 216, -8, 3680 / 513, -845 / 4104]
    a6 = [-8 / 27, 2, -3544 / 2565, 1859 / 4104, -11 / 40]

    b = [25 / 216, 0.0, 1408 / 2565, 2197 / 4104, -1 / 5, 0.0]
    b_hat = [16 / 135, 0.0, 6656 / 12825, 28561 / 56430, -9 / 50, 2 / 55]

    k1 = fun(t, y)
    k2 = fun(t + c[1] * dt, y + dt * (a2[0] * k1))
    k3 = fun(t + c[2] * dt, y + dt * (a3[0] * k1 + a3[1] * k2))
    k4 = fun(t + c[3] * dt, y + dt * (a4[0] * k1 + a4[1] * k2 + a4[2] * k3))
    k5 = fun(
        t + c[4] * dt, y + dt * (a5[0] * k1 + a5[1] * k2 + a5[2] * k3 + a5[3] * k4)
    )
    k6 = fun(
        t + c[5] * dt,
        y + dt * (a6[0] * k1 + a6[1] * k2 + a6[2] * k3 + a6[3] * k4 + a6[4] * k5),
    )

    y4 = y + dt * (b[0] * k1 + b[2] * k3 + b[3] * k4 + b[4] * k5)
    y5 = y + dt * (
        b_hat[0] * k1 + b_hat[2] * k3 + b_hat[3] * k4 + b_hat[4] * k5 + b_hat[5] * k6
    )

    return y4, y5


class GeminiSolverResult:
    def __init__(self, t, y, status, success, t_events, y_events, message="Success"):
        self.t = np.array(t)
        self.y = np.array(y).T
        self.status = status
        self.success = success
        self.message = message
        self.t_events = [np.array(te) for te in t_events]
        self.y_events = [np.array(ye) for ye in y_events]


def integrate_gemini(
    fun, t_span, y0, events=None, max_step=np.inf, rtol=1e-8, atol=1e-10
):
    """
    Pure-Python RK45 time integrator with event detection and bisection search.
    """
    t_start, t_final = t_span
    t = t_start
    y = np.asarray(y0, dtype=float).copy()

    t_hist = [t]
    y_hist = [y.copy()]

    dt = 1e-3 if max_step == np.inf else min(1e-3, max_step)
    status = 0
    t_events = [[] for _ in range(len(events))] if events else []
    y_events = [[] for _ in range(len(events))] if events else []

    while t < t_final:
        if t + dt > t_final:
            dt = t_final - t

        y4, y5 = rk45_step(fun, t, y, dt)
        error = np.max(np.abs(y5 - y4))
        scale = atol + rtol * np.max(np.abs(y))

        if error <= scale or dt < 1e-12:
            t_next = t + dt
            y_next = y5

            if events:
                event_triggered = False
                event_times = []
                for i, ev_fn in enumerate(events):
                    val_curr = ev_fn(t, y)
                    val_next = ev_fn(t_next, y_next)

                    direction = getattr(ev_fn, "direction", 0)
                    crossing = False
                    if val_curr * val_next <= 0.0:
                        if direction == 0:
                            crossing = True
                        elif direction > 0 and val_curr < 0.0 <= val_next:
                            crossing = True
                        elif direction < 0 and val_curr > 0.0 >= val_next:
                            crossing = True

                    if crossing:
                        ta, tb = t, t_next
                        ya, yb = y, y_next
                        val_a = val_curr
                        for _ in range(50):
                            tm = 0.5 * (ta + tb)
                            ym = ya + (yb - ya) * ((tm - ta) / (tb - ta))
                            val_m = ev_fn(tm, ym)
                            if abs(val_m) < 1e-12 or abs(tb - ta) < 1e-12:
                                break
                            if val_a * val_m <= 0.0:
                                tb = tm
                                yb = ym
                            else:
                                ta = tm
                                ya = ym
                                val_a = val_m
                        event_times.append((tm, ym, i))
                        event_triggered = True

                if event_triggered:
                    tm, ym, event_idx = min(event_times, key=lambda x: x[0])
                    t_next = tm
                    y_next = ym

                    t_events[event_idx].append(t_next)
                    y_events[event_idx].append(y_next.copy())

                    t_hist.append(t_next)
                    y_hist.append(y_next.copy())
                    status = 1
                    break

            t = t_next
            y = y_next
            t_hist.append(t)
            y_hist.append(y.copy())

            if error > 0:
                dt_new = 0.84 * dt * (scale / error) ** 0.25
                dt = min(max_step, max(1e-6, min(dt_new, 4.0 * dt)))
            else:
                dt = min(max_step, 4.0 * dt)
        else:
            dt_new = 0.84 * dt * (scale / error) ** 0.25
            dt = max(1e-6, min(dt_new, 0.5 * dt))

    return GeminiSolverResult(t_hist, y_hist, status, True, t_events, y_events)


class GeminiAlgebraicSolver:
    def solve(self, residual, y0):
        return fsolve_gemini(residual, y0)


class SimulatorGemini:
    """
    Pure-Python/Numpy simulator matching Simulator class interface.
    Performs simulations without utilizing Scipy.
    """

    EVENT_TOL = 1e-9
    TIME_TOL = 1e-9

    def __init__(self, system, solver=None, method="RK45", rtol=1e-8, atol=1e-10):
        self.system = system
        self.rtol = rtol
        self.atol = atol

    def run(self, t_start=0.0, t_final=10.0, dt_max=np.inf):
        if not self.system.block_order:
            self.system.compile()

        old_solver = self.system.algebraic_solver
        self.system.algebraic_solver = GeminiAlgebraicSolver()
        try:
            if self.system.total_num_states == 0:
                t, y = self.simulate_nostates(self.system, t_start, t_final, dt_max)
            else:
                t, y = self.simulate_scipy(self.system, t_start, t_final, dt_max)
            return SimulationResult(
                t, y, self.system, events=getattr(self, "events_log", [])
            )
        finally:
            self.system.algebraic_solver = old_solver

    def simulate_nostates(self, sys, t_start, t_final, dt_max):
        dt = dt_max if np.isfinite(dt_max) else (t_final - t_start) / 1000.0
        X_null = np.array([])

        scheduler = Scheduler()
        scheduler.clocks = list(sys.clocks)
        regions = scheduler.get_regions(t_start=t_start, t_end=t_final)

        all_events = sys.get_events_list()
        prev_vals = [None] * len(all_events)
        events_log = []

        t_array = np.empty(0)
        y_array = np.empty((sys.total_num_outputs, 0))

        sys.initialize()
        try:
            for region in regions:
                for clk in region.clock_handlers:
                    sys.update_blocks(clk.blocks, region.t_start, X_null)
                    clk.call_handlers(region.t_start)
                grid = np.arange(region.t_start, region.t_final, dt)
                for t_cur in grid:
                    for i, ((blk, data, eh), ev_fn) in enumerate(
                        zip(sys.events_spec, all_events)
                    ):
                        value = ev_fn(t_cur, X_null)
                        prev = prev_vals[i]
                        prev_vals[i] = value
                        if prev is None:
                            continue
                        rising = prev < 0.0 <= value
                        falling = prev > 0.0 >= value
                        if not (
                            (eh.direction >= 0 and rising)
                            or (eh.direction <= 0 and falling)
                        ):
                            continue
                        out = sys._compute_outputs(t_cur, X_null)
                        u = sys._local_input(data, out)
                        eh.handler(t_cur, [], None, u)
                        events_log.append((t_cur, blk.name, eh.name))
                        prev_vals[i] = ev_fn(t_cur, X_null)
                    Y_cur = sys.output(t_cur, X_null)
                    t_array = np.append(t_array, t_cur)
                    y_array = np.append(
                        y_array, Y_cur.reshape((sys.total_num_outputs, 1)), axis=1
                    )
        except StopSimulation:
            pass
        sys.finish()
        self.events_log = events_log
        return t_array, y_array

    def simulate_scipy(self, sys, t_start, t_final, dt_max):
        logger.debug("START simulate_scipy()")

        t_array = np.empty(0)
        x_array = np.empty((sys.total_num_states, 0))
        y_array = np.empty((sys.total_num_outputs, 0))
        events_log = []

        X_initial = sys.initial()

        scheduler = Scheduler()
        scheduler.clocks = list(sys.clocks)
        regions = scheduler.get_regions(t_start=t_start, t_end=t_final)
        all_events = sys.get_events_list()

        def append_solution(sol):
            num_samples = sol.y.shape[1]
            y_sol = np.empty((sys.total_num_outputs, num_samples))
            for i in range(num_samples):
                y_sol[:, i] = sys.output(sol.t[i], sol.y[:, i])
            nonlocal t_array, x_array, y_array
            t_array = np.append(t_array, sol.t)
            x_array = np.append(x_array, sol.y, axis=1)
            y_array = np.append(y_array, y_sol, axis=1)

        sys.initialize()
        try:
            for region in regions:
                logger.debug("REGION %s %s", region.t_start, region.t_final)
                for clk in region.clock_handlers:
                    logger.debug("UPDATE")
                    sys.update_blocks(clk.blocks, region.t_start, X_initial)
                    clk.call_handlers(region.t_start)

                logger.debug("SOLVE")
                t_cur = region.t_start
                stalled = 0
                while t_cur < region.t_final - self.TIME_TOL:
                    t_before = t_cur
                    sol = integrate_gemini(
                        sys.derivative,
                        (t_cur, region.t_final),
                        X_initial,
                        events=all_events or None,
                        max_step=dt_max,
                        rtol=self.rtol,
                        atol=self.atol,
                    )

                    if not sol.success:
                        raise RuntimeError(
                            f"integration failed at t={t_cur}: {sol.message}"
                        )

                    logger.debug("APPEND. status %s", sol.status)
                    append_solution(sol)
                    t_cur = sol.t[-1]
                    X_initial = sol.y[:, -1].copy()

                    if sol.status == 1:
                        if sol.t[-1] - t_before < self.TIME_TOL:
                            stalled += 1
                            if stalled > 50:
                                raise RuntimeError(
                                    f"event re-fires without time progress at t={t_cur:.6g} "
                                    f"(Zeno behaviour or event function stuck at zero)"
                                )
                        else:
                            stalled = 0

                        t_hits = [te[0] for te in sol.t_events if len(te)]
                        t_event = min(t_hits)
                        for te, ye in zip(sol.t_events, sol.y_events):
                            if len(te) and abs(te[0] - t_event) < 1e-12:
                                X_initial = ye[0].copy()
                        t_cur = float(t_event)

                        logger.debug("EVENT t_cur %s %s", t_cur, sol.t_events)

                        out = sys._compute_outputs(t_cur, X_initial)
                        for (blk, data, eh), ev_fn in zip(sys.events_spec, all_events):
                            logger.debug("HANDLER %s %s", blk.name, ev_fn)
                            value = ev_fn(t_cur, X_initial)
                            if (
                                np.isclose(value, 0.0, atol=self.EVENT_TOL * 1e3)
                                or abs(value) < 1e-6
                            ):
                                u = sys._local_input(data, out)
                                xb = (
                                    X_initial[data.state_index]
                                    if data.model.has_states
                                    else []
                                )
                                ret = eh.handler(t_cur, xb, None, u)
                                if ret is not None and data.model.has_states:
                                    X_initial[data.state_index] = ret
                                events_log.append((t_cur, blk.name, eh.name))

                        y_post = sys.output(t_cur, X_initial)
                        t_array = np.append(t_array, t_cur)
                        x_array = np.append(x_array, X_initial.reshape(-1, 1), axis=1)
                        y_array = np.append(y_array, y_post.reshape(-1, 1), axis=1)
        except StopSimulation:
            pass
        sys.finish()

        logger.debug("END simulate_scipy()")
        self.events_log = events_log
        return t_array, y_array
