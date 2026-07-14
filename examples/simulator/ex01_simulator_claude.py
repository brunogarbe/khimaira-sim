"""
Example -- SimulatorClaude: simulation without scipy
====================================================

# THE MODEL
    Three workloads, each exercising a different part of the scipy-free
    integration stack implemented in khimsim.simulator_claude:

    1. A damped harmonic oscillator (closed-form solution) integrated by
       the from-scratch adaptive Dormand-Prince RK45 -- and, as a parity
       check, by the ordinary scipy-backed Simulator on the same model.
    2. The same problem under the fixed-step "Euler" and "RK4"
       methods at several step sizes, measuring each method's ORDER OF
       CONVERGENCE from the error-vs-step slope.
    3. A bouncing ball -- terminal zero-crossing events located by the
       module's own Brent root finder on its cubic-Hermite dense output.

# WHY IT MATTERS
    SimulatorClaude is a drop-in replacement for Simulator whose entire
    numerical path -- integrator, error control, dense output, event root
    finding, and (via ClaudeAlgebraicSolver) algebraic-loop resolution --
    is implemented in plain numpy. Everything else (run(), record=...,
    SimulationResult, clocks/regions, the hybrid event loop) is the same
    engine, reached through the pluggable Solver interface. Uses: running
    khimsim where scipy is unavailable, controlling the integration
    algorithm end to end, and teaching -- the classic textbook methods
    are here in readable form, and this example VERIFIES their textbook
    properties (Euler converges at O(h), RK4 at O(h^4)).

# HOW IT IS SOLVED
    sim = SimulatorClaude(sys)                  # adaptive RK45 (default)
    sim = SimulatorClaude(sys, method="RK4")    # fixed step = dt_max
    sim = SimulatorClaude(sys, method="Euler")

# VERIFICATION (analytic)
    * RK45 trajectory vs the closed-form oscillator response (< 1e-6),
      and vs the scipy-backed Simulator on the same model (< 1e-5).
    * Measured convergence slopes: Euler ~ 1, RK4 ~ 4.
    * Ball impact times vs the closed-form schedule (< 1e-6).
"""

import argparse
from pathlib import Path
import numpy as np
from khimsim import Block, System, Simulator, SimulatorClaude, StateSpace
from khimsim.auxiliar import check_signal_similarity


# --------------------------------------------------------------------------
# 1. adaptive RK45 on a smooth problem with a closed-form answer
# --------------------------------------------------------------------------
WN, ZETA, X0 = 2.0, 0.1, 1.0


def build_oscillator():
    A = [[0.0, 1.0], [-(WN**2), -2 * ZETA * WN]]
    sys = System()
    osc = sys.add(
        StateSpace(
            A,
            [[0.0], [0.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0], [0.0]],
            x0=[X0, 0.0],
            name="osc",
        )
    )
    return sys, osc


def oscillator_exact(t):
    wd = WN * np.sqrt(1 - ZETA**2)
    env = X0 * np.exp(-ZETA * WN * t)
    return env * (np.cos(wd * t) + (ZETA * WN / wd) * np.sin(wd * t))


# --------------------------------------------------------------------------
# 3. hybrid: bouncing ball (events without scipy)
# --------------------------------------------------------------------------
class Ball(Block):
    def __init__(self, h0=1.0, e=0.8, g=9.81):
        self.e, self.g, self.stopped = e, g, False
        super().__init__(
            num_outputs=2,
            num_states=2,
            name="ball",
            outputs=[("height", "m"), ("velocity", "m/s")],
        )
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


def create_system_and_simulate(show_plot=False):
    # ---- 1. drop-in parity + analytic accuracy (adaptive RK45) -------------
    sys_c, osc_c = build_oscillator()
    res_c = SimulatorClaude(sys_c).run(0.0, 15.0, dt_max=0.02)

    assert check_signal_similarity(
        res_c.t, res_c[osc_c][0], res_c.t, oscillator_exact(res_c.t), atol=1e-6
    ), "ClaudeRK45 deviates from closed-form oscillator response"

    sys_s, osc_s = build_oscillator()
    res_s = Simulator(sys_s).run(0.0, 15.0, dt_max=0.02)  # scipy-backed
    x_scipy = np.interp(res_c.t, res_s.t, res_s[osc_s][0])

    assert check_signal_similarity(
        res_c.t, res_c[osc_c][0], res_c.t, x_scipy, atol=1e-5
    ), "ClaudeRK45 deviates from scipy Simulator response"

    # ---- 2. fixed-step methods: measure the convergence order --------------
    orders = {}
    errors = {}
    steps = {"Euler": [0.02, 0.01, 0.005], "RK4": [0.2, 0.1, 0.05]}
    for method, hs in steps.items():
        errs = []
        for h in hs:
            sys_m, osc_m = build_oscillator()
            res = SimulatorClaude(sys_m, method=method).run(0.0, 5.0, dt_max=h)
            errs.append(np.max(np.abs(res[osc_m][0] - oscillator_exact(res.t))))
        slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]
        orders[method], errors[method] = slope, errs
        print(
            f"{method:5s}: errors {['%.2e' % e for e in errs]} "
            f"-> measured order {slope:.2f}"
        )
    assert abs(orders["Euler"] - 1.0) < 0.25, "Euler must converge at O(h)"
    assert abs(orders["RK4"] - 4.0) < 0.6, "RK4 must converge at O(h^4)"

    # ---- 3. events: bouncing ball, Brent + Hermite dense output ------------
    h0, e, g, T = 1.0, 0.8, 9.81, 3.5
    sys_b = System()
    ball = sys_b.add(Ball(h0=h0, e=e, g=g))
    res_b = SimulatorClaude(sys_b).run(0.0, T, dt_max=0.005)

    t1 = np.sqrt(2 * h0 / g)
    t_impacts = [t1]
    while True:
        t_next = t_impacts[-1] + 2 * t1 * e ** len(t_impacts)
        if t_next > T:
            break
        t_impacts.append(t_next)
    t_events = [te for te, blk, name in res_b.events if name == "impact"]

    assert check_signal_similarity(
        t_events, t_events, t_impacts, t_impacts, atol=1e-6
    ), "ball impact times deviate from analytical schedule"
    assert np.min(res_b[ball][0]) > -1e-7

    _plot(steps, errors, res_b, ball, t_events, show_plot)
    print("-- all assertions passed --")


def _plot(steps, errors, res_b, ball, t_events, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for method, hs in steps.items():
        ax1.loglog(hs, errors[method], "o-", label=f"{method} (measured)")
    for order, style in [(1, ":"), (4, "--")]:
        h = np.array([0.005, 0.2])
        ax1.loglog(
            h,
            errors["RK4"][-1] * (h / 0.05) ** order,
            "k" + style,
            lw=1,
            label=f"O(h^{order}) reference",
        )
    ax1.set_xlabel("step size h")
    ax1.set_ylabel("max error")
    ax1.set_title("fixed-step convergence orders")
    ax1.legend(fontsize=8)

    ax2.plot(res_b.t, res_b[ball][0], label="height")
    for te in t_events:
        ax2.axvline(te, color="0.85", lw=0.8, zorder=0)
    ax2.set_xlabel("t [s]")
    ax2.set_title("events without scipy")
    ax2.legend()

    if show_plot:
        plt.show()
    else:
        source_file = Path(__file__).resolve()
        image_file = source_file.with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    # Initialize the parser
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")

    # Enable the gui plot (default is to save plot in a png file)
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")

    # Parse command line inputs
    args = parser.parse_args()

    # Simulate the system
    create_system_and_simulate(show_plot=args.show)
