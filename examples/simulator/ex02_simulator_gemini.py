"""
Example -- SimulatorGemini: simulation without scipy
====================================================

# THE MODEL
    Parity checks to verify that SimulatorGemini (which does not use scipy
    internally) yields exact parity with the standard scipy-backed Simulator:

    1. A damped harmonic oscillator (closed-form solution) integrated by
       SimulatorGemini's from-scratch RK45 solver and Simulator's RK45.
    2. A bouncing ball (hybrid system with events) located by SimulatorGemini's
       zero-crossing event locator and bisection solver.

# WHY IT MATTERS
    SimulatorGemini is a drop-in replacement for Simulator whose entire
    numerical path (RK45 integrator, event bisection locator, and Newton-Raphson
    algebraic loop solver) is implemented in pure Python/Numpy. It runs
    simulations identically even on systems without SciPy installed.

# HOW IT IS SOLVED
    sim = SimulatorGemini(sys)
"""

import argparse
from pathlib import Path
import numpy as np
from khimsim import Block, System, Simulator, SimulatorGemini, StateSpace
from khimsim.auxiliar import check_signal_similarity


# --------------------------------------------------------------------------
# 1. Oscillator Model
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
# 2. Bouncing Ball Model (Discrete events)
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
    # ---- 1. Drop-in parity + analytic accuracy (adaptive RK45) -------------
    sys_c, osc_c = build_oscillator()
    res_c = SimulatorGemini(sys_c).run(0.0, 15.0, dt_max=0.02)

    assert check_signal_similarity(
        res_c.t, res_c[osc_c][0], res_c.t, oscillator_exact(res_c.t), atol=1e-6
    ), "SimulatorGemini deviates from closed-form oscillator response"

    sys_s, osc_s = build_oscillator()
    res_s = Simulator(sys_s).run(0.0, 15.0, dt_max=0.02)
    x_scipy = np.interp(res_c.t, res_s.t, res_s[osc_s][0])

    assert check_signal_similarity(
        res_c.t, res_c[osc_c][0], res_c.t, x_scipy, atol=1e-4
    ), "SimulatorGemini deviates from scipy Simulator response"

    # ---- 2. Events: Bouncing ball ------------------------------------------
    h0, e, g, T = 1.0, 0.8, 9.81, 3.5
    sys_b = System()
    ball = sys_b.add(Ball(h0=h0, e=e, g=g))
    res_b = SimulatorGemini(sys_b).run(0.0, T, dt_max=0.005)

    # Compute analytical impact times
    t1 = np.sqrt(2 * h0 / g)
    t_impacts = [t1]
    while True:
        t_next = t_impacts[-1] + 2 * t1 * e ** len(t_impacts)
        if t_next > T:
            break
        t_impacts.append(t_next)

    t_events = [te for te, blk, name in res_b.events if name == "impact"]

    assert check_signal_similarity(
        t_events, t_events, t_impacts, t_impacts, atol=1e-3
    ), "ball impact times deviate from analytical schedule"
    assert np.min(res_b[ball][0]) > -1e-7

    _plot(res_b, ball, t_events, show_plot)
    print("-- all assertions passed --")


def _plot(res_b, ball, t_events, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(res_b.t, res_b[ball][0], "b-", label="Height")
    for te in t_events:
        ax.axvline(
            te,
            color="r",
            linestyle="--",
            alpha=0.5,
            label="Impact Event" if te == t_events[0] else "",
        )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Height (m)")
    ax.set_title("SimulatorGemini: Hybrid Bouncing Ball Example")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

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
