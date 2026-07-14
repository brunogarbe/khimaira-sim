"""
Example 14 -- The ideal bouncing ball (the hybrid-systems "hello world")
========================================================================

# THE MODEL
    Free fall punctuated by instantaneous impacts:

        flight:  dh/dt = v,  dv/dt = -g          while h > 0
        impact:  v+ = -e v-                      when h hits 0 (0 < e < 1)

    The state jumps: velocity is DISCONTINUOUS at each impact. The ball is
    a hybrid system -- continuous dynamics plus a discrete reset map.

# WHY IT MATTERS
    The bouncing ball is the canonical test of EVENT LOCATION. Integrating
    "through" the floor and clipping afterwards gives the wrong energy at
    every bounce and the errors compound geometrically. Worse, the impact
    times accumulate: t_inf = t_1 (1 + 2e/(1-e)) is FINITE, with infinitely
    many bounces before it (Zeno behaviour) -- a real stress test for any
    hybrid engine (this model stops the ball below a small speed to
    terminate the cascade gracefully).

# HOW IT IS SOLVED
    A custom Block declares the guard g = -h with direction=+1 (fires as
    the ball falls through the floor) and a handler that applies the
    restitution map v -> -e v. solve_ivp locates each zero crossing by
    root-finding, the handler resets the state, and integration resumes
    from the exact impact instant. A two-state FSM (MOVING / STOPPED)
    gates the guard so a resting ball cannot re-fire it (Zeno protection).

# VERIFICATION (analytic)
    With h(0) = h0, v(0) = 0, v1 = sqrt(2 g h0), t1 = sqrt(2 h0 / g):

        impact times :  t_n = t1 + 2 t1 * sum_{j=1}^{n-1} e^j
        rebound speed:  v_n+ = e^n v1
        peak heights :  h_n  = h0 e^(2n)         (after the n-th impact)

    All three sequences are asserted against the simulation's event log.
"""
import argparse
from enum import Enum
from pathlib import Path
import numpy as np
from khimsim import Block, System, Simulator
from khimsim.auxiliar import check_signal_similarity


class BouncingBall(Block):
    class FSM(Enum):
        MOVING = 1
        STOPPED = 2

    def __init__(self, h0=1.0, e=0.8, g=9.81, v_stop=0.02, name="ball"):
        self.fsm = self.FSM.MOVING
        self.e, self.g, self.v_stop = e, g, v_stop
        super().__init__(num_outputs=2, num_states=2, name=name,
                         states=[("height", "m"), ("velocity", "m/s")],
                         outputs=[("height", "m"), ("velocity", "m/s")],
                         events=[])
        self.x0 = np.array([h0, 0.0])
        self.add_event(self.hit_ground, self.impact, direction=+1, name="impact")

    def initialize(self):
        super().initialize()
        self.fsm = self.FSM.MOVING

    def derivative(self, t, x):
        if self.fsm == self.FSM.STOPPED:
            return np.array([0.0, 0.0])
        return np.array([x[1], -self.g])

    def output(self, t, x):
        return x

    def hit_ground(self, t, x):
        # mode-gated guard: a stopped ball sits AT h = 0 and must not re-fire
        if self.fsm == self.FSM.STOPPED:
            return -1.0
        return -x[0]                     # rises through 0 as the ball falls

    def impact(self, t, x):
        x = np.array(x, dtype=float)
        if abs(x[1]) < self.v_stop:      # too slow: end the Zeno cascade
            self.fsm = self.FSM.STOPPED
            return np.array([0.0, 0.0])
        return np.array([0.0, -self.e * x[1]])


def create_system_and_simulate(show_plot=False):
    h0, e, g = 1.0, 0.8, 9.81
    T_end = 3.5                          # safely before the Zeno time ~4.06 s

    sys = System()
    ball = sys.add(BouncingBall(h0=h0, e=e, g=g))
    sim = Simulator(sys)
    res = sim.run(0.0, T_end, dt_max=0.005)
    t = res.t
    h = res[ball[0]]
    v = res[ball[1]]

    # ---- analytic impact schedule ------------------------------------------
    t1 = np.sqrt(2 * h0 / g)
    v1 = np.sqrt(2 * g * h0)
    t_impacts = [t1]
    while True:
        t_next = t_impacts[-1] + 2 * t1 * e ** len(t_impacts)
        if t_next > T_end:
            break
        t_impacts.append(t_next)

    t_events = [te for te, name, hname in res.events if hname == "impact"]
    print(f"{len(t_events)} impacts in {T_end} s (analytic: {len(t_impacts)})")
    assert len(t_events) == len(t_impacts), "impact count differs from analytic"

    assert check_signal_similarity(t_events, t_events, t_impacts, t_impacts, atol=1e-6), \
            "event location missed the analytic impact times"

    # ---- rebound velocities and peak heights -------------------------------
    for n, te in enumerate(t_events, start=1):
        i = np.where(np.abs(t - te) < 1e-12)[0][-1]     # post-jump sample
        assert abs(v[i] - e ** n * v1) < 1e-6, f"rebound speed wrong at impact {n}"

        t_lo = te
        t_hi = t_events[n] if n < len(t_events) else T_end
        seg = (t > t_lo) & (t < t_hi)
        h_peak_theory = h0 * e ** (2 * n)
        if np.any(seg) and t_hi - t_lo > 0.05:          # flight long enough to peak
            assert abs(np.max(h[seg]) - h_peak_theory) < 1e-4, \
                f"peak height wrong after impact {n}"

    # ball never (visibly) penetrates the floor
    assert np.min(h) > -1e-7, "ball penetrated the floor"

    _plot(sys, ball, t_events, show_plot)
    print("-- all assertions passed --")


def _plot(sys, ball, t_events, show_plot=False):
    try:
        import matplotlib
        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    # both of the ball's outputs (height, velocity) straight from the System,
    # then mark the located impact instants
    ax = sys.plot(ball)
    for te in t_events:
        ax.axvline(te, color="0.85", lw=0.8, zorder=0)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("t [s]"); ax.set_title("Ideal bouncing ball (e = 0.8)")
    ax.legend()

    if show_plot:
        plt.show()
    else:
        source_file = Path(__file__).resolve()
        image_file = source_file.with_suffix(".png")
        plt.savefig(image_file, dpi=110)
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
