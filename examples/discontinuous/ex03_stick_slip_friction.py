"""
Example 16 -- Stick-slip friction (mass on a moving belt)
=========================================================

# THE MODEL
    A mass on a conveyor belt moving at constant speed v_belt, restrained
    by a spring to the wall. Two MODES with different dynamics:

        STICK: the mass rides the belt.  v = v_belt,  dx/dt = v_belt
               valid while |k x| <= F_s = mu_s m g   (static friction)
        SLIP : the mass slides (v < v_belt here), kinetic friction drags
               it forward:  m dv/dt = -k x + F_k,    F_k = mu_k m g

        STICK -> SLIP  when the spring force reaches the static limit
        SLIP  -> STICK when v returns to v_belt with |k x| < F_s

# WHY IT MATTERS
    Stick-slip is why brakes squeal, doors creak, earthquakes happen and
    machine axes crawl at low speed. It is the showcase HYBRID system
    (PathSim uses it as its flagship example): neither mode's ODE is hard,
    but the SWITCHING is everything -- and it is numerically treacherous.
    Both guards sit exactly ON their zero at the instant they fire, so a
    naive implementation re-triggers forever (Zeno stall). The cure shown
    here is the standard one: gate every guard by the current mode, and
    have the capture handler verify |k x| < F_s before latching (at
    break-away the sweep for simultaneous events also finds v = v_belt,
    which must NOT re-stick the mass).

# HOW IT IS SOLVED
    One custom block, two states [x, v], an FSM flag, and two mode-gated
    zero-crossing events. During STICK the derivative pins v (dv/dt = 0);
    the handlers switch the FSM and (on capture) snap v to v_belt exactly.

# VERIFICATION (analytic -- the cycle is exactly solvable)
    With m=1, g=10, mu_s=0.5, mu_k=0.3, k=4, v_belt=1  (so F_s=5, F_k=3,
    x_c = F_k/k = 0.75, w = sqrt(k/m) = 2):

      stick from x(0)=0:  x(t) = t,  break-away at x = F_s/k = 1.25,
                          t_1 = 1.25
      slip: X = x - x_c obeys X'' = -w^2 X from (X, X') = (0.5, 1):
                          X(t) = 0.5 cos 2t + 0.5 sin 2t
            v returns to v_belt at t_slip = 3*pi/4, where x = 0.25 and
            |k x| = 1 < F_s  => capture (re-stick)
      stick again for (1.25 - 0.25)/v_belt = 1 s  => the motion is
      PERIODIC with period  T = 1 + 3*pi/4.

    Event times, the linear stick segments and the sinusoidal slip
    segment are all asserted against these closed forms.
"""
import argparse
from enum import Enum
from pathlib import Path
import numpy as np
from khimsim import Block, System, Simulator
from khimsim.auxiliar import check_signal_similarity


class StickSlip(Block):
    class FSM(Enum):
        STICK = 1
        SLIP = 2

    def __init__(self, m=1.0, g=10.0, mu_s=0.5, mu_k=0.3, k=4.0, v_belt=1.0,
                 x0=0.0, name="stickslip"):
        self.m, self.k, self.v_belt = m, k, v_belt
        self.F_s = mu_s * m * g
        self.F_k = mu_k * m * g
        self.fsm = self.FSM.STICK
        super().__init__(num_outputs=2, num_states=2, name=name,
                         states=[("x", "m"), ("v", "m/s")],
                         outputs=[("x", "m"), ("v", "m/s")])
        self.x0 = np.array([x0, v_belt])          # start riding the belt
        self.add_event(self.ev_breakaway, self.on_breakaway,
                       direction=+1, name="break_away")
        self.add_event(self.ev_capture, self.on_capture,
                       direction=+1, name="capture")

    def initialize(self):
        super().initialize()
        self.fsm = self.FSM.STICK

    def derivative(self, t, x):
        if self.fsm == self.FSM.STICK:
            return np.array([x[1], 0.0])          # v pinned at v_belt
        # slipping slower than the belt: kinetic friction acts forward
        return np.array([x[1], (-self.k * x[0] + self.F_k) / self.m])

    def output(self, t, x):
        return x

    # ---- STICK -> SLIP: spring force reaches the static limit --------------
    def ev_breakaway(self, t, x):
        if self.fsm != self.FSM.STICK:
            return -1.0                            # mode gate (Zeno protection)
        return self.k * x[0] - self.F_s

    def on_breakaway(self, t, x):
        self.fsm = self.FSM.SLIP
        return None

    # ---- SLIP -> STICK: relative velocity returns to zero ------------------
    def ev_capture(self, t, x):
        if self.fsm != self.FSM.SLIP:
            return -1.0                            # mode gate
        return x[1] - self.v_belt

    def on_capture(self, t, x):
        # the simultaneous-event sweep also calls this at break-away, where
        # v == v_belt but the spring already exceeds static friction: refuse.
        if abs(self.k * x[0]) >= self.F_s - 1e-9:
            return None
        self.fsm = self.FSM.STICK
        return np.array([x[0], self.v_belt])       # snap exactly onto the belt

def create_system_and_simulate(show_plot=False):
    k, v_belt = 4.0, 1.0
    F_s, F_k = 5.0, 3.0
    x_c = F_k / k                                  # 0.75
    w = 2.0                                        # sqrt(k/m)

    sys = System()
    mass = sys.add(StickSlip())
    sim = Simulator(sys)
    res = sim.run(0.0, 9.0, dt_max=0.01)
    t = res.t
    x = res[mass[0]]
    v = res[mass[1]]

    # ---- analytic event schedule -------------------------------------------
    t1 = (F_s / k) / v_belt                        # 1.25: first break-away
    t_slip = 3 * np.pi / 4                         # slip duration
    t_stick = ( (F_s / k) - (2 * x_c - F_s / k) ) / v_belt    # 1.0
    period = t_slip + t_stick

    expected = []
    te, kind = t1, "break_away"
    while te < 9.0:
        expected.append((te, kind))
        te, kind = ((te + t_slip, "capture") if kind == "break_away"
                    else (te + t_stick, "break_away"))

    # The engine's simultaneous-event sweep calls EVERY handler whose guard
    # sits at zero at a located crossing; at break-away v == v_belt too, so
    # on_capture is called there as well -- and refuses (its |k x| < F_s
    # guard). Such no-op calls are still logged; filter them out by dropping
    # any 'capture' entry coinciding with a 'break_away' at the same instant.
    raw = [(tt, hname) for tt, bname, hname in res.events]
    breakaways = {round(tt, 9) for tt, n in raw if n == "break_away"}
    events = [(tt, n) for tt, n in raw
              if not (n == "capture" and round(tt, 9) in breakaways)]
    print("mode changes:", [(round(tt, 4), n) for tt, n in events])
    assert len(events) == len(expected), \
        f"expected {len(expected)} mode switches, got {len(events)}"
    for (tt, name), (tt_x, name_x) in zip(events, expected):
        assert name == name_x, f"event order broken: {name} vs {name_x}"
        assert abs(tt - tt_x) < 1e-6, f"{name} at {tt}, analytic {tt_x}"

    # ---- stick segments: exactly linear, v == v_belt ------------------------
    seg = (t > 1e-6) & (t < t1 - 1e-6)             # initial stick phase
    assert check_signal_similarity(t[seg], v[seg], t[seg], np.full_like(t[seg], v_belt), atol=1e-9), \
            "velocity during stick must equal belt speed"
    assert check_signal_similarity(t[seg], x[seg], t[seg], v_belt * t[seg], atol=1e-9), \
            "position during stick must ramp linearly"

    # ---- slip segment: exact sinusoid about x_c ----------------------------
    seg = (t > t1 + 1e-6) & (t < t1 + t_slip - 1e-6)
    ts = t[seg] - t1
    x_exact = x_c + 0.5 * np.cos(w * ts) + 0.5 * np.sin(w * ts)
    v_exact = -np.sin(w * ts) + np.cos(w * ts)
    
    assert check_signal_similarity(t[seg], x[seg], t[seg], x_exact, atol=1e-6), \
            "position during slip deviates from exact sinusoid"
    assert check_signal_similarity(t[seg], v[seg], t[seg], v_exact, atol=1e-6), \
            "velocity during slip deviates from exact sinusoid"

    # ---- the motion is periodic with the analytic period --------------------
    ba = [tt for tt, n in events if n == "break_away"]
    assert all(abs(d - period) < 1e-6 for d in np.diff(ba)), \
        "break-away spacing must equal the analytic limit-cycle period"
    print(f"stick-slip period = {np.diff(ba)[0]:.6f} "
          f"(analytic {period:.6f})")

    _plot(t, x, v, events, v_belt, show_plot)
    print("-- all assertions passed --")


def _plot(t, x, v, events, v_belt, show_plot=False):
    try:
        import matplotlib
        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure(figsize=(9, 4))
    plt.plot(t, x, label="position x")
    plt.plot(t, v, label="velocity v")
    plt.axhline(v_belt, color="k", ls=":", lw=1, label="belt speed")
    for tt, name in events:
        plt.axvline(tt, color=("r" if name == "break_away" else "g"),
                    lw=0.7, alpha=0.4)
    plt.xlabel("t [s]"); plt.legend()
    plt.title("Stick-slip: red = break-away, green = capture")
    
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
