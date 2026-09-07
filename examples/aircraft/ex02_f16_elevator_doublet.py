"""
Example 02 -- F-16: an elevator-doublet maneuver (short-period response)
=======================================================================

# THE MODEL
    The same nonlinear 6-DOF F-16 as example 01, flown from a wings-level
    trim while a DOUBLET (a brief nose-up then nose-down pulse) is applied to
    the elevator -- the standard flight-test input for exciting and
    identifying the longitudinal short-period mode.

# WHY IT MATTERS
    Trim and linearization (example 01) describe the aircraft at a point;
    a doublet exercises the full NONLINEAR response and shows the actual
    handling: how fast the nose responds, how the angle of attack and pitch
    rate ring at the short-period frequency, and how the motion settles back
    once the stick is centered. It is also a nice showcase of scheduling an
    exact, timed control input with a ListClock so the doublet edges are hit
    precisely (no solver smearing).

# HOW IT IS SOLVED
    The elevator command is a Constant whose value is switched at t = 1.0,
    1.5 and 2.0 s by a ListClock (trim -> trim+d -> trim-d -> trim). The
    aircraft integrates the full 6-DOF equations through the maneuver.

# VERIFICATION
    * a real pitch-rate response develops during the doublet;
    * after the stick recenters the motion decays back toward trim (a stable
      short period) and stays bounded;
    * only a tiny sideslip appears, from the engine's gyroscopic coupling of
      the pitch rate into yaw (a real effect that vanishes if Heng = 0).
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import System, Simulator, Constant, ListClock, F16

VT, ALT = 500.0, 10000.0
DOUBLET_DEG = 3.0  # elevator pulse amplitude
T_ON, T_MID, T_OFF = 1.0, 1.5, 2.0


def build():
    ac = F16(name="f16")
    x0, ctrl = ac.trim_level(VT, ALT)
    ac.x0 = x0.copy()
    el_trim = ctrl[1]

    sys = System()
    th = sys.add(Constant(ctrl[0], name="throttle"))
    el = sys.add(Constant(el_trim, name="elevator"))
    ai = sys.add(Constant(0.0, name="aileron"))
    ru = sys.add(Constant(0.0, name="rudder"))
    sys.add(ac)
    for i, src in enumerate((th, el, ai, ru)):
        sys.connect(src, 0, ac, i)

    # schedule the elevator doublet with exact edges
    def set_el(v):
        return lambda t: setattr(el, "value", np.array([v], dtype=float))

    seq = ListClock(name="doublet")
    seq.at(T_ON, set_el(el_trim + DOUBLET_DEG))
    seq.at(T_MID, set_el(el_trim - DOUBLET_DEG))
    seq.at(T_OFF, set_el(el_trim))
    sys.add_clock(seq)
    return sys, ac, x0, ctrl


def create_system_and_simulate(show_plot=False):
    sys, ac, x0, ctrl = build()
    res = Simulator(sys).run(0.0, 10.0, dt_max=0.02)

    t = res.t
    alpha = res[ac][1]
    Q = res[ac][7]
    beta = res[ac][2]
    a_trim = x0[1]

    # ---- 1. a real pitch response during the doublet -----------------------
    during = (t >= T_ON) & (t <= T_OFF + 1.0)
    q_peak = np.max(np.abs(Q[during]))
    print(f"peak pitch rate during doublet = {np.degrees(q_peak):.2f} deg/s")
    assert q_peak > np.radians(2.0), "no meaningful pitch response"

    # ---- 2. it settles back toward trim afterwards (stable short period) ----
    after = t >= 6.0
    print(
        f"alpha residual after settling = {np.degrees(np.max(np.abs(alpha[after] - a_trim))):.3f} deg"
    )
    assert np.max(np.abs(alpha[after] - a_trim)) < np.radians(0.5)
    assert np.max(np.abs(Q[after])) < np.radians(1.0)

    # ---- 3. bounded, with only the tiny gyroscopic sideslip ----------------
    # A pitch doublet is nominally longitudinal, but the engine's angular
    # momentum (Heng) gyroscopically couples the pitch rate into a small yaw
    # moment -> a few thousandths of a degree of sideslip. That coupling is
    # real F-16 physics (it vanishes exactly if Heng is set to 0).
    assert np.all(np.isfinite(res[ac]))
    print(f"peak gyroscopic sideslip = {np.degrees(np.max(np.abs(beta))):.4f} deg")
    assert np.max(np.abs(beta)) < np.radians(0.05)

    _plot(res, ac, show_plot)
    print("-- all assertions passed --")


def _plot(res, ac, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    t = res.t
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for tt in (T_ON, T_MID, T_OFF):
        for ax in axs.ravel():
            ax.axvline(tt, color="0.85", lw=0.8, zorder=0)
    axs[0, 0].plot(t, np.degrees(res[ac][1]))
    axs[0, 0].set_ylabel("alpha [deg]")
    axs[0, 0].set_title("angle of attack")
    axs[0, 1].plot(t, np.degrees(res[ac][7]))
    axs[0, 1].set_ylabel("Q [deg/s]")
    axs[0, 1].set_title("pitch rate")
    axs[1, 0].plot(t, np.degrees(res[ac][4]))
    axs[1, 0].set_ylabel("theta [deg]")
    axs[1, 0].set_xlabel("t [s]")
    axs[1, 0].set_title("pitch attitude")
    axs[1, 1].plot(t, res[ac][11])
    axs[1, 1].set_ylabel("h [ft]")
    axs[1, 1].set_xlabel("t [s]")
    axs[1, 1].set_title("altitude")
    fig.suptitle("F-16 elevator doublet (short-period response)")

    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
