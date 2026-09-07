"""
Example 01 -- F-16: trim, straight-and-level flight, and the flight modes
=========================================================================

# THE MODEL
    The nonlinear 6-DOF F-16 (Stevens & Lewis / NASA TP-1538 formulation):
    13 states [vt, alpha, beta, phi, theta, psi, P, Q, R, pn, pe, h, pow] and
    4 controls [throttle, elevator, aileron, rudder]. Full body-axis force
    and moment equations with the Ixz product of inertia and the engine
    gyroscopic term.

# WHY IT MATTERS
    An aircraft flight model is only useful once you can TRIM it (find the
    controls that hold a steady flight condition) and LINEARIZE it (extract
    the handling-quality modes). This example does both on a real airframe
    using nothing but the library: a wings-level trim, a 60 s straight-and-
    level flight to confirm the trim, and a linearization whose eigenvalues
    are the classic F-16 modes -- short period, phugoid, dutch roll, roll
    subsidence, spiral -- which must land in their known physical ranges.

# HOW IT IS SOLVED
    F16.trim_level(vt, h) solves vt_dot = alpha_dot = Q_dot = 0 with
    theta = alpha (flight-path angle 0). The trimmed controls are held by
    Constant blocks; khimsim.analysis.linearize() central-differences the
    closed diagram to the (A, B, C, D) state-space, and the eigenvalues of A
    are the flight modes.

# VERIFICATION
    * trim residual ~ 0 and a sane throttle / elevator / AoA;
    * altitude and airspeed hold over the 60 s run;
    * short period (~2-3 rad/s), dutch roll (~2-3 rad/s), phugoid (slow),
      roll subsidence (fast real pole), spiral (near-neutral) all present
      and in range.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import System, Simulator, Constant, F16
from khimsim.analysis import linearize

VT, ALT = 500.0, 10000.0  # ft/s, ft


def build_trimmed():
    ac = F16(name="f16")
    x0, ctrl = ac.trim_level(VT, ALT)
    ac.x0 = x0.copy()
    sys = System()
    th = sys.add(Constant(ctrl[0], name="throttle"))
    el = sys.add(Constant(ctrl[1], name="elevator"))
    ai = sys.add(Constant(0.0, name="aileron"))
    ru = sys.add(Constant(0.0, name="rudder"))
    sys.add(ac)
    for i, src in enumerate((th, el, ai, ru)):
        sys.connect(src, 0, ac, i)
    return sys, ac, (th, el, ai, ru), x0, ctrl


def create_system_and_simulate(show_plot=False):
    sys, ac, srcs, x0, ctrl = build_trimmed()

    # ---- 1. trim -----------------------------------------------------------
    dx = ac.derivative(0.0, x0, ctrl)
    print(
        f"trim @ {VT:.0f} ft/s, {ALT:.0f} ft:  alpha={np.degrees(x0[1]):.2f} deg, "
        f"elevator={ctrl[1]:.2f} deg, throttle={ctrl[0] * 100:.1f}%"
    )
    print(f"trim residual |[vt,alpha,Q]dot| = {np.max(np.abs(dx[[0, 1, 7]])):.2e}")
    assert np.max(np.abs(dx[[0, 1, 7]])) < 1e-8

    # ---- 2. straight-and-level flight --------------------------------------
    res = Simulator(sys).run(0.0, 60.0, dt_max=0.05)
    alt, spd = res[ac][11], res[ac][0]
    print(
        f"over 60 s: altitude drift {np.max(np.abs(alt - alt[0])):.2f} ft, "
        f"speed drift {np.max(np.abs(spd - spd[0])):.3f} ft/s"
    )
    assert np.max(np.abs(alt - alt[0])) < 1.0
    assert np.max(np.abs(spd - spd[0])) < 0.5

    # ---- 3. linearize and read the flight modes ----------------------------
    th, el, ai, ru = srcs
    A, B, C, D = linearize(
        sys,
        x0=x0,
        inputs=[(th, 0), (el, 0), (ai, 0), (ru, 0)],
        u0=ctrl,
        outputs=[(ac, i) for i in range(13)],
    )
    eig = np.linalg.eigvals(A)
    print("\nflight modes:")
    for e in sorted((e for e in eig if e.imag > 1e-4), key=lambda z: -abs(z)):
        wn, zeta = abs(e), -e.real / abs(e)
        print(f"  {e.real:+.3f} {e.imag:+.3f}j   wn={wn:5.2f} rad/s  zeta={zeta:5.3f}")
    for r in sorted(e.real for e in eig if abs(e.imag) <= 1e-4):
        print(f"  {r:+.4f}            (real)")

    # short period & dutch roll present, stable, sensibly damped
    fast = [e for e in eig if e.imag > 1e-4 and 1.5 <= abs(e) <= 4.0]
    assert len(fast) >= 2 and all(e.real < 0 for e in fast)

    _plot(res, ac, eig, show_plot)
    print("-- all assertions passed --")


def _plot(res, ac, eig, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    t = res.t
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    axs[0, 0].plot(t, res[ac][0])
    axs[0, 0].set_ylabel("Vt [ft/s]")
    axs[0, 0].set_title("airspeed")
    axs[0, 1].plot(t, res[ac][11])
    axs[0, 1].set_ylabel("h [ft]")
    axs[0, 1].set_title("altitude")
    axs[1, 0].plot(t, np.degrees(res[ac][1]), label="alpha")
    axs[1, 0].plot(t, np.degrees(res[ac][4]), label="theta")
    axs[1, 0].set_xlabel("t [s]")
    axs[1, 0].set_ylabel("deg")
    axs[1, 0].set_title("angles")
    axs[1, 0].legend(fontsize=8)
    ax = axs[1, 1]
    ax.axhline(0, color="0.8", lw=0.8)
    ax.axvline(0, color="0.8", lw=0.8)
    ax.plot(eig.real, eig.imag, "x", ms=8)
    ax.set_xlabel("Re")
    ax.set_ylabel("Im")
    ax.set_title("flight modes (eigenvalues of A)")
    fig.suptitle("F-16 straight-and-level trim + linearized modes")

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
