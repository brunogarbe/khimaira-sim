"""
Example 03 -- High-fidelity F-16 (Nguyen tables): trim, linearize, stabilize
============================================================================

# THE MODEL
    The high-fidelity F-16, F16Hifi: the same 6-DOF equations of motion as
    examples 01-02 but with the NASA TP-1538 (Nguyen 1979) LOOKUP-TABLE
    aerodynamics and thrust, interpolated by the library's LookupTable1D /
    LookupTable2D blocks. Trimming and a numerical linearization are built
    into the model (F16.trim_level, F16.linearize).

# WHY IT MATTERS
    NASA TP-1538 is titled "... with RELAXED Longitudinal Static Stability":
    the real F-16 bare airframe is deliberately PITCH-UNSTABLE, and relies on
    its flight control system to fly. The representative aero of example 01
    could not show this -- it had a stable short period. With the actual
    Nguyen tables the numerical linearization reveals an UNSTABLE longitudinal
    root: the model reproduces the aircraft's defining characteristic. This
    example trims the airframe, linearizes it numerically, shows the open-loop
    divergence, and then closes a simple angle-of-attack + pitch-rate feedback
    that stabilizes it -- an in-miniature version of the F-16's FCS.

# HOW IT IS SOLVED
    F16Hifi().trim_level(vt, h) gives the trim; F16.linearize(x0, u0) returns
    the (A, B) Jacobians by central differences. The unstable open-loop and
    the stabilized closed-loop are both simulated from a perturbation along
    the unstable eigenvector.

# VERIFICATION
    * trim residual ~ 0;
    * the longitudinal dynamics have an unstable (positive real) eigenvalue
      -- relaxed static stability;
    * open loop, a perturbation along that mode diverges;
    * with the elevator feedback the same perturbation settles back to trim.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import System, Simulator, Constant, Gain, Sum, F16Hifi

VT, ALT = 500.0, 15000.0
LON = [0, 1, 4, 7]  # longitudinal states: vt, alpha, theta, Q
KA, KQ = 15.0, 4.0  # elevator feedback: deg per rad AoA, per rad/s


def _open_loop(ac, x0, ctrl):
    sys = System()
    srcs = [sys.add(Constant(ctrl[i], name=f"u{i}")) for i in range(4)]
    sys.add(ac)
    for i, s in enumerate(srcs):
        sys.connect(s, 0, ac, i)
    return sys


def _closed_loop(ac, x0, ctrl):
    """Elevator = el_trim + KA (alpha - a_trim) + KQ Q, wired with blocks."""
    a_trim, el_trim = x0[1], ctrl[1]
    sys = System()
    thr = sys.add(Constant(ctrl[0], name="throttle"))
    ail = sys.add(Constant(0.0, name="aileron"))
    rud = sys.add(Constant(0.0, name="rudder"))
    bias = sys.add(Constant(el_trim - KA * a_trim, name="el_bias"))
    ga = sys.add(Gain(KA, name="Ka"))  # KA * alpha
    gq = sys.add(Gain(KQ, name="Kq"))  # KQ * Q
    elcmd = sys.add(Sum(signs="+++", name="el_cmd"))
    sys.add(ac)
    sys.connect(ac, 1, ga, 0)  # alpha
    sys.connect(ac, 7, gq, 0)  # Q
    sys.connect(bias, 0, elcmd, 0)
    sys.connect(ga, 0, elcmd, 1)
    sys.connect(gq, 0, elcmd, 2)
    sys.connect(thr, 0, ac, 0)
    sys.connect(elcmd, 0, ac, 1)  # elevator
    sys.connect(ail, 0, ac, 2)
    sys.connect(rud, 0, ac, 3)
    return sys


def create_system_and_simulate(show_plot=False):
    ac = F16Hifi()
    x0, ctrl = ac.trim_level(VT, ALT)
    dx = ac.derivative(0.0, x0, ctrl)
    print(
        f"HIFI trim @ {VT:.0f} ft/s, {ALT:.0f} ft:  alpha={np.degrees(x0[1]):.2f} deg, "
        f"elevator={ctrl[1]:.2f} deg, throttle={ctrl[0] * 100:.1f}%"
    )
    print(f"trim residual = {np.max(np.abs(dx[[0, 1, 7]])):.2e}")
    assert np.max(np.abs(dx[[0, 1, 7]])) < 1e-8

    # ---- numerical linearization (built into the model) --------------------
    A, B = ac.linearize(x0, ctrl)
    lon_eig = np.linalg.eigvals(A[np.ix_(LON, LON)])
    print("\nlongitudinal eigenvalues:", np.round(np.sort_complex(lon_eig), 4))
    unstable = np.max(lon_eig.real)
    print(
        f"-> max real part = {unstable:+.4f}  "
        f"({'UNSTABLE -- relaxed static stability' if unstable > 0 else 'stable'})"
    )
    assert unstable > 0.0, "high-fidelity F-16 must be pitch-unstable"

    # perturb along the unstable eigenvector
    w, V = np.linalg.eig(A[np.ix_(LON, LON)])
    v = np.real(V[:, int(np.argmax(w.real))])
    v = v / np.linalg.norm(v)
    x_pert = x0.copy()
    x_pert[LON] = x_pert[LON] + 0.3 * v

    # ---- open loop: it diverges --------------------------------------------
    ac_ol = F16Hifi(x0=x_pert.copy())
    ac_ol.name = "ac"
    res_ol = Simulator(_open_loop(ac_ol, x0, ctrl)).run(0.0, 10.0, dt_max=0.02)
    scale = np.array([500.0, 0.1, 0.1, 0.1])
    dev_ol = np.linalg.norm(
        (res_ol[ac_ol][LON] - x0[LON][:, None]) / scale[:, None], axis=0
    )
    print(
        f"\nopen-loop departure grows: dev(2s)={dev_ol[np.argmin(np.abs(res_ol.t - 2))]:.3f} "
        f"-> dev(10s)={dev_ol[-1]:.3f}"
    )
    assert dev_ol[-1] > dev_ol[np.argmin(np.abs(res_ol.t - 2.0))]

    # ---- closed loop: the feedback stabilizes it ---------------------------
    ac_cl = F16Hifi(x0=x_pert.copy())
    ac_cl.name = "ac"
    res_cl = Simulator(_closed_loop(ac_cl, x0, ctrl)).run(0.0, 10.0, dt_max=0.02)
    dev_cl = np.linalg.norm(
        (res_cl[ac_cl][LON] - x0[LON][:, None]) / scale[:, None], axis=0
    )
    i2 = np.argmin(np.abs(res_cl.t - 2.0))
    print(
        f"closed-loop settles:       dev(2s)={dev_cl[i2]:.3f} "
        f"-> dev(10s)={dev_cl[-1]:.3f}"
    )
    # the feedback turns the divergence into a decay: the closed-loop
    # deviation shrinks (settles) and ends far below the open-loop one
    assert dev_cl[-1] < dev_cl[i2]
    assert dev_cl[-1] < 0.5 * dev_ol[-1]

    _plot(A, res_ol, ac_ol, res_cl, ac_cl, x0, show_plot)
    print("-- all assertions passed --")


def _plot(A, res_ol, ac_ol, res_cl, ac_cl, x0, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    eig = np.linalg.eigvals(A)
    ax = axs[0, 0]
    ax.axvline(0, color="0.7", lw=0.8)
    ax.plot(eig.real, eig.imag, "x", ms=8)
    ax.set_xlabel("Re")
    ax.set_ylabel("Im")
    ax.set_title("open-loop eigenvalues (note Re > 0)")

    axs[0, 1].plot(res_ol.t, np.degrees(res_ol[ac_ol][1]), "r", label="open loop")
    axs[0, 1].plot(res_cl.t, np.degrees(res_cl[ac_cl][1]), "b", label="with feedback")
    axs[0, 1].axhline(np.degrees(x0[1]), color="k", ls="--", lw=1, label="trim")
    axs[0, 1].set_ylabel("alpha [deg]")
    axs[0, 1].set_title("angle of attack")
    axs[0, 1].legend(fontsize=8)

    axs[1, 0].plot(res_ol.t, res_ol[ac_ol][11], "r", label="open loop")
    axs[1, 0].plot(res_cl.t, res_cl[ac_cl][11], "b", label="with feedback")
    axs[1, 0].set_xlabel("t [s]")
    axs[1, 0].set_ylabel("altitude [ft]")
    axs[1, 0].set_title("altitude")
    axs[1, 0].legend(fontsize=8)

    axs[1, 1].plot(res_cl.t, np.degrees(res_cl[ac_cl][7]), "b")
    axs[1, 1].set_xlabel("t [s]")
    axs[1, 1].set_ylabel("Q [deg/s]")
    axs[1, 1].set_title("pitch rate (stabilized)")
    fig.suptitle("High-fidelity F-16: relaxed static stability, stabilized by feedback")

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
