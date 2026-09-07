"""
Example 02 -- Bead sliding on a shaped wire (a general holonomic constraint)
============================================================================

# THE MODEL
    A bead of mass m slides without friction along a rigid wire bent into a
    parabola, under gravity:

        constraint   g(q) = y - x^2 = 0        (the wire shape)
        M q'' = Q + G^T lambda,  Q = [0, -m g],  G = [-2x, 1]

    Unlike the pendulum's distance constraint, this is an arbitrary
    configuration constraint y = f(x): the same ConstrainedMechanism handles
    it by supplying a different g(q) and its Jacobian.

# WHY IT MATTERS
    "A part is confined to a track / groove / surface" is one of the most
    common mechanism constraints, and it shows that ConstrainedMechanism is
    not pendulum-specific: any smooth holonomic constraint g(q)=0 plugs in.
    The bead also demonstrates the Baumgarte stabilization keeping the state
    exactly on a curved manifold as it accelerates through the bottom of the
    bowl and climbs the far side.

# HOW IT IS SOLVED
    Same block as example 01 with constraint g = y - x^2 and Jacobian
    G = [-2x, 1]; released from rest up one side, the bead oscillates in the
    parabolic bowl.

# VERIFICATION
    1. The bead stays on the wire: max |y - x^2| ~ 0 for the whole run.
    2. Energy 1/2 m v^2 + m g y is conserved (frictionless).
    3. It oscillates symmetrically: it climbs back to (very nearly) the
       starting height on the far side (turning points at +-x0).
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import System, Simulator, ConstrainedMechanism

M, GRAV, X0 = 1.0, 9.81, 1.0  # mass, gravity, release abscissa


def build_bead():
    return ConstrainedMechanism(
        mass=np.diag([M, M]),
        forces=lambda t, q, qd: np.array([0.0, -M * GRAV]),
        constraint=lambda q: np.array([q[1] - q[0] ** 2]),  # y - x^2 = 0
        jacobian=lambda q: np.array([[-2.0 * q[0], 1.0]]),
        q0=[X0, X0**2],
        qd0=[0.0, 0.0],  # rest at (x0, x0^2)
        alpha=20.0,
        beta=20.0,
        names=["x", "y"],
        name="bead",
    )


def create_system_and_simulate(show_plot=False):
    bead = build_bead()
    sys = System()
    sys.add(bead)
    res = Simulator(sys).run(t_start=0.0, t_final=6.0, dt_max=0.005)

    x, y = bead.positions(res)
    vx, vy = bead.velocities(res)

    # ---- 1. stays on the wire ----------------------------------------------
    resid = np.max(np.abs(y - x**2))
    print(f"max off-wire error |y - x^2| = {resid:.2e}")
    assert resid < 1e-4, "bead left the wire"

    # ---- 2. energy conserved -----------------------------------------------
    E = 0.5 * M * (vx**2 + vy**2) + M * GRAV * y
    print(f"energy drift = {np.max(np.abs(E - E[0])):.2e}")
    assert np.max(np.abs(E - E[0])) < 1e-4

    # ---- 3. symmetric turning points ---------------------------------------
    # released from x0, it must reach ~ -x0 on the far side (energy symmetry)
    x_min, x_max = np.min(x), np.max(x)
    print(f"turning points: x in [{x_min:.4f}, {x_max:.4f}] (start x0={X0})")
    assert abs(x_max - X0) < 1e-3 and abs(x_min + X0) < 1e-3

    _plot(res, x, y, E, show_plot)
    print("-- all assertions passed --")


def _plot(res, x, y, E, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    xs = np.linspace(-1.2 * X0, 1.2 * X0, 200)
    ax1.plot(xs, xs**2, "0.7", lw=2, label="wire  y = x^2")
    ax1.plot(x, y, lw=0.8, label="bead path")
    ax1.plot(x[0], y[0], "r.", ms=10, label="start")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title("bead on a parabolic wire")
    ax1.legend(fontsize=8)

    ax2.plot(res.t, E - E[0])
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("energy drift [J]")
    ax2.set_title("energy conservation")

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
