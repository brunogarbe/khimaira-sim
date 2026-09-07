"""
Example 01 -- A pendulum as a CONSTRAINED mechanism (Cartesian coordinates)
==========================================================================

# THE MODEL
    A point mass in the plane, held at a fixed distance L from the origin by
    a rigid rod:

        M q'' = Q + G^T lambda,     g(q) = 1/2 (x^2 + y^2 - L^2) = 0

    with q = [x, y], M = m I, gravity Q = [0, -m g], G = dg/dq = [x, y], and
    the Lagrange multiplier lambda giving the rod tension (constraint force
    G^T lambda). This is the SAME pendulum as the minimal-coordinate one
    (theta'' = -(g/L) sin theta), written instead in redundant Cartesian
    coordinates with an explicit constraint.

# WHY IT MATTERS
    Closed-loop mechanisms (four-bar linkages, slider-cranks, multibody
    assemblies) have no convenient minimal coordinates, so they are modelled
    in redundant coordinates + constraints -- a differential-algebraic
    equation. khimsim integrates ODEs, so ConstrainedMechanism reduces the
    index-3 DAE to an ODE: it differentiates the constraint twice, solves a
    KKT saddle-point system for (q'', lambda) each step, and adds Baumgarte
    stabilization so the state never drifts off the constraint manifold.
    The pendulum is the smallest case where the whole machinery can be
    checked against an exact answer.

# HOW IT IS SOLVED
    ConstrainedMechanism(mass, forces, constraint, jacobian, q0, qd0,
    alpha, beta) is an ordinary block: solve_ivp integrates it, and the
    multipliers (constraint forces) come out as extra outputs.

# VERIFICATION
    1. The constraint |x^2 + y^2 - L^2| stays ~0 for the whole run (Baumgarte).
    2. Mechanical energy 1/2 m v^2 + m g y is conserved.
    3. The recovered angle theta = atan2(x, -y) matches the exact
       minimal-coordinate pendulum theta'' = -(g/L) sin theta.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import Block, System, Simulator, ConstrainedMechanism
from khimsim.auxiliar import check_signal_similarity

L, M, GRAV, TH0 = 1.0, 1.0, 9.81, 1.2  # length, mass, gravity, start angle


class ThetaPendulum(Block):
    """The exact minimal-coordinate reference: theta'' = -(g/L) sin theta."""

    def __init__(self):
        super().__init__(
            num_outputs=1,
            num_states=2,
            name="theta_pendulum",
            states=[("theta", "rad"), ("omega", "rad/s")],
        )
        self.x0 = np.array([TH0, 0.0])

    def derivative(self, t, x):
        return np.array([x[1], -(GRAV / L) * np.sin(x[0])])

    def output(self, t, x):
        return np.array([x[0]])


def build_mechanism():
    return ConstrainedMechanism(
        mass=np.diag([M, M]),
        forces=lambda t, q, qd: np.array([0.0, -M * GRAV]),
        constraint=lambda q: np.array([0.5 * (q[0] ** 2 + q[1] ** 2 - L**2)]),
        jacobian=lambda q: np.array([[q[0], q[1]]]),
        q0=[L * np.sin(TH0), -L * np.cos(TH0)],
        qd0=[0.0, 0.0],
        alpha=10.0,
        beta=10.0,
        names=["x", "y"],
        name="pendulum",
    )


def create_system_and_simulate(show_plot=False):
    # constrained (Cartesian) pendulum
    mech = build_mechanism()
    sys = System()
    sys.add(mech)
    res = Simulator(sys).run(t_start=0.0, t_final=6.0, dt_max=0.005)

    x, y = mech.positions(res)
    vx, vy = mech.velocities(res)
    tension = mech.multipliers(res)[0] * L  # |G^T lambda| = |lambda| L

    # exact minimal-coordinate reference
    sys_ref = System()
    thp = sys_ref.add(ThetaPendulum())
    res_ref = Simulator(sys_ref).run(0.0, 6.0, dt_max=0.005)

    # ---- 1. the constraint is maintained -----------------------------------
    resid = np.max(np.abs(x**2 + y**2 - L**2))
    print(f"max constraint residual |x^2+y^2-L^2| = {resid:.2e}")
    assert resid < 1e-6, "Baumgarte failed to hold the constraint"

    # ---- 2. energy is conserved --------------------------------------------
    E = 0.5 * M * (vx**2 + vy**2) + M * GRAV * y
    print(f"energy drift = {np.max(np.abs(E - E[0])):.2e}")
    assert np.max(np.abs(E - E[0])) < 1e-5

    # ---- 3. matches the exact minimal-coordinate pendulum ------------------
    theta = np.arctan2(x, -y)
    assert check_signal_similarity(res.t, theta, res_ref.t, res_ref[thp], atol=1e-3), (
        "Cartesian pendulum disagrees with the minimal-coordinate pendulum"
    )

    _plot(res, mech, x, y, theta, res_ref, thp, tension, show_plot)
    print("-- all assertions passed --")


def _plot(res, mech, x, y, theta, res_ref, thp, tension, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4))
    ax1.plot(x, y, lw=0.8)
    ax1.plot([0], [0], "ko")
    ax1.plot(x[0], y[0], "r.", ms=10, label="start")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title("path (Cartesian)")
    ax1.legend(fontsize=8)

    ax2.plot(res.t, np.degrees(theta), label="constrained (Cartesian)")
    ax2.plot(
        res_ref.t,
        np.degrees(res_ref[thp]),
        "k--",
        lw=1,
        label="minimal-coordinate (exact)",
    )
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("theta [deg]")
    ax2.set_title("angle")
    ax2.legend(fontsize=8)

    ax3.plot(res.t, tension)
    ax3.set_xlabel("t [s]")
    ax3.set_ylabel("rod tension [N]")
    ax3.set_title("constraint force (Lagrange multiplier)")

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
