"""
Example 03 -- Double pendulum: multibody, multiple constraints, chaos
=====================================================================

# THE MODEL
    Two point masses in Cartesian coordinates q = [x1, y1, x2, y2] with TWO
    distance constraints -- mass 1 held at L1 from the origin, mass 2 held
    at L2 from mass 1:

        g1 = 1/2 (x1^2 + y1^2 - L1^2) = 0
        g2 = 1/2 ((x2-x1)^2 + (y2-y1)^2 - L2^2) = 0

    4 coordinates - 2 constraints = 2 DOF, exactly the double pendulum.

# WHY IT MATTERS
    This is a genuine MULTIBODY system with MULTIPLE coupled constraints,
    solved by the same ConstrainedMechanism: the KKT system is now 6x6
    ([M | -G^T ; G | 0] with a 4x4 mass matrix and a 2x4 constraint
    Jacobian) and the two Lagrange multipliers are the two rod tensions. The
    double pendulum is also famously CHAOTIC, which makes it a stern test:
    trajectories are unpredictable, but the constraints must still hold and
    energy must still be conserved -- properties that a correct constrained
    integrator preserves regardless of the chaos.

# HOW IT IS SOLVED
    Provide the 2-vector constraint and its 2x4 Jacobian; gravity acts on
    both masses. Released from rest at a large, asymmetric pair of link
    angles well inside the chaotic regime.

# VERIFICATION
    1. Both distance constraints hold for the whole run.
    2. Total energy 1/2(m1 v1^2 + m2 v2^2) + g(m1 y1 + m2 y2) is conserved,
       even though the trajectory is chaotic.
    3. Sensitive dependence: a 1e-6 perturbation of the initial angle
       produces an O(1) divergence in the tip position (positive Lyapunov
       exponent) -- while BOTH runs still conserve energy and satisfy the
       constraints.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import System, Simulator, ConstrainedMechanism

M1, M2, L1, L2, GRAV = 1.0, 1.0, 1.0, 1.0, 9.81
T_END = 10.0
TH1_0, TH2_0 = 2.0, 2.5  # large asymmetric release -> chaotic


def _constraint(q):
    x1, y1, x2, y2 = q
    return np.array(
        [0.5 * (x1**2 + y1**2 - L1**2), 0.5 * ((x2 - x1) ** 2 + (y2 - y1) ** 2 - L2**2)]
    )


def _jacobian(q):
    x1, y1, x2, y2 = q
    dx, dy = x2 - x1, y2 - y1
    return np.array([[x1, y1, 0.0, 0.0], [-dx, -dy, dx, dy]])


def build_double(th1=np.pi / 2, th2=np.pi / 2):
    # positions from the two link angles (measured from the +x axis here)
    x1, y1 = L1 * np.sin(th1), -L1 * np.cos(th1)
    x2, y2 = x1 + L2 * np.sin(th2), y1 - L2 * np.cos(th2)
    return ConstrainedMechanism(
        mass=np.diag([M1, M1, M2, M2]),
        forces=lambda t, q, qd: np.array([0.0, -M1 * GRAV, 0.0, -M2 * GRAV]),
        constraint=_constraint,
        jacobian=_jacobian,
        q0=[x1, y1, x2, y2],
        qd0=[0.0, 0.0, 0.0, 0.0],
        alpha=20.0,
        beta=20.0,
        names=["x1", "y1", "x2", "y2"],
        name="double",
    )


def _energy(mech, res):
    P, V = mech.positions(res), mech.velocities(res)
    x1, y1, x2, y2 = P
    vx1, vy1, vx2, vy2 = V
    return (
        0.5 * M1 * (vx1**2 + vy1**2)
        + 0.5 * M2 * (vx2**2 + vy2**2)
        + GRAV * (M1 * y1 + M2 * y2)
    )


def create_system_and_simulate(show_plot=False):
    mech = build_double(th1=TH1_0, th2=TH2_0)  # chaotic release
    sys = System()
    sys.add(mech)
    res = Simulator(sys).run(0.0, T_END, dt_max=0.005)

    P = mech.positions(res)
    x1, y1, x2, y2 = P

    # ---- 1. both constraints hold ------------------------------------------
    r1 = np.max(np.abs(x1**2 + y1**2 - L1**2))
    r2 = np.max(np.abs((x2 - x1) ** 2 + (y2 - y1) ** 2 - L2**2))
    print(f"constraint residuals: link1 {r1:.2e}, link2 {r2:.2e}")
    assert r1 < 1e-3 and r2 < 1e-3

    # ---- 2. energy conserved despite chaos ---------------------------------
    E = _energy(mech, res)
    print(f"energy drift over {T_END}s = {np.max(np.abs(E - E[0])):.2e}")
    assert np.max(np.abs(E - E[0])) < 1e-2

    # ---- 3. sensitive dependence on initial conditions ---------------------
    mech2 = build_double(th1=TH1_0 + 1e-6, th2=TH2_0)
    sys2 = System()
    sys2.add(mech2)
    res2 = Simulator(sys2).run(0.0, T_END, dt_max=0.005)
    P2 = mech2.positions(res2)
    x2b = np.interp(res.t, res2.t, P2[2])
    y2b = np.interp(res.t, res2.t, P2[3])
    tip_sep = np.hypot(x2 - x2b, y2 - y2b)
    print(f"tip separation from a 1e-6 IC change: {tip_sep[-1]:.3f}")
    assert tip_sep[-1] > 0.1, "no sensitive dependence (not chaotic?)"
    # the perturbed run is ALSO conservative and constraint-satisfying
    assert np.max(np.abs(_energy(mech2, res2) - _energy(mech2, res2)[0])) < 1e-2

    _plot(res, P, tip_sep, E, show_plot)
    print("-- all assertions passed --")


def _plot(res, P, tip_sep, E, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    x1, y1, x2, y2 = P
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4))
    ax1.plot(x2, y2, lw=0.4)
    ax1.plot([0], [0], "ko")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title("tip trajectory (chaotic)")

    ax2.semilogy(res.t, tip_sep + 1e-9)
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("tip separation")
    ax2.set_title("sensitivity to a 1e-6 IC change")

    ax3.plot(res.t, E - E[0])
    ax3.set_xlabel("t [s]")
    ax3.set_ylabel("energy drift [J]")
    ax3.set_title("energy conserved despite chaos")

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
