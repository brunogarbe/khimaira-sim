"""
Example -- attitude conventions, pinned against pytransform3d
=============================================================

# THE MODEL
    A rigid body turning at a constant rate about a body-fixed axis. Its
    attitude is a quaternion integrated by `khimsim.rotation`:

        dq/dt = 0.5 * q (x) [0, omega_body]

    `khimsim.rotation` fixes three conventions for the whole library --
    scalar-first quaternions, body-to-inertial rotation, and the
    aerospace 3-2-1 Euler sequence. `pytransform3d` is an independent
    library that names its conventions explicitly, which makes it the
    right thing to check them against.

# WHY IT MATTERS
    `aerospace`, `astro` and `jsbsim` each grew their own quaternion
    routines before these were consolidated, and they had drifted apart.
    A rotation convention error does not crash: it produces a body that
    tumbles smoothly and plausibly in the wrong direction, and the JSBSim
    importer in this same library already cost real time to a frame
    convention that looked right. Comparing against a library that
    spells out `intrinsic_euler_zyx` in the function name is how you find
    out which one you actually implemented.

# HOW IT IS SOLVED
    Two independent checks, because either alone can be fooled.

    1. ALGEBRA, against pytransform3d, over random attitudes. If
       `body_to_inertial` is a transpose of what it claims, this catches
       it immediately.
    2. INTEGRATION, against a closed form. A constant body rate about a
       body-fixed axis is exactly a rotation about that same axis by
       |omega| t -- the axis is common to both frames, so there is an
       analytic answer to land on, with no reference library involved.

    The second also exercises the module's headline claim: the
    quaternion is NEVER renormalized inside derivative(), only in
    output(), so the integrator's error estimate describes the
    trajectory it is actually on. The drift is measured rather than
    hidden.

# VERIFICATION
    * body_to_inertial == pytransform3d's matrix_from_quaternion
    * quaternion_from_euler(3-2-1) == intrinsic z-y-x active matrix
    * euler_from_quaternion inverts it
    * the integrated attitude == the closed-form axis-angle rotation
    * the quaternion norm drifts by less than 1e-11 over the run
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Block, Simulator, System
from khimsim.rotation import (
    body_to_inertial,
    euler_from_quaternion,
    normalize_quaternion,
    quaternion_from_euler,
    quaternion_rate,
)

AXIS = np.array([0.3, -0.5, 0.81])
AXIS /= np.linalg.norm(AXIS)
RATE = 0.7  # rad/s about that body-fixed axis
DURATION = 6.0


def _reference():
    try:
        import pytransform3d.rotations as pr
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example pins khimsim's rotation conventions against "
            "`pytransform3d`: uv sync --extra validation"
        ) from exc
    return pr


class Attitude(Block):
    """A quaternion carried as four states and nothing else.

    `derivative` hands back the raw rate; `output` is where the
    quaternion is normalized, and it reports the pre-normalization norm
    so the drift is a signal rather than a secret.
    """

    def __init__(self, omega, q0=(1.0, 0.0, 0.0, 0.0), name="att"):
        self.omega = np.asarray(omega, dtype=float)
        super().__init__(
            name=name,
            outputs=[("q0", None), ("q1", None), ("q2", None), ("q3", None)]
            + [("norm", None)],
            states=[("q0", None), ("q1", None), ("q2", None), ("q3", None)],
        )
        self.x0 = np.asarray(q0, dtype=float)

    def derivative(self, t, x):
        return quaternion_rate(x, self.omega)

    def output(self, t, x):
        return np.concatenate([normalize_quaternion(x), [np.linalg.norm(x)]])


def create_system_and_simulate(show_plot=False):
    pr = _reference()
    rng = np.random.default_rng(0)

    # ---- 1. the algebra, over random attitudes ------------------------------
    worst_matrix = worst_euler = worst_roundtrip = 0.0
    for _ in range(500):
        roll = rng.uniform(-np.pi, np.pi)
        pitch = rng.uniform(-1.4, 1.4)  # away from gimbal lock, where 3-2-1 is
        yaw = rng.uniform(-np.pi, np.pi)  # ambiguous for BOTH libraries
        q = quaternion_from_euler(roll, pitch, yaw)
        ours = body_to_inertial(q)

        worst_matrix = max(
            worst_matrix, np.max(np.abs(ours - pr.matrix_from_quaternion(q)))
        )
        # aerospace 3-2-1 is an INTRINSIC z-y-x sequence; naming it that way
        # is the whole reason pytransform3d is a useful reference here
        reference_matrix = pr.matrix_from_euler([yaw, pitch, roll], 2, 1, 0, False)
        worst_euler = max(worst_euler, np.max(np.abs(ours - reference_matrix)))
        back = np.array(euler_from_quaternion(q))  # (roll, pitch, yaw)
        worst_roundtrip = max(
            worst_roundtrip, np.max(np.abs(back - [roll, pitch, yaw]))
        )

    print("algebra, 500 random attitudes:")
    print(f"  body_to_inertial vs matrix_from_quaternion : {worst_matrix:.3e}")
    print(f"  3-2-1 euler      vs intrinsic z-y-x        : {worst_euler:.3e}")
    print(f"  euler_from_quaternion round trip           : {worst_roundtrip:.3e}")
    assert worst_matrix < 1e-14, "body_to_inertial disagrees with pytransform3d"
    assert worst_euler < 1e-14, "the Euler sequence is not intrinsic z-y-x"
    assert worst_roundtrip < 1e-12

    # ---- 2. integrate it, and land on the closed form ----------------------
    sys = System()
    body = sys.add(Attitude(RATE * AXIS))
    sys.compile()
    result = Simulator(sys, rtol=1e-12, atol=1e-14).run(0.0, DURATION)

    index = sys.blocks_spec[body].output_index
    quaternions = result.y[index[0] : index[0] + 4, :].T
    norms = result.y[index[4], :]

    # a constant body rate about a BODY-fixed axis is a rotation about that
    # same axis in the inertial frame too, so there is an exact answer
    exact = pr.matrix_from_axis_angle(np.r_[AXIS, RATE * DURATION])
    flown = body_to_inertial(quaternions[-1])
    attitude_error = np.max(np.abs(flown - exact))
    drift = np.max(np.abs(norms - 1.0))

    print(f"\nintegrated {DURATION:.0f} s at {RATE} rad/s:")
    print(f"  attitude vs closed-form axis-angle : {attitude_error:.3e}")
    print(f"  peak quaternion norm drift         : {drift:.3e}")
    assert attitude_error < 1e-10, "the integrated attitude missed the analytic answer"
    assert drift < 1e-11, (
        "the norm drifted further than the tolerance should allow -- which is "
        "the signal that renormalizing inside derivative() would have hidden"
    )

    # The angle read back out of the DCM is the PRINCIPAL angle, in
    # [0, 180 deg]. An attitude does not record how it was reached: after
    # 4.2 rad the body is 2.08 rad short of a full turn, and the matrix
    # says 2.08, not 4.2. Folding the commanded angle the same way is the
    # difference between checking the rotation and checking a coincidence.
    swept = np.arccos(np.clip((np.trace(flown) - 1.0) / 2.0, -1.0, 1.0))
    principal = (RATE * DURATION) % (2.0 * np.pi)
    principal = min(principal, 2.0 * np.pi - principal)
    print(
        f"  principal angle {np.degrees(swept):.6f} deg "
        f"(expected {np.degrees(principal):.6f}, from a "
        f"{np.degrees(RATE * DURATION):.3f} deg sweep)"
    )
    assert np.isclose(swept, principal, rtol=1e-9)

    _plot(result.t, quaternions, norms, pr, show_plot)
    print("-- all assertions passed --")


def _plot(t, quaternions, norms, pr, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    ours = np.array([euler_from_quaternion(q) for q in quaternions])
    theirs = np.array(
        [
            pr.euler_from_matrix(pr.matrix_from_quaternion(q), 2, 1, 0, False)[::-1]
            for q in quaternions
        ]
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for column, label in enumerate(("roll", "pitch", "yaw")):
        axes[0].plot(t, np.degrees(ours[:, column]), label=f"{label} (khimsim)")
        axes[0].plot(t, np.degrees(theirs[:, column]), "k--", lw=0.8)
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("angle [deg]")
    axes[0].set_title("3-2-1 angles; dashed = pytransform3d")
    axes[0].legend(fontsize=8)

    axes[1].plot(t, norms - 1.0)
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("|q| - 1")
    axes[1].set_title("norm drift, never corrected inside derivative()")

    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        plt.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
