"""
Attitude kinematics: one implementation, for everything that rotates.

`aerospace`, `astro` and `jsbsim` each grew their own quaternion
routines, and two of them were byte-identical. Worse, they had drifted
apart on the one decision that matters -- whether to renormalize the
quaternion inside `derivative()` -- so the oldest carried a defect the
newest was written to avoid. This module is the single answer.

Conventions, fixed here and followed everywhere:

* A quaternion is **scalar first**, `[q0, q1, q2, q3]`, and rotates
  **body to inertial**.
* Euler angles are the aerospace 3-2-1 sequence: yaw, then pitch, then
  roll.
* Body axes are x forward, y right, z down.

Never normalize inside a derivative
-----------------------------------
A quaternion drifts off the unit sphere as an integrator advances it,
and the temptation is to rescale it in `derivative()`. Do not. The
integrator's error estimate is built from the derivative it was given at
the state it holds; silently projecting that state means the estimate
describes a trajectory the solver is not on, and an implicit method's
Jacobian describes a system it is not solving.

Normalize in `output()` instead, where it changes nothing the solver
depends on, and report the norm so the drift is visible. With a decent
tolerance it stays within 1e-12 over a run of minutes, and a norm that
does not is telling you the tolerance is wrong -- which is exactly the
signal renormalizing throws away.
"""

import numpy as np

__all__ = [
    "body_to_inertial",
    "euler_from_quaternion",
    "inertia_and_inverse",
    "normalize_quaternion",
    "quaternion_from_euler",
    "quaternion_rate",
]


def normalize_quaternion(q):
    """`q` scaled to unit length. A zero quaternion is refused rather
    than quietly returning a division by nothing."""
    q = np.asarray(q, dtype=float)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("a zero quaternion has no attitude to describe")
    return q / norm


def quaternion_rate(q, omega):
    """dq/dt for a body turning at `omega` (rad/s, body axes).

    The half comes from the quaternion covering each rotation twice: a
    full turn of the body is half a turn of `q`.
    """
    q0, q1, q2, q3 = q
    p, r, s = omega
    return 0.5 * np.array(
        [
            -q1 * p - q2 * r - q3 * s,
            q0 * p + q2 * s - q3 * r,
            q0 * r - q1 * s + q3 * p,
            q0 * s + q1 * r - q2 * p,
        ]
    )


def body_to_inertial(q):
    """The rotation matrix of `q`: body vectors in, inertial out.

    Its transpose is the inertial-to-body rotation, which is how a
    constant inertial vector -- gravity, most often -- reaches the body
    frame.
    """
    q0, q1, q2, q3 = normalize_quaternion(q)
    return np.array(
        [
            [
                1 - 2 * (q2**2 + q3**2),
                2 * (q1 * q2 - q0 * q3),
                2 * (q1 * q3 + q0 * q2),
            ],
            [
                2 * (q1 * q2 + q0 * q3),
                1 - 2 * (q1**2 + q3**2),
                2 * (q2 * q3 - q0 * q1),
            ],
            [
                2 * (q1 * q3 - q0 * q2),
                2 * (q2 * q3 + q0 * q1),
                1 - 2 * (q1**2 + q2**2),
            ],
        ]
    )


def euler_from_quaternion(q):
    """(roll, pitch, yaw) in radians, the 3-2-1 sequence.

    Pitch is clipped into arcsin's domain, so a quaternion a hair off
    unit length gives an angle rather than a NaN. Straight up or down is
    a singularity of the *representation*, not of the quaternion -- yaw
    and roll stop being separable there, which is the whole reason the
    states are quaternions and only the report is Euler.
    """
    q0, q1, q2, q3 = normalize_quaternion(q)
    return np.array(
        [
            np.arctan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1**2 + q2**2)),
            np.arcsin(np.clip(2.0 * (q0 * q2 - q3 * q1), -1.0, 1.0)),
            np.arctan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2**2 + q3**2)),
        ]
    )


def quaternion_from_euler(roll, pitch, yaw):
    """The inverse of `euler_from_quaternion`, on the domain where the
    Euler angles are unambiguous."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def inertia_and_inverse(tensor, label="the inertia tensor"):
    """(I, I^-1) after checking that `tensor` can be one.

    Symmetric and positive definite are not pedantry: an unsymmetric
    tensor makes the kinetic energy ambiguous, and one that is not
    positive definite gives some axis a negative or infinite moment,
    which an integrator answers by diverging somewhere unrelated. Three
    blocks used to check this three ways with three messages.
    """
    inertia = np.atleast_2d(np.asarray(tensor, dtype=float))
    if inertia.shape != (3, 3):
        raise ValueError(f"{label} must be 3x3, got {inertia.shape}")
    if not np.allclose(inertia, inertia.T):
        raise ValueError(f"{label} must be symmetric")
    if np.min(np.linalg.eigvalsh(inertia)) <= 0.0:
        raise ValueError(f"{label} must be positive definite")
    return inertia, np.linalg.inv(inertia)
