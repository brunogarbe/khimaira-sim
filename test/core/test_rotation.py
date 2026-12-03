"""
The shared attitude kinematics.

This module exists because `aerospace`, `astro` and `jsbsim` each had
their own copy and had drifted apart on one decision -- whether to
renormalize the quaternion inside `derivative()`. The last test here
pins that decision, because it is the one a future copy would get wrong
again.
"""

import numpy as np
import pytest

from blocksim import RigidBody6DOF, Simulator, System, Constant
from blocksim.rotation import (
    body_to_inertial,
    euler_from_quaternion,
    inertia_and_inverse,
    normalize_quaternion,
    quaternion_from_euler,
    quaternion_rate,
)


def random_attitudes(count=30, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield rng.uniform(-1.0, 1.0, 3) * np.array([np.pi, np.pi / 2.2, np.pi])


# ==============================================================================
# quaternions
# ==============================================================================
def test_normalize_puts_a_quaternion_on_the_unit_sphere():
    q = normalize_quaternion([2.0, 0.0, 0.0, 0.0])
    assert np.allclose(q, [1.0, 0.0, 0.0, 0.0])
    assert np.linalg.norm(normalize_quaternion([1.0, 2.0, 3.0, 4.0])) == pytest.approx(
        1.0
    )


def test_a_zero_quaternion_is_refused():
    """It describes no attitude, and dividing by its length would say
    otherwise."""
    with pytest.raises(ValueError, match="no attitude"):
        normalize_quaternion([0.0, 0.0, 0.0, 0.0])


def test_the_euler_conversions_invert_each_other():
    for angles in random_attitudes():
        assert np.allclose(
            euler_from_quaternion(quaternion_from_euler(*angles)), angles, atol=1e-12
        )


def test_the_identity_quaternion_is_the_identity_rotation():
    assert np.allclose(body_to_inertial([1.0, 0.0, 0.0, 0.0]), np.eye(3))
    assert np.allclose(euler_from_quaternion([1.0, 0.0, 0.0, 0.0]), 0.0)


def test_the_rotation_matrix_is_a_rotation():
    for angles in random_attitudes():
        matrix = body_to_inertial(quaternion_from_euler(*angles))
        assert np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(matrix) == pytest.approx(1.0)


def test_the_matrix_agrees_with_the_angles_it_came_from():
    """Nose up by 10 degrees puts the body x axis 10 degrees above the
    horizon -- which pins the sign convention, not just the algebra."""
    forward = body_to_inertial(quaternion_from_euler(0.0, np.radians(10.0), 0.0)) @ [
        1.0,
        0.0,
        0.0,
    ]
    assert np.arcsin(-forward[2]) == pytest.approx(np.radians(10.0))

    # and yaw takes it round to the east
    east = body_to_inertial(quaternion_from_euler(0.0, 0.0, np.radians(90.0))) @ [
        1.0,
        0.0,
        0.0,
    ]
    assert np.allclose(east, [0.0, 1.0, 0.0], atol=1e-12)


def test_the_matrix_transpose_brings_an_inertial_vector_into_the_body():
    """Which is how gravity reaches the body frame, in three modules."""
    quaternion = quaternion_from_euler(0.0, np.radians(30.0), 0.0)
    gravity = body_to_inertial(quaternion).T @ np.array([0.0, 0.0, 1.0])
    assert gravity[0] == pytest.approx(-np.sin(np.radians(30.0)))
    assert gravity[2] == pytest.approx(np.cos(np.radians(30.0)))


def test_the_quaternion_rate_keeps_the_norm_constant():
    """d|q|^2/dt = 2 q . dq/dt, and the rate is built to make that zero
    exactly -- which is why the drift in a real run is round-off and not
    a modelling error."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = normalize_quaternion(rng.normal(size=4))
        omega = rng.normal(size=3)
        assert q @ quaternion_rate(q, omega) == pytest.approx(0.0, abs=1e-15)


def test_a_steady_spin_comes_back_round():
    """Integrated at a constant rate for exactly one revolution, the
    attitude returns to where it started."""
    omega = np.array([0.0, 0.0, 1.3])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    steps = 200000
    dt = (2 * np.pi / 1.3) / steps
    for _ in range(steps):  # plain Euler, small steps: the point is the algebra
        q = q + dt * quaternion_rate(q, omega)
    q = normalize_quaternion(q)
    assert abs(euler_from_quaternion(q)[2]) < 1e-3


# ==============================================================================
# inertia
# ==============================================================================
def test_the_inverse_is_the_inverse():
    tensor, inverse = inertia_and_inverse(np.diag([2.0, 3.0, 4.0]))
    assert np.allclose(tensor @ inverse, np.eye(3))


def test_a_full_tensor_with_products_of_inertia_is_accepted():
    given = np.array([[10.0, -1.0, -2.0], [-1.0, 12.0, -0.5], [-2.0, -0.5, 15.0]])
    tensor, inverse = inertia_and_inverse(given)
    assert np.allclose(tensor, given)
    assert np.allclose(tensor @ inverse, np.eye(3), atol=1e-12)


@pytest.mark.parametrize(
    "bad, message",
    [
        (np.eye(2), "3x3"),
        (np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), "symmetric"),
        (np.diag([1.0, -1.0, 1.0]), "positive definite"),
        (np.diag([1.0, 0.0, 1.0]), "positive definite"),
    ],
)
def test_an_impossible_tensor_is_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        inertia_and_inverse(bad)


def test_the_label_reaches_the_message():
    """Three blocks used to raise three different messages for this; now
    they pass their own name in."""
    with pytest.raises(ValueError, match="the 737 tensor"):
        inertia_and_inverse(np.diag([1.0, -1.0, 1.0]), "the 737 tensor")


# ==============================================================================
# the decision this module exists to make once
# ==============================================================================
def test_the_rigid_body_no_longer_normalizes_inside_its_derivative():
    """It used to, and that silently projects the state the integrator
    is holding -- so its error estimate stops describing the trajectory
    it is on. Feeding a deliberately off-unit quaternion in must give a
    derivative built from that quaternion, not from a rescaled one.
    """
    block = RigidBody6DOF(mass=2.0, inertia=np.eye(3))
    state = np.zeros(13)
    state[3:6] = [10.0, 0.0, 0.0]  # body velocity
    state[6:10] = [2.0, 0.0, 0.0, 0.0]  # twice unit length, on purpose
    state[10:13] = [0.0, 0.0, 0.0]

    dx = block.derivative(0.0, state, np.zeros(6))
    # position rate uses the NORMALIZED attitude, which is a rotation
    assert np.allclose(dx[0:3], [10.0, 0.0, 0.0])
    # and the quaternion rate is linear in q, so twice q gives twice the
    # rate -- the signature of not having been rescaled
    state[10:13] = [0.0, 0.5, 0.0]
    doubled = block.derivative(0.0, state, np.zeros(6))[6:10]
    state[6:10] = [1.0, 0.0, 0.0, 0.0]
    single = block.derivative(0.0, state, np.zeros(6))[6:10]
    assert np.allclose(doubled, 2.0 * single)


def test_a_tumbling_rigid_body_holds_its_quaternion_norm():
    """The drift is round-off, not a modelling error -- which is what
    makes reporting it useful instead of hiding it."""
    block = RigidBody6DOF(mass=1.0, inertia=np.diag([1.0, 2.0, 3.0]))
    block.x0 = np.concatenate(
        [np.zeros(3), np.zeros(3), [1.0, 0, 0, 0], [0.4, 0.1, 0.05]]
    )

    system = System()
    system.add(block)
    torque = system.add(Constant([0.0] * 6, name="free"))
    for port in range(6):
        system.connect(torque, port, block, port)
    system.compile()

    result = Simulator(system, method="RK45", rtol=1e-12, atol=1e-14).run(0.0, 60.0)
    index = system.blocks_spec[block].output_index
    quaternion = np.vstack([result.y[index[6 + k]] for k in range(4)])
    norms = np.linalg.norm(quaternion, axis=0)
    assert np.max(np.abs(norms - 1.0)) < 1e-9
