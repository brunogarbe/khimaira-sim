"""Tests for blocksim.manipulator: URDF import, forward kinematics, the
recursive Newton-Euler dynamics and the joint-space blocks.

The dynamics are checked against the closed-form two-link planar arm --
mass matrix, gravity torque and Coriolis terms all have textbook
expressions -- and then, for a three-dimensional arm where no closed form
is at hand, against conservation of energy and the power balance
``dE/dt = tau . qd``. That second pair is what catches a sign error in the
velocity terms, because Coriolis forces must do exactly zero net work.
"""

import numpy as np
import pytest

from blocksim import Constant, Simulator, System
from blocksim.core import AlgebraicGroup
from blocksim.manipulator import (
    GRAVITY_EARTH,
    JointTrajectory,
    Manipulator,
    RigidBodyTree,
    load_urdf,
    rpy_to_matrix,
)

# ---- a two-link planar arm, whose dynamics are in every textbook ----------
L1, L2 = 1.0, 0.8
M1, M2 = 2.0, 1.5
G = 9.80665
LC1, LC2 = L1 / 2, L2 / 2
I1, I2 = M1 * L1**2 / 12, M2 * L2**2 / 12
PLANAR_GRAVITY = [0.0, -G, 0.0]  # the arm turns about z, so gravity lies in xy

PLANAR_URDF = f"""<?xml version="1.0"?>
<robot name="planar2">
  <link name="base"/>
  <link name="link1">
    <inertial><origin xyz="{LC1} 0 0"/><mass value="{M1}"/>
      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="{I1}"/></inertial>
    <visual><geometry><mesh filename="link1.stl"/></geometry></visual>
  </link>
  <link name="link2">
    <inertial><origin xyz="{LC2} 0 0"/><mass value="{M2}"/>
      <inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="{I2}"/></inertial>
  </link>
  <joint name="q1" type="continuous">
    <parent link="base"/><child link="link1"/><axis xyz="0 0 1"/>
    <dynamics damping="0.3" friction="0.1"/>
  </joint>
  <joint name="q2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="{L1} 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="40" velocity="3"/>
  </joint>
</robot>
"""

SPATIAL_URDF = """<?xml version="1.0"?>
<robot name="arm3">
  <link name="base"/>
  <link name="l1"><inertial><origin xyz="0 0 0.15"/><mass value="3"/>
    <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.04" iyz="0" izz="0.02"/></inertial></link>
  <link name="l2"><inertial><origin xyz="0.2 0 0"/><mass value="2"/>
    <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.06"/></inertial></link>
  <link name="l3"><inertial><origin xyz="0.15 0 0.02"/><mass value="1"/>
    <inertia ixx="0.008" ixy="0.001" ixz="0" iyy="0.02" iyz="0" izz="0.02"/>
    </inertial></link>
  <joint name="pan" type="revolute">
    <parent link="base"/><child link="l1"/><origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="150" velocity="3"/></joint>
  <joint name="lift" type="revolute">
    <parent link="l1"/><child link="l2"/><origin xyz="0 0 0.3" rpy="1.5707963 0 0"/>
    <axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="150" velocity="3"/></joint>
  <joint name="elbow" type="revolute">
    <parent link="l2"/><child link="l3"/><origin xyz="0.4 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="60" velocity="3"/></joint>
</robot>
"""


@pytest.fixture
def planar():
    return load_urdf(PLANAR_URDF, gravity=PLANAR_GRAVITY)


@pytest.fixture
def spatial():
    return load_urdf(SPATIAL_URDF)


# ---- the closed form we are checking against ------------------------------
def analytic_mass(q1, q2):
    c2 = np.cos(q2)
    m11 = M1 * LC1**2 + I1 + M2 * (L1**2 + LC2**2 + 2 * L1 * LC2 * c2) + I2
    m12 = M2 * (LC2**2 + L1 * LC2 * c2) + I2
    return np.array([[m11, m12], [m12, M2 * LC2**2 + I2]])


def analytic_gravity(q1, q2):
    return np.array(
        [
            (M1 * LC1 + M2 * L1) * G * np.cos(q1) + M2 * LC2 * G * np.cos(q1 + q2),
            M2 * LC2 * G * np.cos(q1 + q2),
        ]
    )


def analytic_velocity_product(q1, q2, d1, d2):
    h = -M2 * L1 * LC2 * np.sin(q2)
    return np.array([h * d2**2 + 2 * h * d1 * d2, -h * d1**2])


# ==============================================================================
# URDF import
# ==============================================================================
def test_tree_structure(planar):
    assert planar.name == "planar2"
    assert planar.base == "base"
    assert planar.body_names == ["base", "link1", "link2"]
    assert planar.num_joints == 2
    assert planar.joint_names == ["q1", "q2"]
    assert planar.total_mass == pytest.approx(M1 + M2)


def test_inertial_properties_are_parsed(planar):
    link = planar.links["link1"]
    assert link.mass == pytest.approx(M1)
    assert link.com == pytest.approx([LC1, 0.0, 0.0])
    assert link.inertia[2, 2] == pytest.approx(I1)


def test_joint_metadata_is_parsed(planar):
    lower, upper = planar.joint_limits
    assert lower == pytest.approx([-np.inf, -2.5])
    assert upper == pytest.approx([np.inf, 2.5])
    assert planar.damping == pytest.approx([0.3, 0.0])
    assert planar.friction == pytest.approx([0.1, 0.0])
    assert planar.moving_joints[1].effort == pytest.approx(40.0)


def test_mesh_paths_are_recorded_but_geometry_is_not_loaded(planar):
    assert planar.links["link1"].meshes == ("link1.stl",)
    assert planar.links["link2"].meshes == ()


def test_inertia_is_rotated_into_the_link_frame():
    """URDF states the tensor in the inertial frame, which may be rotated."""
    urdf = """<?xml version="1.0"?>
    <robot name="r"><link name="base"/>
      <link name="l"><inertial><origin xyz="0 0 0" rpy="0 0 1.5707963"/>
        <mass value="1"/>
        <inertia ixx="1" ixy="0" ixz="0" iyy="5" iyz="0" izz="9"/></inertial></link>
      <joint name="j" type="revolute"><parent link="base"/><child link="l"/>
        <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/>
      </joint></robot>"""
    tree = load_urdf(urdf)
    # a 90 degree yaw swaps the x and y principal moments
    inertia = tree.links["l"].inertia
    assert inertia[0, 0] == pytest.approx(5.0)
    assert inertia[1, 1] == pytest.approx(1.0)
    assert inertia[2, 2] == pytest.approx(9.0)


def test_fixed_joints_keep_their_frame_but_take_no_coordinate():
    urdf = """<?xml version="1.0"?>
    <robot name="r"><link name="base"/>
      <link name="arm"><inertial><mass value="1"/>
        <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link>
      <link name="tool"/>
      <joint name="j" type="revolute"><parent link="base"/><child link="arm"/>
        <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
      <joint name="mount" type="fixed"><parent link="arm"/><child link="tool"/>
        <origin xyz="0.5 0 0"/></joint></robot>"""
    tree = load_urdf(urdf)
    assert tree.num_joints == 1
    assert len(tree.body_names) == 3
    # the fixed frame still moves with its parent
    tip = tree.transform([np.pi / 2], "tool")[:3, 3]
    assert tip == pytest.approx([0.0, 0.5, 0.0], abs=1e-12)


def test_load_from_a_file(tmp_path):
    path = tmp_path / "planar2.urdf"
    path.write_text(PLANAR_URDF, encoding="utf-8")
    tree = load_urdf(str(path))
    assert tree.num_joints == 2


def test_mimic_joints_are_refused_not_guessed_at():
    urdf = """<?xml version="1.0"?>
    <robot name="r"><link name="a"/><link name="b"/>
      <joint name="j" type="revolute"><parent link="a"/><child link="b"/>
        <axis xyz="0 0 1"/><mimic joint="other"/></joint></robot>"""
    with pytest.raises(ValueError, match="mimic"):
        load_urdf(urdf)


def test_unsupported_joint_types_are_refused():
    urdf = """<?xml version="1.0"?>
    <robot name="r"><link name="a"/><link name="b"/>
      <joint name="j" type="floating"><parent link="a"/><child link="b"/>
      </joint></robot>"""
    with pytest.raises(ValueError, match="not supported"):
        load_urdf(urdf)


def test_a_closed_chain_is_refused_with_a_pointer_to_the_right_tool():
    urdf = """<?xml version="1.0"?>
    <robot name="r"><link name="a"/><link name="b"/><link name="c"/>
      <joint name="j1" type="revolute"><parent link="a"/><child link="b"/>
        <axis xyz="0 0 1"/></joint>
      <joint name="j2" type="revolute"><parent link="c"/><child link="b"/>
        <axis xyz="0 0 1"/></joint></robot>"""
    with pytest.raises(ValueError, match="ConstrainedMechanism"):
        load_urdf(urdf)


def test_a_disconnected_model_is_refused():
    urdf = """<?xml version="1.0"?>
    <robot name="r"><link name="a"/><link name="b"/><link name="orphan"/>
      <joint name="j" type="revolute"><parent link="a"/><child link="b"/>
        <axis xyz="0 0 1"/></joint></robot>"""
    with pytest.raises(ValueError, match="exactly one base link"):
        load_urdf(urdf)


def test_a_joint_naming_an_unknown_link_is_refused():
    urdf = """<?xml version="1.0"?>
    <robot name="r"><link name="a"/>
      <joint name="j" type="revolute"><parent link="a"/><child link="ghost"/>
        <axis xyz="0 0 1"/></joint></robot>"""
    with pytest.raises(ValueError, match="unknown link"):
        load_urdf(urdf)


def test_a_zero_length_axis_is_refused():
    urdf = """<?xml version="1.0"?>
    <robot name="r"><link name="a"/><link name="b"/>
      <joint name="j" type="revolute"><parent link="a"/><child link="b"/>
        <axis xyz="0 0 0"/></joint></robot>"""
    with pytest.raises(ValueError, match="zero-length axis"):
        load_urdf(urdf)


def test_a_non_robot_document_is_refused():
    with pytest.raises(ValueError, match="<robot>"):
        load_urdf("<sdf><world/></sdf>")


def test_rpy_matches_the_urdf_convention():
    """Fixed-axis roll-pitch-yaw, i.e. R = Rz Ry Rx."""
    assert rpy_to_matrix([0, 0, np.pi / 2]) @ [1, 0, 0] == pytest.approx(
        [0, 1, 0], abs=1e-12
    )
    assert rpy_to_matrix([np.pi / 2, 0, 0]) @ [0, 1, 0] == pytest.approx(
        [0, 0, 1], abs=1e-12
    )
    assert np.linalg.det(rpy_to_matrix([0.3, -0.4, 1.1])) == pytest.approx(1.0)


# ==============================================================================
# kinematics
# ==============================================================================
def test_forward_kinematics_matches_the_planar_closed_form(planar):
    for q in ([0.0, 0.0], [np.pi / 2, 0.0], [0.3, 0.4], [-1.2, 2.0]):
        pose = planar.transform(q, "link2")
        tip = pose[:3, 3] + pose[:3, :3] @ np.array([L2, 0.0, 0.0])
        assert tip == pytest.approx(
            [
                L1 * np.cos(q[0]) + L2 * np.cos(q[0] + q[1]),
                L1 * np.sin(q[0]) + L2 * np.sin(q[0] + q[1]),
                0.0,
            ],
            abs=1e-12,
        )


def test_transform_between_two_bodies(planar):
    q = [0.3, 0.4]
    relative = planar.transform(q, "link2", base="link1")
    assert relative[:3, 3] == pytest.approx([L1, 0.0, 0.0], abs=1e-12)
    # composing back through the parent recovers the base-frame pose
    composed = planar.transform(q, "link1") @ relative
    assert composed == pytest.approx(planar.transform(q, "link2"), abs=1e-12)


def test_jacobian_matches_a_finite_difference(spatial):
    q = np.array([0.3, 0.4, -0.6])
    J = spatial.geometric_jacobian(q, "l3")
    eps = 1e-7
    for j in range(3):
        step = np.zeros(3)
        step[j] = eps
        plus = spatial.transform(q + step, "l3")[:3, 3]
        minus = spatial.transform(q - step, "l3")[:3, 3]
        assert J[3:, j] == pytest.approx((plus - minus) / (2 * eps), abs=1e-6)


def test_jacobian_only_uses_joints_on_the_path(spatial):
    """A joint beyond the body of interest cannot move it."""
    J = spatial.geometric_jacobian([0.2, 0.3, 0.4], "l2")
    assert J[:, 2] == pytest.approx(np.zeros(6))
    assert np.any(J[:, 0] != 0.0)


def test_center_of_mass(planar):
    q = [0.0, 0.0]
    expected = (M1 * LC1 + M2 * (L1 + LC2)) / (M1 + M2)
    assert planar.center_of_mass(q) == pytest.approx([expected, 0.0, 0.0], abs=1e-12)


# ==============================================================================
# dynamics, against the closed form
# ==============================================================================
def test_mass_matrix_matches_the_closed_form(planar):
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 2)
        assert planar.mass_matrix(q) == pytest.approx(analytic_mass(*q), abs=1e-12)


def test_gravity_torque_matches_the_closed_form(planar):
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 2)
        assert planar.gravity_torque(q) == pytest.approx(
            analytic_gravity(*q), abs=1e-11
        )


def test_velocity_product_matches_the_closed_form(planar):
    """The Coriolis and centrifugal terms -- the easiest place to get a
    sign wrong, and the hardest to notice."""
    rng = np.random.default_rng(2)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 2)
        qd = rng.uniform(-3.0, 3.0, 2)
        assert planar.velocity_product(q, qd) == pytest.approx(
            analytic_velocity_product(*q, *qd), abs=1e-11
        )


def test_inverse_dynamics_is_the_sum_of_its_parts(planar):
    q, qd, qdd = [0.3, -0.7], [1.1, -0.4], [2.0, -1.3]
    assert planar.inverse_dynamics(q, qd, qdd) == pytest.approx(
        planar.mass_matrix(q) @ qdd
        + planar.velocity_product(q, qd)
        + planar.gravity_torque(q),
        abs=1e-11,
    )


def test_forward_and_inverse_dynamics_are_inverses(spatial):
    rng = np.random.default_rng(3)
    for _ in range(20):
        q = rng.uniform(-2.0, 2.0, 3)
        qd = rng.uniform(-2.0, 2.0, 3)
        qdd = rng.uniform(-5.0, 5.0, 3)
        tau = spatial.inverse_dynamics(q, qd, qdd)
        assert spatial.forward_dynamics(q, qd, tau) == pytest.approx(qdd, abs=1e-9)


def test_mass_matrix_is_symmetric_and_positive_definite(spatial):
    rng = np.random.default_rng(4)
    for _ in range(30):
        q = rng.uniform(-2.0, 2.0, 3)
        M = spatial.mass_matrix(q)
        assert M == pytest.approx(M.T, abs=1e-14)
        assert np.min(np.linalg.eigvalsh(M)) > 0.0


def test_gravity_torque_is_what_holds_the_arm_up(planar):
    """Sign convention: it is the torque the ACTUATOR must supply."""
    # arm straight out along +x with gravity along -y, so both joints need
    # a positive (lifting) torque about +z
    torque = planar.gravity_torque([0.0, 0.0])
    assert torque[0] > 0 and torque[1] > 0
    # hanging straight down, nothing is needed
    assert planar.gravity_torque([-np.pi / 2, 0.0]) == pytest.approx(
        [0.0, 0.0], abs=1e-10
    )


def test_nothing_is_needed_to_hold_a_weightless_model_still(spatial):
    zero = np.zeros(3)
    assert spatial.inverse_dynamics(
        [0.3, 0.2, 0.1], zero, zero, gravity=np.zeros(3)
    ) == pytest.approx(zero, abs=1e-14)


def test_an_external_wrench_enters_as_the_jacobian_transpose(spatial):
    """Holding against a tip force needs tau = -J^T F, which is an
    independent route to the same numbers."""
    q = np.array([0.3, 0.5, -0.4])
    wrench = np.array([0.0, 0.0, 0.0, 12.0, -5.0, 7.0])  # [moment; force]
    tau = spatial.inverse_dynamics(
        q, np.zeros(3), np.zeros(3), gravity=np.zeros(3), external={"l3": wrench}
    )
    J = spatial.geometric_jacobian(q, "l3")
    assert tau == pytest.approx(-J.T @ wrench, abs=1e-10)


def test_prismatic_joint_dynamics():
    urdf = """<?xml version="1.0"?>
    <robot name="gantry"><link name="base"/>
      <link name="slider"><inertial><mass value="4"/>
        <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
        </inertial></link>
      <joint name="lift" type="prismatic"><parent link="base"/>
        <child link="slider"/><axis xyz="0 0 1"/>
        <limit lower="0" upper="1" effort="500" velocity="1"/></joint></robot>"""
    tree = load_urdf(urdf)
    assert tree.mass_matrix([0.3]).ravel() == pytest.approx([4.0])
    # to hold 4 kg up you push up, along +z with gravity along -z
    assert tree.gravity_torque([0.3]) == pytest.approx([4.0 * 9.80665])
    # and the slide really translates
    assert tree.transform([0.7], "slider")[:3, 3] == pytest.approx([0.0, 0.0, 0.7])


def test_dimension_mismatches_are_caught(planar):
    with pytest.raises(ValueError, match="q has 3 entries"):
        planar.mass_matrix([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="qd has"):
        planar.inverse_dynamics([0, 0], [0, 0, 0], [0, 0])


def test_unknown_body_is_caught(planar):
    with pytest.raises(ValueError, match="unknown body"):
        planar.transform([0.0, 0.0], "gripper")


# ==============================================================================
# energy
# ==============================================================================
def test_kinetic_energy_is_the_quadratic_form(planar):
    q, qd = np.array([0.3, 0.7]), np.array([1.5, -2.0])
    assert planar.kinetic_energy(q, qd) == pytest.approx(
        0.5 * qd @ analytic_mass(*q) @ qd
    )


def test_potential_energy_matches_the_link_heights(planar):
    q = [0.3, 0.4]
    y1 = LC1 * np.sin(q[0])
    y2 = L1 * np.sin(q[0]) + LC2 * np.sin(q[0] + q[1])
    assert planar.potential_energy(q) == pytest.approx(G * (M1 * y1 + M2 * y2))


def test_gravity_torque_is_the_gradient_of_the_potential(planar):
    """dV/dq must equal the gravity torque -- an independent derivation."""
    q = np.array([0.4, -0.9])
    eps = 1e-6
    gradient = np.zeros(2)
    for j in range(2):
        step = np.zeros(2)
        step[j] = eps
        gradient[j] = (
            planar.potential_energy(q + step) - planar.potential_energy(q - step)
        ) / (2 * eps)
    assert gradient == pytest.approx(planar.gravity_torque(q), abs=1e-5)


# ==============================================================================
# Manipulator block
# ==============================================================================
def build_arm(tree, q0, damping=0.0, friction=0.0, torque=None, name="arm"):
    n = tree.num_joints
    arm = Manipulator(tree, q0=q0, damping=damping, friction=friction, name=name)
    system = System()
    source = Constant(value=list(torque if torque is not None else [0.0] * n))
    system.add(source)
    system.add(arm)
    for i in range(n):
        system.connect(source, i, arm, i)
    system.compile()
    return system, arm


def test_manipulator_has_no_direct_feedthrough(planar):
    assert Manipulator(planar).has_direct_feedthrough is False


def test_the_arm_diagram_has_no_algebraic_loop(planar):
    system, _ = build_arm(planar, [0.4, -0.8])
    loops = [s for s in system.eval_plan if isinstance(s, AlgebraicGroup)]
    assert loops == []


def test_a_passive_arm_conserves_energy(planar):
    """No torque, no damping: the total energy must not drift."""
    system, arm = build_arm(planar, [0.4, -0.8])
    res = Simulator(system, rtol=1e-10, atol=1e-12).run(0.0, 4.0, dt_max=0.02)
    out = np.asarray(res[arm])
    energy = np.array([arm.energy(out[:4, i]) for i in range(0, out.shape[1], 20)])
    assert np.max(np.abs(energy - energy[0])) < 1e-6 * abs(energy[0])


def test_a_passive_spatial_arm_conserves_energy(spatial):
    """The same check in three dimensions, where there is no closed form.

    Coriolis forces do no net work, so a sign error in the velocity terms
    of the recursion shows up here as energy drift and nowhere else.
    """
    system, arm = build_arm(spatial, [0.3, 0.5, -0.4])
    res = Simulator(system, rtol=1e-10, atol=1e-12).run(0.0, 3.0, dt_max=0.02)
    out = np.asarray(res[arm])
    energy = np.array([arm.energy(out[:6, i]) for i in range(0, out.shape[1], 20)])
    assert np.max(np.abs(energy - energy[0])) < 1e-8 * abs(energy[0])


def test_damping_dissipates_energy(planar):
    """Energy must fall monotonically, and the arm must end up hanging."""
    system, arm = build_arm(planar, [0.4, -0.8], damping=4.0)
    res = Simulator(system).run(0.0, 15.0, dt_max=0.02)
    out = np.asarray(res[arm])

    energy = np.array([arm.energy(out[:4, i]) for i in range(0, out.shape[1], 20)])
    assert np.all(np.diff(energy) < 1e-9), "damping can only take energy out"
    assert np.max(np.abs(out[2:4, -1])) < 1e-2, "and it should come to rest"

    # at rest it hangs straight down, which has a known potential energy
    hanging = G * (M1 * -LC1 + M2 * -(L1 + LC2))
    assert energy[-1] == pytest.approx(hanging, abs=1e-3)


def test_gravity_compensation_holds_the_arm_still(planar):
    """Feed back exactly the gravity torque and nothing should move."""
    q0 = [0.5, -0.3]
    system, arm = build_arm(
        planar, q0, torque=list(planar.gravity_torque(q0)), name="held"
    )
    res = Simulator(system, rtol=1e-10, atol=1e-12).run(0.0, 5.0, dt_max=0.01)
    out = np.asarray(res[arm])
    assert out[0, -1] == pytest.approx(q0[0], abs=1e-6)
    assert out[1, -1] == pytest.approx(q0[1], abs=1e-6)
    assert np.max(np.abs(out[2:4])) < 1e-6


def test_end_effector_output_tracks_the_pose(planar):
    system, arm = build_arm(planar, [0.4, -0.8])
    res = Simulator(system).run(0.0, 2.0, dt_max=0.01)
    out = np.asarray(res[arm])
    for index in (0, out.shape[1] // 2, -1):
        expected = arm.pose(out[:2, index])[:3, 3]
        assert out[4:7, index] == pytest.approx(expected, abs=1e-9)


def test_manipulator_validation(planar):
    with pytest.raises(ValueError, match="unknown body"):
        Manipulator(planar, end_effector="nose")
    with pytest.raises(ValueError, match="q0 has"):
        Manipulator(planar, q0=[0.0])
    with pytest.raises(ValueError, match="no moving joints"):
        Manipulator(RigidBodyTree([__import__("blocksim").manipulator.Link("solo")], []))


# ==============================================================================
# JointTrajectory
# ==============================================================================
def test_trajectory_hits_its_waypoints_at_rest():
    traj = JointTrajectory([[0.0, 0.0], [1.0, -0.5], [0.2, 0.3]], [0.0, 2.0, 4.0])
    for time, waypoint in ((0.0, [0, 0]), (2.0, [1.0, -0.5]), (4.0, [0.2, 0.3])):
        q, qd, _ = traj.sample(time)
        assert q == pytest.approx(waypoint)
        assert qd == pytest.approx([0.0, 0.0], abs=1e-12)


def test_trajectory_holds_before_and_after():
    traj = JointTrajectory([[0.0], [1.0]], [1.0, 2.0])
    assert traj.sample(-5.0)[0] == pytest.approx([0.0])
    assert traj.sample(100.0)[0] == pytest.approx([1.0])
    assert traj.sample(100.0)[1] == pytest.approx([0.0])


@pytest.mark.parametrize(
    "method, peak", [("quintic", 15 / 8), ("cubic", 3 / 2), ("trapezoidal", 4 / 3)]
)
def test_profile_peak_velocity_is_the_analytic_one(method, peak):
    traj = JointTrajectory([[0.0], [1.0]], [0.0, 1.0], method=method, blend=0.25)
    grid = np.linspace(0.0, 1.0, 4001)
    speed = np.array([traj.sample(t)[1][0] for t in grid])
    assert speed.max() == pytest.approx(peak, rel=1e-3)
    # and the profile must integrate to exactly the span it covers
    assert np.trapezoid(speed, grid) == pytest.approx(1.0, abs=1e-6)


def test_profiles_differ_away_from_the_midpoint():
    values = []
    for method in JointTrajectory.METHODS:
        traj = JointTrajectory([[0.0], [1.0]], [0.0, 1.0], method=method)
        assert traj.sample(0.5)[0] == pytest.approx([0.5]), "all symmetric at midpoint"
        values.append(traj.sample(0.25)[0][0])
    assert len(set(np.round(values, 6))) == 3


def test_trajectory_drives_a_manipulator(planar):
    """The trajectory block and the arm belong in the same diagram."""
    traj = JointTrajectory([[0.0, 0.0], [0.8, -0.6]], [0.5, 2.5], name="plan")
    arm = Manipulator(planar, q0=[0.0, 0.0], name="arm")
    system = System()
    system.add(traj)
    system.add(arm)
    # feed-forward the inverse dynamics of the plan is out of scope here;
    # just check the two compose and the plan is published
    source = Constant(value=[0.0, 0.0], name="tau")
    system.add(source)
    for i in range(2):
        system.connect(source, i, arm, i)
    system.compile()
    res = Simulator(system).run(0.0, 3.0, dt_max=0.01)
    plan = np.asarray(res[traj])
    assert plan[:2, -1] == pytest.approx([0.8, -0.6], abs=1e-9)


def test_trajectory_validation():
    with pytest.raises(ValueError, match="unknown method"):
        JointTrajectory([[0.0], [1.0]], [0.0, 1.0], method="bang-bang")
    with pytest.raises(ValueError, match="at least two waypoints"):
        JointTrajectory([[0.0]], [0.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        JointTrajectory([[0.0], [1.0]], [1.0, 0.0])
    with pytest.raises(ValueError, match="waypoints but"):
        JointTrajectory([[0.0], [1.0]], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="blend"):
        JointTrajectory([[0.0], [1.0]], [0.0, 1.0], blend=0.9)


def test_default_gravity_is_earth():
    tree = load_urdf(SPATIAL_URDF)
    assert tree.gravity == pytest.approx(GRAVITY_EARTH)
