"""
Robot manipulators: URDF import, rigid-body dynamics, and a joint-space block.

    load_urdf("ur5.urdf") -> RigidBodyTree -> Manipulator block -> a diagram

WHAT THIS IS FOR
    khimsim is an ODE and hybrid-event engine, not a contact physics engine,
    so the part of robotics that belongs here is rigid-body dynamics in
    GENERALIZED COORDINATES -- the layer Pinocchio and Drake sit on and that
    Gazebo, MuJoCo and Isaac are built over. There is no collision
    detection, no broadphase and no complementarity solver, and there should
    not be: general multi-contact needs machinery that would define the
    whole project rather than fit inside it. A SINGLE contact -- an end
    stop, a foot touchdown, a gripper closing -- is expressible today as a
    zero-crossing event, and that is the honest boundary.

    What you get instead of a physics engine is the loop AROUND the arm:
    a torque controller on one clock, an outer position loop on another,
    motor electrical dynamics as continuous states, encoder quantisation,
    joint flexibility, and a bus in between -- all in one diagram, solved
    together. Pinocchio computes M(q) faster than this ever will; it does
    not give you the loop.

HOW THE DYNAMICS ARE COMPUTED
    `inverse_dynamics` is the recursive Newton-Euler algorithm in its 3D
    form (Featherstone, *Rigid Body Dynamics Algorithms*; Craig,
    *Introduction to Robotics*), with gravity folded in as a base
    acceleration.

    `mass_matrix` is then built COLUMN BY COLUMN from that same routine,
    each column being the inverse dynamics of a unit joint acceleration
    with gravity and velocity switched off. That is O(n^3) where the
    composite rigid body algorithm is O(n^2) -- irrelevant below a few tens
    of joints, and worth it: the mass matrix cannot drift out of agreement
    with the inverse dynamics, because it IS the inverse dynamics.

WHAT THE URDF READER TAKES
    Links (mass, centre of mass, inertia tensor) and joints (revolute,
    continuous, prismatic and fixed, with axis, origin, limits, damping and
    friction). Mesh, visual and collision paths are recorded but the
    geometry is NOT loaded -- nothing here renders or collides, so it would
    be dead weight. `mimic` joints, `floating` and `planar` joints, and
    xacro macros are refused with an explanatory error rather than silently
    mis-parsed; xacro is a preprocessor, so expand it first.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .core import Block
from ._logging import get_logger

__all__ = [
    "GRAVITY_EARTH",
    "Joint",
    "JointTrajectory",
    "Link",
    "Manipulator",
    "RigidBodyTree",
    "load_urdf",
    "rpy_to_matrix",
]

log = get_logger("manipulator")

GRAVITY_EARTH = np.array([0.0, 0.0, -9.80665])

#: joint types the reader understands. `continuous` is a revolute joint
#: without limits, and behaves identically here.
REVOLUTE = ("revolute", "continuous")
SUPPORTED_JOINTS = REVOLUTE + ("prismatic", "fixed")


# ==========================================================================
# small rotation helpers
# ==========================================================================
def rpy_to_matrix(rpy):
    """URDF fixed-axis roll-pitch-yaw to a rotation matrix, R = Rz Ry Rx."""
    roll, pitch, yaw = (float(v) for v in rpy)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_rotation(axis, angle):
    """Rodrigues' formula for a rotation of `angle` about a unit `axis`."""
    k = np.asarray(axis, dtype=float)
    K = _skew(k)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def _skew(v):
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
    )


def _homogeneous(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# ==========================================================================
# model
# ==========================================================================
@dataclass
class Link:
    """One rigid body.

    `com` is the centre of mass in the LINK frame, and `inertia` is the
    inertia tensor about the centre of mass, already rotated into the link
    frame (URDF states it in the inertial frame, which may be rotated).
    """

    name: str
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    inertia: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    meshes: tuple = ()  # recorded, never loaded

    def __post_init__(self):
        self.com = np.asarray(self.com, dtype=float).reshape(3)
        self.inertia = np.asarray(self.inertia, dtype=float).reshape(3, 3)


@dataclass
class Joint:
    """One joint, connecting `parent` to `child`.

    `origin_xyz` / `origin_rpy` place the joint frame in the parent link
    frame; `axis` is a unit vector in the joint frame.
    """

    name: str
    joint_type: str
    parent: str
    child: str
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    origin_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3))
    origin_rpy: np.ndarray = field(default_factory=lambda: np.zeros(3))
    lower: float = -np.inf
    upper: float = np.inf
    effort: float = np.inf
    velocity: float = np.inf
    damping: float = 0.0
    friction: float = 0.0

    def __post_init__(self):
        if self.joint_type not in SUPPORTED_JOINTS:
            raise ValueError(
                f"joint {self.name!r}: type {self.joint_type!r} is not supported; "
                f"this reader handles {', '.join(SUPPORTED_JOINTS)}"
            )
        self.origin_xyz = np.asarray(self.origin_xyz, dtype=float).reshape(3)
        self.origin_rpy = np.asarray(self.origin_rpy, dtype=float).reshape(3)
        axis = np.asarray(self.axis, dtype=float).reshape(3)
        norm = np.linalg.norm(axis)
        if self.joint_type != "fixed":
            if norm < 1e-12:
                raise ValueError(f"joint {self.name!r} has a zero-length axis")
            axis = axis / norm
        self.axis = axis
        self._origin_R = rpy_to_matrix(self.origin_rpy)

    @property
    def is_fixed(self) -> bool:
        return self.joint_type == "fixed"

    def transform(self, q: float = 0.0):
        """(R, t) taking a vector from the CHILD frame into the PARENT."""
        if self.joint_type in REVOLUTE:
            return self._origin_R @ _axis_rotation(self.axis, q), self.origin_xyz
        if self.joint_type == "prismatic":
            return self._origin_R, self.origin_xyz + self._origin_R @ (self.axis * q)
        return self._origin_R, self.origin_xyz


class RigidBodyTree:
    """A kinematic tree of rigid bodies, with dynamics.

    Bodies are held in topological order, so a parent always precedes its
    children and the recursions below are simple loops rather than
    traversals. `q` is the vector of MOVING joint coordinates in that same
    order; fixed joints keep their frames but take no coordinate.

    Not manipulator-specific despite the module name -- any tree works,
    including legs and grippers. Closed chains are not a tree: model those
    with :class:`~khimsim.mechanics.ConstrainedMechanism`, which already
    carries holonomic loop-closure constraints and their multipliers.
    """

    def __init__(self, links, joints, name: str = "robot", gravity=None):
        self.name = name
        self.links = {link.name: link for link in links}
        if len(self.links) != len(list(links)):
            raise ValueError("duplicate link names in the model")
        self.joints = list(joints)
        self.gravity = (
            GRAVITY_EARTH if gravity is None else np.asarray(gravity, dtype=float)
        )
        self._build_tree()

    # ---- topology ----------------------------------------------------------
    def _build_tree(self):
        children = {}
        joint_to_parent = {}
        for joint in self.joints:
            for side in (joint.parent, joint.child):
                if side not in self.links:
                    raise ValueError(
                        f"joint {joint.name!r} refers to unknown link {side!r}"
                    )
            if joint.child in joint_to_parent:
                raise ValueError(
                    f"link {joint.child!r} has two parent joints; this is a closed "
                    f"chain, not a tree -- use ConstrainedMechanism for loops"
                )
            joint_to_parent[joint.child] = joint
            children.setdefault(joint.parent, []).append(joint)

        roots = [n for n in self.links if n not in joint_to_parent]
        if len(roots) != 1:
            raise ValueError(
                f"a tree needs exactly one base link, found {len(roots)}: "
                f"{sorted(roots)}"
            )
        self.base = roots[0]

        # breadth-first from the base gives a valid topological order
        self.body_names = [self.base]
        self.body_joint = [None]
        self.body_parent = [-1]
        cursor = 0
        while cursor < len(self.body_names):
            for joint in children.get(self.body_names[cursor], []):
                self.body_names.append(joint.child)
                self.body_joint.append(joint)
                self.body_parent.append(cursor)
            cursor += 1

        if len(self.body_names) != len(self.links):
            missing = sorted(set(self.links) - set(self.body_names))
            raise ValueError(f"links unreachable from the base {self.base!r}: {missing}")

        self.index_of = {name: i for i, name in enumerate(self.body_names)}
        #: body index -> coordinate index, or -1 for a fixed joint
        self.body_dof = [-1] * len(self.body_names)
        self.moving_joints = []
        for i, joint in enumerate(self.body_joint):
            if joint is not None and not joint.is_fixed:
                self.body_dof[i] = len(self.moving_joints)
                self.moving_joints.append(joint)

    @property
    def num_joints(self) -> int:
        """Degrees of freedom, i.e. the length of q."""
        return len(self.moving_joints)

    @property
    def joint_names(self):
        return [joint.name for joint in self.moving_joints]

    @property
    def joint_limits(self):
        """(lower, upper) arrays over the moving joints."""
        return (
            np.array([j.lower for j in self.moving_joints]),
            np.array([j.upper for j in self.moving_joints]),
        )

    @property
    def damping(self):
        return np.array([j.damping for j in self.moving_joints])

    @property
    def friction(self):
        return np.array([j.friction for j in self.moving_joints])

    @property
    def total_mass(self) -> float:
        return sum(link.mass for link in self.links.values())

    def _check_q(self, q, label="q"):
        q = np.atleast_1d(np.asarray(q, dtype=float))
        if q.size != self.num_joints:
            raise ValueError(
                f"{label} has {q.size} entries but the model has "
                f"{self.num_joints} moving joints"
            )
        return q

    # ---- kinematics --------------------------------------------------------
    def forward_kinematics(self, q):
        """4x4 pose of every body in base coordinates, in body order."""
        q = self._check_q(q)
        poses = [np.eye(4)]
        for i in range(1, len(self.body_names)):
            joint = self.body_joint[i]
            dof = self.body_dof[i]
            R, t = joint.transform(q[dof] if dof >= 0 else 0.0)
            poses.append(poses[self.body_parent[i]] @ _homogeneous(R, t))
        return poses

    def transform(self, q, body, base=None):
        """Pose of `body` relative to `base` (the model's base by default)."""
        poses = self.forward_kinematics(q)
        target = poses[self._body_index(body)]
        if base is None:
            return target
        source = poses[self._body_index(base)]
        R = source[:3, :3]
        inverse = _homogeneous(R.T, -R.T @ source[:3, 3])
        return inverse @ target

    def _body_index(self, body):
        if isinstance(body, (int, np.integer)):
            return int(body)
        if body not in self.index_of:
            raise ValueError(f"unknown body {body!r}; have {sorted(self.index_of)}")
        return self.index_of[body]

    def geometric_jacobian(self, q, body):
        """6 x n Jacobian of `body` in base coordinates.

        Rows 0-2 are angular and rows 3-5 linear, matching the usual
        convention: ``[omega; v] = J(q) qdot``.
        """
        q = self._check_q(q)
        poses = self.forward_kinematics(q)
        index = self._body_index(body)
        target = poses[index][:3, 3]

        J = np.zeros((6, self.num_joints))
        node = index
        while node > 0:
            joint = self.body_joint[node]
            dof = self.body_dof[node]
            if dof >= 0:
                # the joint axis lives in the child frame, so use the child pose
                axis_world = poses[node][:3, :3] @ joint.axis
                if joint.joint_type == "prismatic":
                    J[3:, dof] = axis_world
                else:
                    J[:3, dof] = axis_world
                    J[3:, dof] = np.cross(axis_world, target - poses[node][:3, 3])
            node = self.body_parent[node]
        return J

    def center_of_mass(self, q):
        """Whole-model centre of mass, in base coordinates."""
        poses = self.forward_kinematics(q)
        total = self.total_mass
        if total <= 0.0:
            raise ValueError("the model has no mass")
        weighted = np.zeros(3)
        for i, name in enumerate(self.body_names):
            link = self.links[name]
            if link.mass:
                weighted += link.mass * (
                    poses[i][:3, :3] @ link.com + poses[i][:3, 3]
                )
        return weighted / total

    # ---- dynamics ----------------------------------------------------------
    def inverse_dynamics(self, q, qd, qdd, gravity=None, external=None):
        """Joint torques for a given motion: the recursive Newton-Euler pass.

        `gravity` overrides the model's own (pass zeros to get the pure
        inertial terms). `external` is an optional dict mapping a body to a
        6-vector wrench ``[moment; force]`` applied to it, expressed in base
        coordinates.

        Returns the generalized force at each moving joint -- torque for a
        revolute joint, force for a prismatic one. Joint damping and
        friction are NOT included; :class:`Manipulator` applies those, so
        that this stays the pure rigid-body map.
        """
        q = self._check_q(q)
        qd = self._check_q(qd, "qd")
        qdd = self._check_q(qdd, "qdd")
        g = self.gravity if gravity is None else np.asarray(gravity, dtype=float)

        n_bodies = len(self.body_names)
        omega = [np.zeros(3) for _ in range(n_bodies)]
        alpha = [np.zeros(3) for _ in range(n_bodies)]
        # gravity enters as an acceleration of the base, which is why the
        # base starts at -g rather than zero
        accel = [np.zeros(3) for _ in range(n_bodies)]
        accel[0] = -g
        rotations = [np.eye(3) for _ in range(n_bodies)]
        offsets = [np.zeros(3) for _ in range(n_bodies)]

        forces = [np.zeros(3) for _ in range(n_bodies)]
        moments = [np.zeros(3) for _ in range(n_bodies)]

        # ---- outward pass: velocities and accelerations -------------------
        for i in range(1, n_bodies):
            joint = self.body_joint[i]
            dof = self.body_dof[i]
            qi = q[dof] if dof >= 0 else 0.0
            R, t = joint.transform(qi)
            rotations[i], offsets[i] = R, t
            parent = self.body_parent[i]

            # everything is expressed in the body's own frame, so incoming
            # parent quantities are rotated by R^T
            w_p = R.T @ omega[parent]
            a_p = R.T @ alpha[parent]
            linear = R.T @ (
                accel[parent]
                + np.cross(alpha[parent], t)
                + np.cross(omega[parent], np.cross(omega[parent], t))
            )

            if dof < 0:  # fixed joint: pure frame change
                omega[i], alpha[i], accel[i] = w_p, a_p, linear
            elif joint.joint_type == "prismatic":
                omega[i] = w_p
                alpha[i] = a_p
                accel[i] = (
                    linear
                    + joint.axis * qdd[dof]
                    + 2.0 * np.cross(w_p, joint.axis * qd[dof])
                )
            else:  # revolute
                omega[i] = w_p + joint.axis * qd[dof]
                alpha[i] = (
                    a_p
                    + joint.axis * qdd[dof]
                    + np.cross(w_p, joint.axis * qd[dof])
                )
                accel[i] = linear

            link = self.links[self.body_names[i]]
            a_com = (
                accel[i]
                + np.cross(alpha[i], link.com)
                + np.cross(omega[i], np.cross(omega[i], link.com))
            )
            forces[i] = link.mass * a_com
            moments[i] = link.inertia @ alpha[i] + np.cross(
                omega[i], link.inertia @ omega[i]
            )

        # ---- external wrenches, rotated into each body frame --------------
        # They act at the BODY ORIGIN, so they carry no moment arm of their
        # own and must be applied AFTER the centre-of-mass cross product
        # below -- folding them into the inertial force instead would give
        # them the centre of mass as a lever arm, which they do not have.
        applied = {}
        if external:
            poses = self.forward_kinematics(q)
            for body, wrench in external.items():
                index = self._body_index(body)
                wrench = np.asarray(wrench, dtype=float).reshape(6)
                R_world = poses[index][:3, :3]
                applied[index] = (R_world.T @ wrench[:3], R_world.T @ wrench[3:])

        # ---- inward pass: accumulate forces, read off joint torques -------
        tau = np.zeros(self.num_joints)
        f = [np.array(v) for v in forces]
        n = [np.array(v) for v in moments]
        for i in range(n_bodies - 1, 0, -1):
            link = self.links[self.body_names[i]]
            n[i] = n[i] + np.cross(link.com, forces[i])
            if i in applied:
                moment_ext, force_ext = applied[i]
                f[i] = f[i] - force_ext
                n[i] = n[i] - moment_ext
            parent = self.body_parent[i]
            R, t = rotations[i], offsets[i]
            f[parent] = f[parent] + R @ f[i]
            n[parent] = n[parent] + R @ n[i] + np.cross(t, R @ f[i])

            dof = self.body_dof[i]
            if dof >= 0:
                joint = self.body_joint[i]
                if joint.joint_type == "prismatic":
                    tau[dof] = joint.axis @ f[i]
                else:
                    tau[dof] = joint.axis @ n[i]
        return tau

    def mass_matrix(self, q):
        """Joint-space mass matrix, one inverse-dynamics call per column.

        Column j is the torque needed for a unit acceleration of joint j
        with nothing else moving and gravity off, which is the definition of
        M. Building it this way costs an extra factor of n over the
        composite rigid body algorithm and buys exact consistency with
        :meth:`inverse_dynamics`.
        """
        q = self._check_q(q)
        n = self.num_joints
        zero = np.zeros(n)
        M = np.zeros((n, n))
        for j in range(n):
            unit = np.zeros(n)
            unit[j] = 1.0
            M[:, j] = self.inverse_dynamics(q, zero, unit, gravity=np.zeros(3))
        # symmetric in exact arithmetic; average away the round-off
        return 0.5 * (M + M.T)

    def gravity_torque(self, q):
        """Joint torques that hold the model up against gravity."""
        zero = np.zeros(self.num_joints)
        return self.inverse_dynamics(q, zero, zero)

    def velocity_product(self, q, qd):
        """The Coriolis and centrifugal torques, gravity excluded."""
        return self.inverse_dynamics(
            q, qd, np.zeros(self.num_joints), gravity=np.zeros(3)
        )

    def forward_dynamics(self, q, qd, tau, external=None):
        """Joint accelerations from applied torques: M(q)^-1 (tau - bias)."""
        tau = self._check_q(tau, "tau")
        bias = self.inverse_dynamics(
            q, qd, np.zeros(self.num_joints), external=external
        )
        return np.linalg.solve(self.mass_matrix(q), tau - bias)

    # ---- energy, which is what makes a passive model checkable ------------
    def kinetic_energy(self, q, qd) -> float:
        qd = self._check_q(qd, "qd")
        return 0.5 * float(qd @ self.mass_matrix(q) @ qd)

    def potential_energy(self, q) -> float:
        """Gravitational potential, zero at the base frame origin."""
        poses = self.forward_kinematics(q)
        total = 0.0
        for i, name in enumerate(self.body_names):
            link = self.links[name]
            if link.mass:
                world = poses[i][:3, :3] @ link.com + poses[i][:3, 3]
                total -= link.mass * float(self.gravity @ world)
        return total

    def total_energy(self, q, qd) -> float:
        return self.kinetic_energy(q, qd) + self.potential_energy(q)

    # ---- reporting ---------------------------------------------------------
    def describe(self) -> str:
        lines = [
            f"RigidBodyTree {self.name!r}: {len(self.body_names)} bodies, "
            f"{self.num_joints} moving joints, {self.total_mass:.4g} kg",
            f"  base: {self.base}",
        ]
        for i in range(1, len(self.body_names)):
            joint = self.body_joint[i]
            dof = self.body_dof[i]
            tag = f"q[{dof}]" if dof >= 0 else "fixed"
            lines.append(
                f"  {self.body_names[i]:<20} <- {joint.name:<20} "
                f"{joint.joint_type:<10} {tag:<7} "
                f"m = {self.links[self.body_names[i]].mass:.4g} kg"
            )
        return "\n".join(lines)

    def __repr__(self):
        return (
            f"<RigidBodyTree {self.name!r}: {len(self.body_names)} bodies, "
            f"{self.num_joints} dof>"
        )


# ==========================================================================
# URDF
# ==========================================================================
def _floats(element, attribute, default):
    if element is None or element.get(attribute) is None:
        return np.asarray(default, dtype=float)
    return np.array([float(v) for v in element.get(attribute).split()])


def _origin(element):
    origin = None if element is None else element.find("origin")
    return _floats(origin, "xyz", (0.0, 0.0, 0.0)), _floats(
        origin, "rpy", (0.0, 0.0, 0.0)
    )


def _parse_link(node) -> Link:
    name = node.get("name")
    if not name:
        raise ValueError("every <link> needs a name")
    meshes = tuple(
        mesh.get("filename")
        for tag in ("visual", "collision")
        for mesh in node.findall(f"{tag}/geometry/mesh")
        if mesh.get("filename")
    )

    inertial = node.find("inertial")
    if inertial is None:
        return Link(name=name, meshes=meshes)

    mass_node = inertial.find("mass")
    mass = float(mass_node.get("value")) if mass_node is not None else 0.0
    com, rpy = _origin(inertial)

    tensor = inertial.find("inertia")
    if tensor is None:
        inertia = np.zeros((3, 3))
    else:

        def value(key):
            return float(tensor.get(key, 0.0))

        ixx, iyy, izz = value("ixx"), value("iyy"), value("izz")
        ixy, ixz, iyz = value("ixy"), value("ixz"), value("iyz")
        inertia = np.array(
            [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]
        )
        # URDF gives the tensor in the inertial frame; the algorithms want
        # it about the same point but along the LINK axes
        R = rpy_to_matrix(rpy)
        inertia = R @ inertia @ R.T

    return Link(name=name, mass=mass, com=com, inertia=inertia, meshes=meshes)


def _parse_joint(node) -> Joint:
    name = node.get("name")
    joint_type = node.get("type")
    if not name or not joint_type:
        raise ValueError("every <joint> needs a name and a type")
    if node.find("mimic") is not None:
        raise ValueError(
            f"joint {name!r} uses <mimic>, which this reader does not support "
            f"(neither does MATLAB's importrobot); remove it or drive the "
            f"joint explicitly"
        )
    parent = node.find("parent")
    child = node.find("child")
    if parent is None or child is None:
        raise ValueError(f"joint {name!r} needs both <parent> and <child>")

    xyz, rpy = _origin(node)
    limit = node.find("limit")
    dynamics = node.find("dynamics")

    def attribute(element, key, default):
        if element is None or element.get(key) is None:
            return default
        return float(element.get(key))

    return Joint(
        name=name,
        joint_type=joint_type,
        parent=parent.get("link"),
        child=child.get("link"),
        axis=_floats(node.find("axis"), "xyz", (1.0, 0.0, 0.0)),
        origin_xyz=xyz,
        origin_rpy=rpy,
        lower=attribute(limit, "lower", -np.inf),
        upper=attribute(limit, "upper", np.inf),
        effort=attribute(limit, "effort", np.inf),
        velocity=attribute(limit, "velocity", np.inf),
        damping=attribute(dynamics, "damping", 0.0),
        friction=attribute(dynamics, "friction", 0.0),
    )


def load_urdf(source, gravity=None) -> RigidBodyTree:
    """Read a URDF file (or a URDF string) into a :class:`RigidBodyTree`.

    `source` is a path or the XML itself. Only the inertial and kinematic
    content is used: mesh filenames are recorded on each :class:`Link` for
    reference, but no geometry is loaded, because nothing in khimsim
    renders or collides.

    Raises rather than guessing on anything it cannot represent -- xacro
    macros, `mimic` joints, and `floating` or `planar` joints.
    """
    text = str(source)
    if "<" not in text:  # a path, not a document
        with open(text, "r", encoding="utf-8") as handle:
            text = handle.read()
    if "xacro" in text[:2000] and "<robot" in text:
        if ":" in text.split("<robot", 1)[1].split(">", 1)[0]:
            raise ValueError(
                "this looks like a xacro file, which is a macro preprocessor "
                "rather than a format; expand it first (`xacro model.xacro > "
                "model.urdf`) and load the result"
            )

    root = ET.fromstring(text)
    if root.tag != "robot":
        raise ValueError(f"expected a <robot> root element, found <{root.tag}>")

    links = [_parse_link(node) for node in root.findall("link")]
    joints = [_parse_joint(node) for node in root.findall("joint")]
    if not links:
        raise ValueError("the model has no links")

    tree = RigidBodyTree(
        links, joints, name=root.get("name", "robot"), gravity=gravity
    )
    log.debug(
        "loaded %r: %d bodies, %d dof", tree.name, len(tree.body_names), tree.num_joints
    )
    return tree


# ==========================================================================
# blocks
# ==========================================================================
class Manipulator(Block):
    """A :class:`RigidBodyTree` as a block: torques in, motion out.

    States are ``[q, qd]``. The output is a pure function of them, so this
    composes into a feedback diagram without closing an algebraic loop --
    the same discipline the vehicle chassis follows.

    Joint damping and viscous friction come from the URDF and are applied
    HERE rather than inside :meth:`RigidBodyTree.inverse_dynamics`, which
    stays the pure rigid-body map. Coulomb friction uses a ``tanh`` around
    zero speed instead of a hard ``sign``, so a joint at rest does not
    chatter; the cost is that true stiction is not modelled.

    Joint limits are carried on the model but NOT enforced: an end stop is
    a contact, and the natural way to add one here is a zero-crossing event
    on ``q - upper``.

    Parameters
    ----------
    tree : the model. `load_urdf` builds one.
    q0, qd0 : initial configuration and joint rates.
    end_effector : body whose position is published; the last body by
        default.
    damping, friction : override the URDF values (per joint or scalar).

    Inputs
        one torque (or force, for a prismatic joint) per moving joint.
    Outputs
        ``q`` (n), ``qd`` (n), then the end-effector position ``x, y, z``
        in base coordinates.
    """

    def __init__(
        self,
        tree: RigidBodyTree,
        q0=None,
        qd0=None,
        end_effector=None,
        damping=None,
        friction=None,
        omega_eps: float = 1e-3,
        name: Optional[str] = None,
    ):
        if tree.num_joints == 0:
            raise ValueError("the model has no moving joints to actuate")
        self.tree = tree
        self.end_effector = (
            tree.body_names[-1] if end_effector is None else end_effector
        )
        tree._body_index(self.end_effector)  # fail now, not mid-simulation
        self.omega_eps = float(omega_eps)

        n = tree.num_joints
        self.damping = (
            tree.damping if damping is None else np.broadcast_to(
                np.asarray(damping, dtype=float), (n,)
            ).copy()
        )
        self.friction = (
            tree.friction if friction is None else np.broadcast_to(
                np.asarray(friction, dtype=float), (n,)
            ).copy()
        )

        labels = [(f"q_{nm}", None) for nm in tree.joint_names]
        super().__init__(
            num_inputs=n,
            num_outputs=2 * n + 3,
            num_states=2 * n,
            name=name or tree.name,
            inputs=[(f"tau_{nm}", "Nm") for nm in tree.joint_names],
            outputs=labels
            + [(f"qd_{nm}", None) for nm in tree.joint_names]
            + [("ee_x", "m"), ("ee_y", "m"), ("ee_z", "m")],
            states=labels + [(f"qd_{nm}", None) for nm in tree.joint_names],
        )
        self.x0 = np.zeros(2 * n)
        if q0 is not None:
            self.x0[:n] = tree._check_q(q0, "q0")
        if qd0 is not None:
            self.x0[n:] = tree._check_q(qd0, "qd0")

    def _split(self, x):
        n = self.tree.num_joints
        return x[:n], x[n:]

    def derivative(self, t, x, u):
        q, qd = self._split(x)
        tau = np.asarray(u, dtype=float)
        applied = (
            tau
            - self.damping * qd
            - self.friction * np.tanh(qd / self.omega_eps)
        )
        return np.concatenate([qd, self.tree.forward_dynamics(q, qd, applied)])

    def output(self, t, x):
        q, _ = self._split(x)
        position = self.tree.transform(q, self.end_effector)[:3, 3]
        return np.concatenate([x, position])

    # ---- convenience for scripts and tests ---------------------------------
    def pose(self, q):
        """Full 4x4 end-effector pose at configuration `q`."""
        return self.tree.transform(q, self.end_effector)

    def energy(self, x):
        """Total mechanical energy at a state vector, for drift checks."""
        q, qd = self._split(np.asarray(x, dtype=float))
        return self.tree.total_energy(q, qd)


class JointTrajectory(Block):
    """Smooth joint-space trajectory through waypoints.

    ``quintic`` and ``cubic`` interpolate each segment as a polynomial that
    starts and ends at rest, which is the usual point-to-point behaviour.
    ``trapezoidal`` uses a constant-acceleration / constant-velocity /
    constant-deceleration profile with the acceleration phase taking
    `blend` of the segment.

    Before the first breakpoint the first waypoint is held, and after the
    last the last -- so the block is safe to leave wired up for the whole
    run.

    Outputs
        ``q`` (n), ``qd`` (n), ``qdd`` (n).
    """

    METHODS = ("quintic", "cubic", "trapezoidal")

    def __init__(
        self,
        waypoints,
        times,
        method: str = "quintic",
        blend: float = 0.25,
        names=None,
        name: Optional[str] = None,
    ):
        if method not in self.METHODS:
            raise ValueError(
                f"unknown method {method!r}; choose from {', '.join(self.METHODS)}"
            )
        self.method = method
        if not 0.0 < blend <= 0.5:
            raise ValueError("blend is the acceleration fraction, in (0, 0.5]")
        self.blend = float(blend)

        self.waypoints = np.atleast_2d(np.asarray(waypoints, dtype=float))
        self.times = np.atleast_1d(np.asarray(times, dtype=float))
        if self.waypoints.shape[0] != self.times.size:
            raise ValueError(
                f"{self.waypoints.shape[0]} waypoints but {self.times.size} times"
            )
        if self.times.size < 2:
            raise ValueError("a trajectory needs at least two waypoints")
        if np.any(np.diff(self.times) <= 0.0):
            raise ValueError("times must be strictly increasing")

        n = self.waypoints.shape[1]
        labels = names or [f"j{i}" for i in range(n)]
        if len(labels) != n:
            raise ValueError(f"{len(labels)} names for {n} joints")
        super().__init__(
            num_inputs=0,
            num_outputs=3 * n,
            name=name,
            outputs=[(f"q_{nm}", None) for nm in labels]
            + [(f"qd_{nm}", None) for nm in labels]
            + [(f"qdd_{nm}", None) for nm in labels],
        )
        self.num_joints = n

    def sample(self, t):
        """(q, qd, qdd) at time `t`."""
        n = self.num_joints
        if t <= self.times[0]:
            return self.waypoints[0].copy(), np.zeros(n), np.zeros(n)
        if t >= self.times[-1]:
            return self.waypoints[-1].copy(), np.zeros(n), np.zeros(n)

        k = int(np.searchsorted(self.times, t, side="right") - 1)
        duration = self.times[k + 1] - self.times[k]
        s, sd, sdd = self._blend((t - self.times[k]) / duration)
        span = self.waypoints[k + 1] - self.waypoints[k]
        return (
            self.waypoints[k] + span * s,
            span * sd / duration,
            span * sdd / duration**2,
        )

    def _blend(self, u):
        """Normalised position, velocity and acceleration at u in [0, 1]."""
        if self.method == "cubic":
            return 3 * u**2 - 2 * u**3, 6 * u - 6 * u**2, 6 - 12 * u
        if self.method == "quintic":
            return (
                10 * u**3 - 15 * u**4 + 6 * u**5,
                30 * u**2 - 60 * u**3 + 30 * u**4,
                60 * u - 180 * u**2 + 120 * u**3,
            )
        # trapezoidal: accelerate for `blend`, coast, decelerate
        b = self.blend
        peak = 1.0 / (1.0 - b)  # so the areas integrate to exactly 1
        rate = peak / b
        if u < b:
            return 0.5 * rate * u**2, rate * u, rate
        if u <= 1.0 - b:
            return peak * (u - 0.5 * b), peak, 0.0
        w = 1.0 - u
        return 1.0 - 0.5 * rate * w**2, rate * w, -rate

    def output(self, t):
        return np.concatenate(self.sample(t))
