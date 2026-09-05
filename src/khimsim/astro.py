"""
Astrodynamics and spacecraft: orbits, perturbations and attitude.

Two separate problems live here, and they are separate on purpose.

**Where the spacecraft is.** `TwoBody` integrates position and velocity
under a point-mass central body, and takes a perturbing acceleration on
an input port. Every perturbation -- `J2Gravity`, `AtmosphericDrag`, a
thruster -- is its own block computing an acceleration from the current
state, summed into that port. That keeps the propagator honest (it does
exactly one thing) and makes what is and is not being modelled visible
in the diagram rather than buried in a flag.

**Which way it is pointing.** `SpacecraftAttitude` integrates a
quaternion and a body rate under Euler's equations. Attitude and orbit
are coupled only through what a payload is pointing at, so they are not
forced into one 13-state block; wire them together when you need both.

Conversions between Cartesian state and classical orbital elements are
free functions, because that is what they are -- `state_to_elements`,
`elements_to_state`, and the `kepler_equation` solve that connects mean
to eccentric anomaly.

Everything is SI and in an inertial frame centred on the primary:
metres, m/s, radians, kilograms. Quaternions are scalar-first
`[q0, q1, q2, q3]` and rotate body to inertial, matching
`aerospace.RigidBody6DOF`.
"""

import numpy as np

from .core import Block

__all__ = [
    "AtmosphericDrag",
    "EARTH_J2",
    "EARTH_MU",
    "EARTH_RADIUS",
    "ExponentialAtmosphere",
    "J2Gravity",
    "ReactionWheel",
    "SpacecraftAttitude",
    "TwoBody",
    "circular_speed",
    "elements_to_state",
    "kepler_equation",
    "orbital_period",
    "state_to_elements",
    "vis_viva",
]

#: standard gravitational parameter of Earth, m^3/s^2
EARTH_MU = 3.986004418e14
#: equatorial radius, m
EARTH_RADIUS = 6378137.0
#: second zonal harmonic -- the oblateness term, and by a wide margin the
#: largest perturbation on a low Earth orbit
EARTH_J2 = 1.08262668e-3


# ==============================================================================
# two-body relations
# ==============================================================================
def orbital_period(a, mu=EARTH_MU):
    """2 pi sqrt(a^3 / mu), seconds. Independent of eccentricity, which
    is Kepler's third law and the reason `a` alone sizes an orbit."""
    if a <= 0.0:
        raise ValueError("period is only defined for a bound orbit (a > 0)")
    return 2.0 * np.pi * np.sqrt(a**3 / mu)


def circular_speed(r, mu=EARTH_MU):
    """sqrt(mu / r)."""
    return np.sqrt(mu / r)


def vis_viva(r, a, mu=EARTH_MU):
    """Speed at radius `r` on an orbit of semi-major axis `a`:
    `sqrt(mu (2/r - 1/a))`. The energy integral, in the form you
    actually use it."""
    return np.sqrt(mu * (2.0 / r - 1.0 / a))


def kepler_equation(mean_anomaly, eccentricity, tol=1e-13, max_iter=60):
    """Eccentric anomaly from mean anomaly: solve `M = E - e sin E`.

    Newton from a starting guess that already accounts for the
    eccentricity, so it converges in a handful of iterations even at
    e = 0.9 where the naive `E = M` start struggles.
    """
    if not 0.0 <= eccentricity < 1.0:
        raise ValueError(
            f"eccentricity must be in [0, 1) for an elliptical orbit, "
            f"got {eccentricity}"
        )
    mean = np.mod(mean_anomaly + np.pi, 2.0 * np.pi) - np.pi
    eccentric = mean + eccentricity * np.sin(mean) / (
        1.0 - np.sin(mean + eccentricity) + np.sin(mean)
    )
    if not np.isfinite(eccentric):
        eccentric = mean

    for _ in range(max_iter):
        residual = eccentric - eccentricity * np.sin(eccentric) - mean
        slope = 1.0 - eccentricity * np.cos(eccentric)
        step = residual / slope
        eccentric -= step
        if abs(step) < tol:
            break
    return eccentric


def state_to_elements(r, v, mu=EARTH_MU):
    """Classical elements from a Cartesian state.

    Returns `(a, e, inclination, raan, argument of perigee, true
    anomaly)` in metres and radians. Circular and equatorial orbits leave
    some of these undefined; the usual conventions are used (RAAN
    measured from x for an equatorial orbit, argument of perigee taken
    from the ascending node for a circular one).
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    radius = np.linalg.norm(r)
    speed = np.linalg.norm(v)

    momentum = np.cross(r, v)
    h = np.linalg.norm(momentum)
    if h < 1e-12:
        raise ValueError("degenerate (radial) trajectory has no orbital plane")

    node = np.cross([0.0, 0.0, 1.0], momentum)
    node_norm = np.linalg.norm(node)

    eccentricity_vector = np.cross(v, momentum) / mu - r / radius
    e = np.linalg.norm(eccentricity_vector)

    energy = speed**2 / 2.0 - mu / radius
    a = np.inf if abs(energy) < 1e-12 else -mu / (2.0 * energy)

    inclination = np.arccos(np.clip(momentum[2] / h, -1.0, 1.0))

    if node_norm > 1e-10:
        raan = np.arctan2(node[1], node[0]) % (2.0 * np.pi)
        if e > 1e-10:
            cos_arg = np.dot(node, eccentricity_vector) / (node_norm * e)
            argp = np.arccos(np.clip(cos_arg, -1.0, 1.0))
            if eccentricity_vector[2] < 0.0:
                argp = 2.0 * np.pi - argp
        else:  # circular: measure from the node
            argp = 0.0
    else:  # equatorial: measure from the x axis
        raan = 0.0
        argp = (
            np.arctan2(eccentricity_vector[1], eccentricity_vector[0]) % (2.0 * np.pi)
            if e > 1e-10
            else 0.0
        )

    if e > 1e-10:
        cos_nu = np.dot(eccentricity_vector, r) / (e * radius)
        nu = np.arccos(np.clip(cos_nu, -1.0, 1.0))
        if np.dot(r, v) < 0.0:
            nu = 2.0 * np.pi - nu
    elif node_norm > 1e-10:  # circular inclined: argument of latitude
        cos_u = np.dot(node, r) / (node_norm * radius)
        nu = np.arccos(np.clip(cos_u, -1.0, 1.0))
        if r[2] < 0.0:
            nu = 2.0 * np.pi - nu
    else:  # circular equatorial: true longitude
        nu = np.arctan2(r[1], r[0]) % (2.0 * np.pi)

    return a, e, inclination, raan, argp, nu % (2.0 * np.pi)


def elements_to_state(a, e, inclination, raan, argp, nu, mu=EARTH_MU):
    """Cartesian state from classical elements. The inverse of
    `state_to_elements` on every orbit where the elements are defined."""
    if not 0.0 <= e < 1.0:
        raise ValueError(f"eccentricity must be in [0, 1), got {e}")

    p = a * (1.0 - e**2)
    radius = p / (1.0 + e * np.cos(nu))

    # in the perifocal frame, then rotated out by the three angles
    r_pf = radius * np.array([np.cos(nu), np.sin(nu), 0.0])
    v_pf = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

    cos_o, sin_o = np.cos(raan), np.sin(raan)
    cos_w, sin_w = np.cos(argp), np.sin(argp)
    cos_i, sin_i = np.cos(inclination), np.sin(inclination)

    rotation = np.array(
        [
            [
                cos_o * cos_w - sin_o * sin_w * cos_i,
                -cos_o * sin_w - sin_o * cos_w * cos_i,
                sin_o * sin_i,
            ],
            [
                sin_o * cos_w + cos_o * sin_w * cos_i,
                -sin_o * sin_w + cos_o * cos_w * cos_i,
                -cos_o * sin_i,
            ],
            [sin_w * sin_i, cos_w * sin_i, cos_i],
        ]
    )
    return rotation @ r_pf, rotation @ v_pf


# ==============================================================================
# propagation
# ==============================================================================
class TwoBody(Block):
    """Point-mass orbital motion, with a port for everything else.

    States  : [r (3, m), v (3, m/s)]
    Inputs  : [perturbing acceleration (3, m/s^2)]
    Outputs : [r (3), v (3), radius, speed, specific energy, specific
              angular momentum magnitude]

        dv/dt = -mu r / |r|^3 + a_perturbing

    The perturbation port is the whole design: the propagator models the
    central body and nothing else, and `J2Gravity`, `AtmosphericDrag`, a
    thruster or a third body each contribute their own acceleration
    through a `Sum`. What is being modelled is then visible in the
    diagram instead of hidden behind constructor flags.

    The reported specific energy and angular momentum are the two
    integrals a two-body propagator must conserve, so they are the
    cheapest possible check that a run is behaving.
    """

    def __init__(self, mu=EARTH_MU, r0=None, v0=None, name=None):
        self.mu = float(mu)
        super().__init__(
            num_inputs=3,
            num_outputs=10,
            num_states=6,
            name=name,
            inputs=[("ax", "m/s^2"), ("ay", "m/s^2"), ("az", "m/s^2")],
            outputs=[
                ("rx", "m"),
                ("ry", "m"),
                ("rz", "m"),
                ("vx", "m/s"),
                ("vy", "m/s"),
                ("vz", "m/s"),
                ("radius", "m"),
                ("speed", "m/s"),
                ("energy", "J/kg"),
                ("h", "m^2/s"),
            ],
            states=[
                ("rx", "m"),
                ("ry", "m"),
                ("rz", "m"),
                ("vx", "m/s"),
                ("vy", "m/s"),
                ("vz", "m/s"),
            ],
        )
        if r0 is None:
            r0 = [EARTH_RADIUS + 500e3, 0.0, 0.0]
        if v0 is None:
            v0 = [0.0, circular_speed(EARTH_RADIUS + 500e3, self.mu), 0.0]
        self.x0 = np.concatenate([np.asarray(r0, float), np.asarray(v0, float)])

    @classmethod
    def from_elements(
        cls, a, e=0.0, inclination=0.0, raan=0.0, argp=0.0, nu=0.0, mu=EARTH_MU, **kw
    ):
        r0, v0 = elements_to_state(a, e, inclination, raan, argp, nu, mu)
        return cls(mu=mu, r0=r0, v0=v0, **kw)

    def derivative(self, t, x, u):
        r = x[:3]
        radius = np.linalg.norm(r)
        if radius < 1.0:
            raise ValueError("the trajectory has reached the centre of the primary")
        return np.concatenate([x[3:], -self.mu * r / radius**3 + np.asarray(u, float)])

    def output(self, t, x):
        r, v = x[:3], x[3:]
        radius = np.linalg.norm(r)
        speed = np.linalg.norm(v)
        return np.concatenate(
            [
                x,
                [
                    radius,
                    speed,
                    speed**2 / 2.0 - self.mu / radius,
                    np.linalg.norm(np.cross(r, v)),
                ],
            ]
        )

    def elements(self, x):
        """Classical elements of a state vector from this block."""
        return state_to_elements(x[:3], x[3:], self.mu)


class J2Gravity(Block):
    """The oblateness perturbation -- the largest one on a low orbit by
    two orders of magnitude.

    Inputs  : [r (3, m)]
    Outputs : [acceleration (3, m/s^2)]

    Its signature effect is secular: the node regresses at

        dRAAN/dt = -3/2 n J2 (Re/p)^2 cos i

    and the perigee advances at a related rate, while `a` and `e` are
    untouched on average. A sun-synchronous orbit is chosen precisely to
    make that regression match the year.
    """

    def __init__(self, mu=EARTH_MU, radius=EARTH_RADIUS, j2=EARTH_J2, name=None):
        self.mu = float(mu)
        self.radius = float(radius)
        self.j2 = float(j2)
        super().__init__(
            num_inputs=3,
            num_outputs=3,
            name=name,
            inputs=[("rx", "m"), ("ry", "m"), ("rz", "m")],
            outputs=[("ax", "m/s^2"), ("ay", "m/s^2"), ("az", "m/s^2")],
        )

    def nodal_regression(self, a, e, inclination):
        """dRAAN/dt in rad/s, the secular rate this perturbation causes."""
        n = np.sqrt(self.mu / a**3)
        p = a * (1.0 - e**2)
        return -1.5 * n * self.j2 * (self.radius / p) ** 2 * np.cos(inclination)

    def output(self, t, u):
        r = np.asarray(u, dtype=float)
        norm = np.linalg.norm(r)
        if norm < 1.0:
            return np.zeros(3)
        factor = 1.5 * self.j2 * self.mu * self.radius**2 / norm**5
        z_ratio = 5.0 * (r[2] / norm) ** 2
        return -factor * np.array(
            [r[0] * (1.0 - z_ratio), r[1] * (1.0 - z_ratio), r[2] * (3.0 - z_ratio)]
        )


class ExponentialAtmosphere(Block):
    """Density falling exponentially with altitude.

    Inputs  : [r (3, m)]
    Outputs : [density (kg/m^3), altitude (m)]

        rho = rho0 exp(-(h - h0) / H)

    A single scale height is crude above about 200 km, where the real
    profile bends as the composition changes -- but it is the right level
    of model when the drag coefficient is a guess anyway, and it makes
    the decay rate's sensitivity to `H` explicit instead of hidden in a
    table.
    """

    def __init__(
        self,
        rho0=1.585e-12,
        h0=500e3,
        scale_height=63.8e3,
        radius=EARTH_RADIUS,
        name=None,
    ):
        if scale_height <= 0.0:
            raise ValueError("scale height must be positive")
        self.rho0 = float(rho0)
        self.h0 = float(h0)
        self.scale_height = float(scale_height)
        self.radius = float(radius)
        super().__init__(
            num_inputs=3,
            num_outputs=2,
            name=name,
            inputs=[("rx", "m"), ("ry", "m"), ("rz", "m")],
            outputs=[("rho", "kg/m^3"), ("altitude", "m")],
        )

    def density(self, altitude):
        return self.rho0 * np.exp(-(altitude - self.h0) / self.scale_height)

    def output(self, t, u):
        altitude = float(np.linalg.norm(np.asarray(u, float))) - self.radius
        return np.array([self.density(altitude), altitude])


class AtmosphericDrag(Block):
    """Drag from the co-rotating atmosphere.

    Inputs  : [r (3), v (3), density (kg/m^3)]
    Outputs : [acceleration (3, m/s^2)]

        a = -1/2 rho |v_rel| v_rel / B,   B = m / (Cd A)

    `B` is the ballistic coefficient, which is the only thing that
    matters -- mass, area and drag coefficient never appear separately.
    The relative velocity subtracts the atmosphere's rotation with the
    Earth, which is a few hundred m/s at low inclination and worth having.
    """

    def __init__(self, ballistic_coefficient=100.0, omega_earth=7.292115e-5, name=None):
        if ballistic_coefficient <= 0.0:
            raise ValueError("ballistic coefficient must be positive")
        self.ballistic_coefficient = float(ballistic_coefficient)
        self.omega_earth = float(omega_earth)
        super().__init__(
            num_inputs=7,
            num_outputs=3,
            name=name,
            inputs=[
                ("rx", "m"),
                ("ry", "m"),
                ("rz", "m"),
                ("vx", "m/s"),
                ("vy", "m/s"),
                ("vz", "m/s"),
                ("rho", "kg/m^3"),
            ],
            outputs=[("ax", "m/s^2"), ("ay", "m/s^2"), ("az", "m/s^2")],
        )

    def output(self, t, u):
        r, v, rho = np.asarray(u[:3], float), np.asarray(u[3:6], float), float(u[6])
        v_atmosphere = np.cross([0.0, 0.0, self.omega_earth], r)
        relative = v - v_atmosphere
        speed = np.linalg.norm(relative)
        if speed < 1e-9 or rho <= 0.0:
            return np.zeros(3)
        return -0.5 * rho * speed * relative / self.ballistic_coefficient


# ==============================================================================
# attitude
# ==============================================================================
def _quaternion_rate(q, omega):
    """dq/dt for a scalar-first quaternion rotating body to inertial."""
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


class SpacecraftAttitude(Block):
    """Rigid-body attitude: Euler's equations plus a quaternion.

    States  : [q (4, scalar first), omega (3, rad/s body)]
    Inputs  : [external torque (3, N m body), reaction torque from
              internal devices (3, N m on the body)]
    Outputs : [q (4), omega (3), body angular momentum (3), kinetic
              energy (J), quaternion norm]

        I domega/dt = tau_ext + tau_reaction - omega x (I omega + h_w)

    Both torque triples are *on the body* and both add, which is what
    makes `ReactionWheel` wire straight in: a wheel reports the torque it
    applies to its spacecraft, already negated, so there is no sign to
    remember at the connection. `wheel_momentum` is a constant bias in
    the gyroscopic term, for a spacecraft carrying stored momentum it is
    not otherwise tracking.

    The `omega x I omega` term is the gyroscopic coupling, and it is what
    makes a torque-free asymmetric body tumble rather than spin steadily
    about an arbitrary axis. The quaternion is renormalized in the
    *output*, never in the state -- rescaling a state behind an
    integrator's back invalidates its error estimate. The reported norm
    is the drift, and it is the check that a run is behaving.
    """

    def __init__(
        self, inertia=None, wheel_momentum=None, q0=None, omega0=None, name=None
    ):
        self.inertia = (
            np.eye(3)
            if inertia is None
            else np.atleast_2d(np.asarray(inertia, dtype=float))
        )
        if self.inertia.shape != (3, 3):
            raise ValueError(f"inertia must be 3x3, got {self.inertia.shape}")
        if not np.allclose(self.inertia, self.inertia.T):
            raise ValueError("the inertia tensor must be symmetric")
        if np.min(np.linalg.eigvalsh(self.inertia)) <= 0.0:
            raise ValueError("the inertia tensor must be positive definite")
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.wheel_momentum = (
            np.zeros(3)
            if wheel_momentum is None
            else np.asarray(wheel_momentum, dtype=float)
        )

        super().__init__(
            num_inputs=6,
            num_outputs=12,
            num_states=7,
            name=name,
            inputs=[
                ("tx", "N*m"),
                ("ty", "N*m"),
                ("tz", "N*m"),
                ("rx", "N*m"),
                ("ry", "N*m"),
                ("rz", "N*m"),
            ],
            outputs=[
                ("q0", None),
                ("q1", None),
                ("q2", None),
                ("q3", None),
                ("p", "rad/s"),
                ("q", "rad/s"),
                ("r", "rad/s"),
                ("Lx", "N*m*s"),
                ("Ly", "N*m*s"),
                ("Lz", "N*m*s"),
                ("energy", "J"),
                ("qnorm", None),
            ],
            states=[
                ("q0", None),
                ("q1", None),
                ("q2", None),
                ("q3", None),
                ("p", "rad/s"),
                ("q", "rad/s"),
                ("r", "rad/s"),
            ],
        )
        quaternion = (
            np.array([1.0, 0.0, 0.0, 0.0])
            if q0 is None
            else np.asarray(q0, dtype=float)
        )
        rate = np.zeros(3) if omega0 is None else np.asarray(omega0, dtype=float)
        self.x0 = np.concatenate([quaternion / np.linalg.norm(quaternion), rate])

    def derivative(self, t, x, u):
        q, omega = x[:4], x[4:]
        torque = np.asarray(u[:3], dtype=float)
        reaction = np.asarray(u[3:], dtype=float)
        momentum = self.inertia @ omega + self.wheel_momentum
        rate = self.inertia_inv @ (torque + reaction - np.cross(omega, momentum))
        return np.concatenate([_quaternion_rate(q, omega), rate])

    def output(self, t, x):
        q, omega = x[:4], x[4:]
        norm = np.linalg.norm(q)
        momentum = self.inertia @ omega + self.wheel_momentum
        return np.concatenate(
            [
                q / (norm if norm > 0.0 else 1.0),
                omega,
                momentum,
                [0.5 * omega @ self.inertia @ omega, norm],
            ]
        )

    def rotation_matrix(self, q):
        """Body to inertial, from a (possibly unnormalized) quaternion."""
        q0, q1, q2, q3 = np.asarray(q, dtype=float) / np.linalg.norm(q)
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


class ReactionWheel(Block):
    """One momentum wheel on one axis.

    States  : [wheel speed (rad/s)]
    Inputs  : [commanded torque (N m)]
    Outputs : [reaction torque on the body (N m), wheel speed, stored
              momentum (N m s), saturation fraction]

    The reaction torque is the negative of what the wheel accelerates
    with, which is the whole point: a wheel produces control torque by
    storing momentum, and it can only keep doing that until it runs out
    of speed. Past `max_speed` the commanded torque is refused in the
    direction that would spin it faster, so a saturated wheel goes quiet
    instead of quietly lying -- which is when the momentum has to be
    dumped by something else.
    """

    def __init__(
        self,
        inertia=1e-4,
        max_speed=600.0,
        max_torque=0.02,
        friction=1e-7,
        omega0=0.0,
        name=None,
    ):
        if inertia <= 0.0 or max_speed <= 0.0 or max_torque <= 0.0:
            raise ValueError("inertia, max speed and max torque must be positive")
        self.inertia = float(inertia)
        self.max_speed = float(max_speed)
        self.max_torque = float(max_torque)
        self.friction = float(friction)
        super().__init__(
            num_inputs=1,
            num_outputs=4,
            num_states=1,
            name=name,
            inputs=[("tau_cmd", "N*m")],
            outputs=[
                ("tau_body", "N*m"),
                ("omega", "rad/s"),
                ("momentum", "N*m*s"),
                ("saturation", None),
            ],
            states=[("omega", "rad/s")],
        )
        self.x0 = np.array([float(omega0)])

    def applied_torque(self, speed, command):
        """What the wheel can actually do, given where it already is."""
        torque = float(np.clip(command, -self.max_torque, self.max_torque))
        if speed >= self.max_speed and torque > 0.0:
            return 0.0
        if speed <= -self.max_speed and torque < 0.0:
            return 0.0
        return torque

    def derivative(self, t, x, u):
        torque = self.applied_torque(float(x[0]), float(u[0]))
        return np.array([(torque - self.friction * x[0]) / self.inertia])

    def output(self, t, x, u):
        speed = float(x[0])
        torque = self.applied_torque(speed, float(u[0]))
        return np.array(
            [
                -torque,  # equal and opposite, on the body
                speed,
                self.inertia * speed,
                abs(speed) / self.max_speed,
            ]
        )
