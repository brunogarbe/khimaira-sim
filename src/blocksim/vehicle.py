"""Ground vehicle dynamics: tires, wheels, a planar chassis and a driver.

Scope is the handling/ride core of a vehicle-dynamics library -- the part
that is physics rather than plumbing::

    SteeringManeuver -> delta ------------------------------+
    LongitudinalDriver -> accel/brake -> Wheel -> omega ->  |
                                          ^                 v
                                          +--- Fx --- FialaTire -> Fx, Fy
                                                          ^          |
                                            vx, vy_axle, Fz          v
                                                          +--- VehicleBody3DOF

WHY IT IS SPLIT THIS WAY
    The wheel and the tire are a feedback pair: the tire needs the wheel
    speed to know its slip, and the wheel needs the tire force to know its
    torque balance. blocksim decides direct feedthrough per BLOCK, not per
    port, so if the wheel's outputs declared the tire force as an input the
    compiler would see a cycle and hand the pair to the algebraic solver --
    every step, for a loop that does not actually exist.

::

    So the split follows the real dependency: `Wheel` integrates omega and
    its output is a pure function of that state (no feedthrough), while
    `FialaTire` does all the algebra, computing its own slip from the hub
    kinematics. Same for the chassis: `VehicleBody3DOF` outputs only
    functions of its states, so nothing downstream of it can close a loop
    back through it. The diagram compiles with no algebraic loop at all.

LOAD TRANSFER
    Axle normal loads depend on longitudinal acceleration, which depends on
    the tire forces, which depend on the normal loads -- a genuine
    algebraic loop if load transfer is instantaneous. It is not: the
    suspension mediates it. `VehicleBody3DOF` therefore carries the
    accelerations as first-order lagged STATES with a suspension time
    constant, which is both closer to the physics and free of the loop.

SOURCES
    The tire is Fiala's brush model (Fiala 1954), in the form given in the
    standard references (Pacejka, *Tyre and Vehicle Dynamics*; Gillespie,
    *Fundamentals of Vehicle Dynamics*). Combined slip is friction-circle
    limiting of the two pure-slip forces -- see `FialaTire` for exactly
    what that does and does not claim.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .core import Block, System

__all__ = [
    "FialaTire",
    "FourWheelAssembly",
    "LongitudinalDriver",
    "SteeringManeuver",
    "VehicleAssembly",
    "VehicleBody3DOF",
    "VehicleBody4Wheel",
    "Wheel",
    "four_wheel_vehicle",
    "rear_wheel_drive_vehicle",
]

GRAVITY = 9.80665


# ==========================================================================
# tire
# ==========================================================================
def fiala_longitudinal(kappa, Fz, mu, C_kappa):
    """Pure longitudinal force from Fiala's brush model.

    Linear in the adhesion region, saturating to ``mu * Fz``. The two
    branches meet at ``kappa_c = mu Fz / (2 C_kappa)``, where both give
    exactly ``mu Fz / 2``.
    """
    if Fz <= 0.0:
        return 0.0
    limit = mu * Fz
    kappa_c = limit / (2.0 * C_kappa)
    if abs(kappa) <= kappa_c:
        return C_kappa * kappa
    return np.sign(kappa) * (limit - limit**2 / (4.0 * C_kappa * abs(kappa)))


def fiala_lateral(alpha, Fz, mu, C_alpha):
    """Pure lateral force from Fiala's brush model.

    Below the critical slip angle ``atan(3 mu Fz / C_alpha)`` the contact
    patch is partly adhering and the cubic term applies; beyond it the
    whole patch slides and the force is flat at ``mu Fz``. The small-angle
    limit recovers ``Fy = -C_alpha * alpha``.
    """
    if Fz <= 0.0:
        return 0.0
    limit = mu * Fz
    tan_a = np.tan(alpha)
    alpha_c = np.arctan(3.0 * limit / C_alpha)
    if abs(alpha) >= alpha_c:
        return -np.sign(alpha) * limit
    H = 1.0 - C_alpha * abs(tan_a) / (3.0 * limit)
    return -np.sign(alpha) * limit * (1.0 - H**3)


class FialaTire(Block):
    """A tire that computes its own slip from the hub kinematics.
    
    Like the blockset's "Fiala Wheel", this block owns the slip
    calculation as well as the force generation: give it the wheel speed,
    the hub velocity and the normal load and it returns the contact-patch
    forces. Keeping the algebra here -- and out of :class:`Wheel` -- is
    what keeps the wheel/tire pair from looking like an algebraic loop.
    
    Combined slip is FRICTION-CIRCLE LIMITING, not Fiala's own combined
    derivation: the two pure-slip forces are computed independently and,
    if their vector sum exceeds ``mu Fz``, both are scaled back onto the
    circle. It is continuous, cheap, and correct at the limit and in the
    linear region; it is approximate in between, where a full combined
    brush model or Magic Formula would differ.
    
    Parameters
    ----------
    C_kappa, C_alpha
        longitudinal and cornering stiffness (N, N/rad).
    mu
        peak friction coefficient.
    Re
        effective rolling radius (m). Must match the :class:`Wheel`.
    pneumatic_trail
        trail at zero slip (m) for the aligning moment.
        ``Mz = -t Fy`` with ``t`` falling linearly to zero at the critical
        slip angle -- a standard simplification, not Fiala's Mz.
    v_low
        speed below which the slip denominators are regularised (m/s).
    steered
        when True the block takes a steer-angle input.
    
    Inputs
        ``omega`` (rad/s), ``vx`` (m/s, body frame), ``vy_axle`` (m/s,
        lateral velocity of this axle), ``Fz`` (N), and ``delta`` (rad)
        when ``steered``.
    Outputs
        ``Fx``, ``Fy`` (N, WHEEL frame), ``Mz`` (Nm), ``kappa``, ``alpha``.
    """

    FX, FY, MZ, KAPPA, ALPHA = 0, 1, 2, 3, 4

    def __init__(
        self,
        C_kappa: float = 8.0e4,
        C_alpha: float = 6.0e4,
        mu: float = 0.9,
        Re: float = 0.31,
        pneumatic_trail: float = 0.03,
        v_low: float = 1.0,
        steered: bool = False,
        Fz_nominal: Optional[float] = None,
        load_sensitivity: float = 1.0,
        name: Optional[str] = None,
    ):
        if C_kappa <= 0 or C_alpha <= 0:
            raise ValueError("tire stiffnesses must be positive")
        if mu <= 0:
            raise ValueError("mu must be positive")
        if Fz_nominal is not None and Fz_nominal <= 0:
            raise ValueError("Fz_nominal must be positive")
        if not 0.0 < load_sensitivity <= 1.0:
            raise ValueError(
                "load_sensitivity is an exponent in (0, 1]; 1 makes stiffness "
                "proportional to load, which cancels lateral transfer exactly"
            )
        self.C_kappa = float(C_kappa)
        self.C_alpha = float(C_alpha)
        self.mu = float(mu)
        self.Re = float(Re)
        self.pneumatic_trail = float(pneumatic_trail)
        self.v_low = float(v_low)
        self.steered = bool(steered)
        self.Fz_nominal = None if Fz_nominal is None else float(Fz_nominal)
        self.load_sensitivity = float(load_sensitivity)

        inputs = [("omega", "rad/s"), ("vx", "m/s"), ("vy_axle", "m/s"), ("Fz", "N")]
        if self.steered:
            inputs.append(("delta", "rad"))
        super().__init__(
            num_inputs=len(inputs),
            num_outputs=5,
            name=name,
            inputs=inputs,
            outputs=[
                ("Fx", "N"),
                ("Fy", "N"),
                ("Mz", "N*m"),
                ("kappa", None),
                ("alpha", "rad"),
            ],
        )

    def slip(self, omega, vx, vy_axle, delta=0.0):
        """(kappa, alpha) for this hub state, regularised near standstill.

        The hub velocity is resolved into the wheel frame first, so the
        slip angle is the angle between the wheel's heading and where it
        is actually going.
        """
        cd, sd = np.cos(delta), np.sin(delta)
        vx_w = vx * cd + vy_axle * sd  # longitudinal, wheel frame
        vy_w = vy_axle * cd - vx * sd  # lateral, wheel frame

        # a vanishing denominator is the classic way these models blow up
        # at standstill; clamp it rather than letting slip go to infinity
        denom = max(abs(vx_w), self.v_low)
        kappa = (omega * self.Re - vx_w) / denom
        alpha = np.arctan2(vy_w, denom)
        return kappa, alpha

    def _load_factor(self, Fz):
        return (max(Fz, 0.0) / self.Fz_nominal) ** self.load_sensitivity

    def cornering_stiffness(self, Fz):
        """Cornering stiffness at this normal load.

        With `Fz_nominal` unset this is a constant -- the classic Fiala
        parameterisation. Setting it scales the stiffness as
        ``(Fz/Fz_nominal) ** load_sensitivity``.
        """
        if self.Fz_nominal is None:
            return self.C_alpha
        return self.C_alpha * self._load_factor(Fz)

    def peak_friction(self, Fz):
        """Friction coefficient at this normal load.

        This is the half of load sensitivity that matters most for lateral
        load transfer. With a CONSTANT mu an axle's saturated capability is
        ``mu Fz_inner + mu Fz_outer = mu Fz_total``, exactly unchanged by
        moving load across the axle, and its linear-region stiffness is
        unchanged too -- only Fiala's intermediate cubic responds, weakly,
        because the critical slip angle moves with load. Real tires lose
        friction as they are loaded up, and that concavity is most of what
        makes roll couple distribution a balance knob.

        So when `Fz_nominal` is set, mu scales as
        ``(Fz/Fz_nominal) ** (load_sensitivity - 1)``, which makes the peak
        force ``mu Fz`` grow as ``Fz ** load_sensitivity`` -- the same
        concave law as the stiffness, from one exponent. Real tires sit
        around 0.6 to 0.9; an exponent of exactly 1 restores the degenerate
        case where transfer cancels and the four-wheel body behaves like
        the bicycle model.
        """
        if self.Fz_nominal is None:
            return self.mu
        if Fz <= 0.0:
            return self.mu
        return self.mu * self._load_factor(Fz) * self.Fz_nominal / Fz

    def forces(self, kappa, alpha, Fz):
        """(Fx, Fy) with friction-circle limiting of the pure-slip forces."""
        if Fz <= 0.0:  # wheel off the ground carries nothing
            return 0.0, 0.0
        mu = self.peak_friction(Fz)
        Fx = fiala_longitudinal(kappa, Fz, mu, self.C_kappa)
        Fy = fiala_lateral(alpha, Fz, mu, self.cornering_stiffness(Fz))

        limit = mu * Fz
        demand = np.hypot(Fx, Fy)
        if demand > limit:
            scale = limit / demand
            Fx *= scale
            Fy *= scale
        return Fx, Fy

    def aligning_moment(self, alpha, Fy, Fz):
        if Fz <= 0.0:
            return 0.0
        alpha_c = np.arctan(
            3.0 * self.peak_friction(Fz) * Fz / self.cornering_stiffness(Fz)
        )
        trail = self.pneumatic_trail * max(0.0, 1.0 - abs(alpha) / alpha_c)
        return -trail * Fy

    def output(self, t, u):
        delta = float(u[4]) if self.steered else 0.0
        kappa, alpha = self.slip(float(u[0]), float(u[1]), float(u[2]), delta)
        Fz = float(u[3])
        Fx, Fy = self.forces(kappa, alpha, Fz)
        return np.array([Fx, Fy, self.aligning_moment(alpha, Fy, Fz), kappa, alpha])


# ==========================================================================
# wheel
# ==========================================================================
class Wheel(Block):
    """Wheel rotational dynamics: ``J omega' = tau_drive - tau_brake - Fx Re``.
    
    Its output is a pure function of its state, deliberately: the tire
    force it consumes never reaches its outputs, so the compiler does not
    mistake the wheel/tire pair for an algebraic loop.
    
    Brake torque always opposes rotation, through a ``tanh`` around zero
    speed rather than a hard ``sign``. That regularisation is what keeps a
    locked wheel from chattering; it also means this block models
    approach-to-lock but not true stick-slip, for which the brake torque
    would have to switch mode on a located zero crossing.
    
    Parameters
    ----------
    J
        rotational inertia (kg m^2).
    Re
        effective rolling radius (m). Must match the :class:`FialaTire`.
    omega0
        initial wheel speed (rad/s).
    omega_eps
        transition scale of the tanh around zero speed (rad/s).
    
    Inputs
        ``tau_drive`` (Nm), ``tau_brake`` (Nm, magnitude), ``Fx`` (N).
    Outputs
        ``omega`` (rad/s), ``v_wheel`` (m/s, ``omega * Re``).
    """

    OMEGA, V_WHEEL = 0, 1

    def __init__(
        self,
        J: float = 1.2,
        Re: float = 0.31,
        omega0: float = 0.0,
        omega_eps: float = 1.0,
        name: Optional[str] = None,
    ):
        if J <= 0:
            raise ValueError("wheel inertia must be positive")
        self.J = float(J)
        self.Re = float(Re)
        self.omega_eps = float(omega_eps)

        super().__init__(
            num_inputs=3,
            num_outputs=2,
            num_states=1,
            name=name,
            inputs=[("tau_drive", "N*m"), ("tau_brake", "N*m"), ("Fx", "N")],
            outputs=[("omega", "rad/s"), ("v_wheel", "m/s")],
            states=[("omega", "rad/s")],
        )
        self.x0 = np.array([float(omega0)])

    def derivative(self, t, x, u):
        omega = x[0]
        tau_drive, tau_brake, Fx = float(u[0]), float(u[1]), float(u[2])
        opposing = abs(tau_brake) * np.tanh(omega / self.omega_eps)
        return np.array([(tau_drive - opposing - Fx * self.Re) / self.J])

    def output(self, t, x):
        return np.array([x[0], x[0] * self.Re])


# ==========================================================================
# chassis
# ==========================================================================
class VehicleBody3DOF(Block):
    """Planar (bicycle) vehicle body: longitudinal, lateral and yaw.
    
    States are ``[vx, vy, r, psi, X, Y, ax, ay]``. The last two are the
    accelerations passed through a first-order lag of time constant
    `tau_load`, standing in for the suspension: that is what lets the
    normal loads be reported as functions of STATE rather than of the
    current tire forces, which is what would otherwise make load transfer
    an algebraic loop. Everything this block outputs is a function of its
    states, so no loop can close through it.
    
    Front tire forces come in the FRONT WHEEL frame and are resolved by
    the steer angle here; rear forces are already in the body frame.
    
    Parameters
    ----------
    mass
        vehicle mass (kg).
    Izz
        yaw inertia (kg m^2).
    a, b
        distance from CG to the front and rear axle (m).
    h_cg
        CG height (m), which sets the longitudinal load transfer.
    Cd, frontal_area, rho
        aerodynamic drag.
    Crr
        rolling resistance coefficient.
    tau_load
        suspension lag on the load transfer (s).
    v_low
        speed below which slip denominators are regularised (m/s).
    x0
        initial ``[vx, vy, r, psi, X, Y]`` (accelerations start at zero).
    
    Inputs
        ``Fxf``, ``Fyf`` (N, front wheel frame), ``Fxr``, ``Fyr`` (N, body
        frame), ``delta`` (rad).
    Outputs
        ``vx``, ``vy``, ``r``, ``psi``, ``X``, ``Y``, ``ax``, ``ay``,
        ``vy_f``, ``vy_r`` (axle lateral velocities), ``Fz_f``, ``Fz_r``.
    """

    VX, VY, R, PSI, X, Y, AX, AY, VY_F, VY_R, FZ_F, FZ_R = range(12)

    def __init__(
        self,
        mass: float = 1500.0,
        Izz: float = 2500.0,
        a: float = 1.2,
        b: float = 1.5,
        h_cg: float = 0.55,
        Cd: float = 0.32,
        frontal_area: float = 2.2,
        rho: float = 1.225,
        Crr: float = 0.012,
        tau_load: float = 0.05,
        v_low: float = 1.0,
        x0=None,
        name: Optional[str] = None,
    ):
        if mass <= 0 or Izz <= 0:
            raise ValueError("mass and yaw inertia must be positive")
        if a <= 0 or b <= 0:
            raise ValueError("both axle distances must be positive")
        if tau_load <= 0:
            raise ValueError("tau_load must be positive (it breaks the load loop)")
        self.mass = float(mass)
        self.Izz = float(Izz)
        self.a = float(a)
        self.b = float(b)
        self.L = self.a + self.b
        self.h_cg = float(h_cg)
        self.Cd = float(Cd)
        self.frontal_area = float(frontal_area)
        self.rho = float(rho)
        self.Crr = float(Crr)
        self.tau_load = float(tau_load)
        self.v_low = float(v_low)

        labels = [
            ("vx", "m/s"),
            ("vy", "m/s"),
            ("r", "rad/s"),
            ("psi", "rad"),
            ("X", "m"),
            ("Y", "m"),
            ("ax", "m/s^2"),
            ("ay", "m/s^2"),
        ]
        super().__init__(
            num_inputs=5,
            num_outputs=12,
            num_states=8,
            name=name,
            inputs=[
                ("Fxf", "N"),
                ("Fyf", "N"),
                ("Fxr", "N"),
                ("Fyr", "N"),
                ("delta", "rad"),
            ],
            outputs=labels
            + [
                ("vy_f", "m/s"),
                ("vy_r", "m/s"),
                ("Fz_f", "N"),
                ("Fz_r", "N"),
            ],
            states=labels,
        )
        self.x0 = np.zeros(8)
        if x0 is not None:
            initial = np.atleast_1d(np.asarray(x0, dtype=float))
            if initial.size not in (6, 8):
                raise ValueError("x0 must be [vx, vy, r, psi, X, Y] (or all 8 states)")
            self.x0[: initial.size] = initial

    # ---- static axle loads -------------------------------------------------
    @property
    def static_load_front(self) -> float:
        return self.mass * GRAVITY * self.b / self.L

    @property
    def static_load_rear(self) -> float:
        return self.mass * GRAVITY * self.a / self.L

    def _resistance(self, vx):
        """Aerodynamic drag plus rolling resistance, both opposing motion."""
        drag = 0.5 * self.rho * self.Cd * self.frontal_area * vx * abs(vx)
        rolling = self.Crr * self.mass * GRAVITY * np.tanh(vx / self.v_low)
        return drag + rolling

    def derivative(self, t, x, u):
        vx, vy, r = x[0], x[1], x[2]
        psi = x[3]
        ax_lag, ay_lag = x[6], x[7]
        Fxf, Fyf, Fxr, Fyr, delta = (float(v) for v in u[:5])

        cd, sd = np.cos(delta), np.sin(delta)
        # front forces arrive in the wheel frame; resolve them into the body
        Fx_body = Fxf * cd - Fyf * sd + Fxr - self._resistance(vx)
        Fy_body = Fxf * sd + Fyf * cd + Fyr
        Mz = self.a * (Fxf * sd + Fyf * cd) - self.b * Fyr

        ax = Fx_body / self.mass
        ay = Fy_body / self.mass

        dvx = ax + vy * r
        dvy = ay - vx * r
        dr = Mz / self.Izz

        return np.array(
            [
                dvx,
                dvy,
                dr,
                r,
                vx * np.cos(psi) - vy * np.sin(psi),
                vx * np.sin(psi) + vy * np.cos(psi),
                (ax - ax_lag) / self.tau_load,
                (ay - ay_lag) / self.tau_load,
            ]
        )

    def output(self, t, x):
        vy, r, ax_lag = x[1], x[2], x[6]
        # longitudinal load transfer, through the suspension lag
        transfer = self.mass * ax_lag * self.h_cg / self.L
        return np.concatenate(
            [
                x,
                [
                    vy + self.a * r,
                    vy - self.b * r,
                    max(0.0, self.static_load_front - transfer),
                    max(0.0, self.static_load_rear + transfer),
                ],
            ]
        )

    # ---- closed-form handling predictions ----------------------------------
    def understeer_gradient(self, C_alpha_front, C_alpha_rear) -> float:
        """Gillespie's K = W_f/C_af - W_r/C_ar, in rad per g.

        Positive is understeer. This is what a slowly-increasing-steer test
        measures as the slope of steer angle against lateral acceleration,
        so it is the natural thing to validate a model against.
        """
        return (
            self.static_load_front / C_alpha_front
            - self.static_load_rear / C_alpha_rear
        )

    def steady_state_steer(self, radius, speed, C_alpha_front, C_alpha_rear) -> float:
        """Steer angle to hold `radius` at `speed`: delta = L/R + K ay/g."""
        K = self.understeer_gradient(C_alpha_front, C_alpha_rear)
        return self.L / radius + K * speed**2 / (radius * GRAVITY)

    def yaw_rate_gain(self, speed, C_alpha_front, C_alpha_rear) -> float:
        """Steady-state r/delta, the classic bicycle-model handling gain."""
        K = self.understeer_gradient(C_alpha_front, C_alpha_rear)
        return speed / (self.L + K * speed**2 / GRAVITY)


class VehicleBody4Wheel(Block):
    """Planar body with four corners, so load transfers sideways as well.
    
    Same three degrees of freedom as :class:`VehicleBody3DOF` -- there is
    still no roll DOF -- but the weight is carried at four contact patches
    instead of two axles, which buys three things the bicycle model simply
    cannot express:
    
    * **Roll couple distribution.** `roll_couple_front` splits the lateral
      transfer between the axles, and that is the classic handling-balance
      knob: stiffen the front and the car understeers. It only works with
      a LOAD-SENSITIVE tire -- see :meth:`FialaTire.cornering_stiffness`,
      because with stiffness proportional to load the transfer cancels.
    * **Left/right asymmetry.** Per-corner friction gives split-mu
      braking, and the differing longitudinal forces make a real yaw
      moment through the track, which is also how torque vectoring works.
    * **Inside wheel lift.** A corner's load is clamped at zero, so hard
      cornering unloads the inside wheels the way it actually does.
    
    Roll is quasi-static: the lateral transfer follows the lagged lateral
    acceleration, with no roll angle state and no roll inertia. Transient
    roll and its phase lag need a fourth degree of freedom.
    
    Front tire forces arrive in the FRONT WHEEL frame (both front wheels
    take the same steer angle -- parallel steer, not Ackermann); rear
    forces are already in the body frame. Tire aligning moments are not
    summed into the yaw equation: they matter for steering feel, and this
    block models vehicle motion.
    
    Parameters
    ----------
    mass, Izz, a, b, h_cg, Cd, frontal_area, rho, Crr, tau_load, v_low, x0
        As for :class:`VehicleBody3DOF`.
    track_front, track_rear
        wheel centre-to-centre spacing (m).
    roll_couple_front
        fraction of the lateral load transfer taken by the
        front axle, in [0, 1]. 0.5 splits it evenly.
    
    Inputs
        ``Fx_fl``, ``Fy_fl``, ``Fx_fr``, ``Fy_fr`` (front wheel frame),
        ``Fx_rl``, ``Fy_rl``, ``Fx_rr``, ``Fy_rr`` (body frame), ``delta``.
    Outputs
        ``vx``, ``vy``, ``r``, ``psi``, ``X``, ``Y``, ``ax``, ``ay``, then
        the per-corner longitudinal speeds ``vx_fl..vx_rr``, the per-axle
        lateral speeds ``vy_f``, ``vy_r``, and the corner loads
        ``Fz_fl..Fz_rr``.
    """

    # inputs
    FX_FL, FY_FL, FX_FR, FY_FR, FX_RL, FY_RL, FX_RR, FY_RR, DELTA = range(9)
    # outputs
    VX, VY, R, PSI, X, Y, AX, AY = range(8)
    VX_FL, VX_FR, VX_RL, VX_RR = 8, 9, 10, 11
    VY_F, VY_R = 12, 13
    FZ_FL, FZ_FR, FZ_RL, FZ_RR = 14, 15, 16, 17

    def __init__(
        self,
        mass: float = 1500.0,
        Izz: float = 2500.0,
        a: float = 1.2,
        b: float = 1.5,
        h_cg: float = 0.55,
        track_front: float = 1.55,
        track_rear: float = 1.55,
        roll_couple_front: float = 0.5,
        Cd: float = 0.32,
        frontal_area: float = 2.2,
        rho: float = 1.225,
        Crr: float = 0.012,
        tau_load: float = 0.05,
        v_low: float = 1.0,
        x0=None,
        name: Optional[str] = None,
    ):
        if mass <= 0 or Izz <= 0:
            raise ValueError("mass and yaw inertia must be positive")
        if a <= 0 or b <= 0:
            raise ValueError("both axle distances must be positive")
        if track_front <= 0 or track_rear <= 0:
            raise ValueError("both tracks must be positive")
        if not 0.0 <= roll_couple_front <= 1.0:
            raise ValueError("roll_couple_front is a front fraction in [0, 1]")
        if tau_load <= 0:
            raise ValueError("tau_load must be positive (it breaks the load loop)")

        self.mass = float(mass)
        self.Izz = float(Izz)
        self.a = float(a)
        self.b = float(b)
        self.L = self.a + self.b
        self.h_cg = float(h_cg)
        self.track_front = float(track_front)
        self.track_rear = float(track_rear)
        self.roll_couple_front = float(roll_couple_front)
        self.Cd = float(Cd)
        self.frontal_area = float(frontal_area)
        self.rho = float(rho)
        self.Crr = float(Crr)
        self.tau_load = float(tau_load)
        self.v_low = float(v_low)

        state_labels = [
            ("vx", "m/s"),
            ("vy", "m/s"),
            ("r", "rad/s"),
            ("psi", "rad"),
            ("X", "m"),
            ("Y", "m"),
            ("ax", "m/s^2"),
            ("ay", "m/s^2"),
        ]
        corners = ("fl", "fr", "rl", "rr")
        super().__init__(
            num_inputs=9,
            num_outputs=18,
            num_states=8,
            name=name,
            inputs=[(f"F{axis}_{c}", "N") for c in corners for axis in ("x", "y")]
            + [("delta", "rad")],
            outputs=state_labels
            + [(f"vx_{c}", "m/s") for c in corners]
            + [("vy_f", "m/s"), ("vy_r", "m/s")]
            + [(f"Fz_{c}", "N") for c in corners],
            states=state_labels,
        )
        self.x0 = np.zeros(8)
        if x0 is not None:
            initial = np.atleast_1d(np.asarray(x0, dtype=float))
            if initial.size not in (6, 8):
                raise ValueError("x0 must be [vx, vy, r, psi, X, Y] (or all 8 states)")
            self.x0[: initial.size] = initial

    # ---- static corner loads -----------------------------------------------
    @property
    def static_load_front(self) -> float:
        """Per-WHEEL static load at the front."""
        return self.mass * GRAVITY * self.b / (2.0 * self.L)

    @property
    def static_load_rear(self) -> float:
        return self.mass * GRAVITY * self.a / (2.0 * self.L)

    def _resistance(self, vx):
        drag = 0.5 * self.rho * self.Cd * self.frontal_area * vx * abs(vx)
        rolling = self.Crr * self.mass * GRAVITY * np.tanh(vx / self.v_low)
        return drag + rolling

    def corner_loads(self, ax, ay):
        """The four normal loads at these (lagged) accelerations.

        Positive `ax` shifts load rearward; positive `ay` is a left turn,
        which rolls the car right and loads the RIGHT-hand wheels. Each
        corner is clamped at zero -- an unloaded wheel cannot pull down.
        """
        longitudinal = self.mass * ax * self.h_cg / self.L  # front -> rear
        roll_moment = self.mass * ay * self.h_cg
        lateral_front = self.roll_couple_front * roll_moment / self.track_front
        lateral_rear = (1.0 - self.roll_couple_front) * roll_moment / self.track_rear

        front = self.static_load_front - 0.5 * longitudinal
        rear = self.static_load_rear + 0.5 * longitudinal
        return (
            max(0.0, front - lateral_front),  # front left
            max(0.0, front + lateral_front),  # front right
            max(0.0, rear - lateral_rear),  # rear left
            max(0.0, rear + lateral_rear),  # rear right
        )

    def derivative(self, t, x, u):
        vx, vy, r, psi = x[0], x[1], x[2], x[3]
        ax_lag, ay_lag = x[6], x[7]
        (Fx_fl, Fy_fl, Fx_fr, Fy_fr, Fx_rl, Fy_rl, Fx_rr, Fy_rr, delta) = (
            float(v) for v in u[:9]
        )

        cd, sd = np.cos(delta), np.sin(delta)
        # resolve each front corner out of its wheel frame individually, so
        # a left/right force difference survives into the yaw equation
        fl_x, fl_y = Fx_fl * cd - Fy_fl * sd, Fx_fl * sd + Fy_fl * cd
        fr_x, fr_y = Fx_fr * cd - Fy_fr * sd, Fx_fr * sd + Fy_fr * cd

        Fx_body = fl_x + fr_x + Fx_rl + Fx_rr - self._resistance(vx)
        Fy_body = fl_y + fr_y + Fy_rl + Fy_rr

        # yaw from the axle lateral forces, plus the couple that any
        # left/right longitudinal imbalance makes across the track --
        # split-mu braking and torque vectoring both live in that term
        Mz = (
            self.a * (fl_y + fr_y)
            - self.b * (Fy_rl + Fy_rr)
            + 0.5 * self.track_front * (fr_x - fl_x)
            + 0.5 * self.track_rear * (Fx_rr - Fx_rl)
        )

        ax = Fx_body / self.mass
        ay = Fy_body / self.mass
        return np.array(
            [
                ax + vy * r,
                ay - vx * r,
                Mz / self.Izz,
                r,
                vx * np.cos(psi) - vy * np.sin(psi),
                vx * np.sin(psi) + vy * np.cos(psi),
                (ax - ax_lag) / self.tau_load,
                (ay - ay_lag) / self.tau_load,
            ]
        )

    def output(self, t, x):
        vx, vy, r = x[0], x[1], x[2]
        ax_lag, ay_lag = x[6], x[7]
        half_f, half_r = 0.5 * self.track_front, 0.5 * self.track_rear
        # v = v_cg + omega x r, with the left wheels at +track/2
        return np.concatenate(
            [
                x,
                [
                    vx - r * half_f,  # front left
                    vx + r * half_f,  # front right
                    vx - r * half_r,  # rear left
                    vx + r * half_r,  # rear right
                    vy + self.a * r,
                    vy - self.b * r,
                ],
                self.corner_loads(ax_lag, ay_lag),
            ]
        )

    # ---- handling predictions, shared with the bicycle model ---------------
    def understeer_gradient(self, C_alpha_front, C_alpha_rear) -> float:
        """K = W_f/C_af - W_r/C_ar, with AXLE loads and AXLE stiffnesses."""
        return (
            2.0 * self.static_load_front / C_alpha_front
            - 2.0 * self.static_load_rear / C_alpha_rear
        )

    def yaw_rate_gain(self, speed, C_alpha_front, C_alpha_rear) -> float:
        K = self.understeer_gradient(C_alpha_front, C_alpha_rear)
        return speed / (self.L + K * speed**2 / GRAVITY)


# ==========================================================================
# driver and maneuvers
# ==========================================================================
class LongitudinalDriver(Block):
    """PI speed tracker that splits its command into throttle and brake.
    
    Outputs are normalised demands in ``[0, 1]``; scale them to torques
    with a :class:`~blocksim.math.Gain`. The integrator is clamped while a
    demand is saturated, so a long acceleration at full throttle does not
    wind up and then overshoot.
    
    Parameters
    ----------
    Kp, Ki
        gains on the speed error (1 per m/s, 1 per m).
    brake_ratio
        brake demand per unit of negative command -- braking is
        far more authoritative than the engine, so the same error should
        not ask for the same effort in both directions.
    deadband
        speed error (m/s) inside which neither pedal is applied,
        which stops the driver dithering between them at steady speed.
    
    Inputs
        ``v_ref`` (m/s), ``vx`` (m/s).
    Outputs
        ``throttle`` (0..1), ``brake`` (0..1).
    """

    THROTTLE, BRAKE = 0, 1

    def __init__(
        self,
        Kp: float = 0.5,
        Ki: float = 0.1,
        brake_ratio: float = 1.0,
        deadband: float = 0.0,
        name: Optional[str] = None,
    ):
        self.Kp = float(Kp)
        self.Ki = float(Ki)
        self.brake_ratio = float(brake_ratio)
        self.deadband = float(deadband)

        super().__init__(
            num_inputs=2,
            num_outputs=2,
            num_states=1,
            name=name,
            inputs=[("v_ref", "m/s"), ("vx", "m/s")],
            outputs=[("throttle", None), ("brake", None)],
            states=[("integral", None)],
        )
        self.x0 = np.zeros(1)

    def _command(self, x, u):
        error = float(u[0]) - float(u[1])
        if abs(error) < self.deadband:
            error = 0.0
        return error, self.Kp * error + self.Ki * x[0]

    def derivative(self, t, x, u):
        error, command = self._command(x, u)
        # clamp the integrator whenever the pedal it drives is on its stop
        if (command > 1.0 and error > 0.0) or (command < -1.0 and error < 0.0):
            return np.array([0.0])
        return np.array([error])

    def output(self, t, x, u):
        _error, command = self._command(x, u)
        throttle = float(np.clip(command, 0.0, 1.0))
        brake = float(np.clip(-command * self.brake_ratio, 0.0, 1.0))
        return np.array([throttle, brake])


class SteeringManeuver(Block):
    """Open-loop steer-angle profiles for standard handling tests.

    ``profile`` selects one of:

    ``step``
        Step to `amplitude` at `t_start`.
    ``ramp``
        Slowly increasing steer: a linear ramp of `ramp_rate` rad/s, the
        test used to measure the understeer gradient.
    ``double_lane_change``
        One full sine period out, a dwell, then one full period back --
        the open-loop approximation of the ISO 3888 course. Not the ISO
        test itself, which is a cone layout driven closed-loop.
    ``sine_dwell``
        NHTSA FMVSS 126: a sine at `frequency`, held at the second peak
        for `dwell`, then completed.
    ``swept_sine``
        Constant-amplitude sine sweeping from `f_start` to `f_end`, for
        frequency-response identification.

    Outputs
        ``delta`` (rad).
    """

    PROFILES = ("step", "ramp", "double_lane_change", "sine_dwell", "swept_sine")

    def __init__(
        self,
        profile: str = "step",
        amplitude: float = 0.05,
        t_start: float = 1.0,
        frequency: float = 0.7,
        dwell: float = 0.5,
        gap: float = 0.5,
        ramp_rate: float = 0.01,
        f_start: float = 0.1,
        f_end: float = 4.0,
        duration: float = 10.0,
        name: Optional[str] = None,
    ):
        if profile not in self.PROFILES:
            raise ValueError(
                f"unknown profile {profile!r}; choose from {', '.join(self.PROFILES)}"
            )
        self.profile = profile
        self.amplitude = float(amplitude)
        self.t_start = float(t_start)
        self.frequency = float(frequency)
        self.dwell = float(dwell)
        self.gap = float(gap)
        self.ramp_rate = float(ramp_rate)
        self.f_start = float(f_start)
        self.f_end = float(f_end)
        self.duration = float(duration)

        super().__init__(
            num_inputs=0,
            num_outputs=1,
            name=name,
            outputs=[("delta", "rad")],
        )

    def output(self, t):
        return np.array([getattr(self, f"_{self.profile}")(t - self.t_start)])

    # ---- profiles, each taking time SINCE t_start ---------------------------
    def _step(self, tau):
        return self.amplitude if tau >= 0.0 else 0.0

    def _ramp(self, tau):
        return self.ramp_rate * tau if tau > 0.0 else 0.0

    def _double_lane_change(self, tau):
        period = 1.0 / self.frequency
        if tau < 0.0:
            return 0.0
        if tau < period:  # out
            return self.amplitude * np.sin(2.0 * np.pi * self.frequency * tau)
        if tau < period + self.gap:  # straighten up
            return 0.0
        back = tau - period - self.gap
        if back < period:  # and back
            return -self.amplitude * np.sin(2.0 * np.pi * self.frequency * back)
        return 0.0

    def _sine_dwell(self, tau):
        period = 1.0 / self.frequency
        if tau < 0.0:
            return 0.0
        if tau < 0.75 * period:  # up, over, and down to the second peak
            return self.amplitude * np.sin(2.0 * np.pi * self.frequency * tau)
        if tau < 0.75 * period + self.dwell:  # held at the peak
            return -self.amplitude
        rest = tau - self.dwell
        if rest < period:
            return self.amplitude * np.sin(2.0 * np.pi * self.frequency * rest)
        return 0.0

    def _swept_sine(self, tau):
        if tau < 0.0 or tau > self.duration:
            return 0.0
        rate = (self.f_end - self.f_start) / self.duration
        phase = 2.0 * np.pi * (self.f_start * tau + 0.5 * rate * tau**2)
        return self.amplitude * np.sin(phase)


# ==========================================================================
# reference assembly
# ==========================================================================
@dataclass
class VehicleAssembly:
    """The blocks of an assembled vehicle, so a caller can read or retune
    any of them after the wiring is done."""

    system: System
    body: VehicleBody3DOF
    tire_front: FialaTire
    tire_rear: FialaTire
    wheel_front: Wheel
    wheel_rear: Wheel
    driver: LongitudinalDriver
    steering: SteeringManeuver
    speed_reference: object


def rear_wheel_drive_vehicle(
    speed: float = 20.0,
    body: Optional[VehicleBody3DOF] = None,
    tire_front: Optional[FialaTire] = None,
    tire_rear: Optional[FialaTire] = None,
    wheel_front: Optional[Wheel] = None,
    wheel_rear: Optional[Wheel] = None,
    driver: Optional[LongitudinalDriver] = None,
    steering: Optional[SteeringManeuver] = None,
    drive_torque: float = 2000.0,
    brake_torque: float = 6000.0,
    brake_bias: float = 0.6,
    system: Optional[System] = None,
) -> VehicleAssembly:
    """Wire the five blocks into a rear-wheel-drive car, ready to run.

    The assembly is the fiddly part -- twenty connections, and getting the
    reference frames wrong is silent -- so it lives here rather than being
    retyped per study. Every block can be passed in pre-configured; the
    defaults give a 1500 kg saloon trimmed at `speed` on a mu = 0.9 road.

    `brake_bias` is the fraction of brake torque at the front axle, which
    is forward-biased on a real car because load transfer under braking
    puts the grip there.
    """
    if not 0.0 <= brake_bias <= 1.0:
        raise ValueError("brake_bias is a front fraction in [0, 1]")

    from .math import Gain
    from .sources import Constant

    sys = system if system is not None else System()
    body = body or VehicleBody3DOF(x0=[speed, 0.0, 0.0, 0.0, 0.0, 0.0], name="body")
    tire_front = tire_front or FialaTire(steered=True, name="tire_front")
    tire_rear = tire_rear or FialaTire(steered=False, name="tire_rear")
    if tire_front.steered is not True:
        raise ValueError("the front tire of a steered vehicle needs steered=True")

    wheel_front = wheel_front or Wheel(
        Re=tire_front.Re, omega0=speed / tire_front.Re, name="wheel_front"
    )
    wheel_rear = wheel_rear or Wheel(
        Re=tire_rear.Re, omega0=speed / tire_rear.Re, name="wheel_rear"
    )
    driver = driver or LongitudinalDriver(Kp=0.5, Ki=0.2, name="driver")
    steering = steering or SteeringManeuver(
        profile="step", amplitude=0.0, name="steering"
    )

    reference = Constant(value=speed, name="v_ref")
    throttle_gain = Gain(K=drive_torque, name="drive_torque")
    brake_front = Gain(K=brake_torque * brake_bias, name="brake_front")
    brake_rear = Gain(K=brake_torque * (1.0 - brake_bias), name="brake_rear")
    no_drive = Constant(value=0.0, name="no_front_drive")

    for blk in (
        body,
        tire_front,
        tire_rear,
        wheel_front,
        wheel_rear,
        driver,
        steering,
        reference,
        throttle_gain,
        brake_front,
        brake_rear,
        no_drive,
    ):
        sys.add(blk)

    # driver: speed error -> pedal demands -> torques
    sys.connect(reference, 0, driver, 0)
    sys.connect(body, VehicleBody3DOF.VX, driver, 1)
    sys.connect(driver, LongitudinalDriver.THROTTLE, throttle_gain, 0)
    sys.connect(driver, LongitudinalDriver.BRAKE, brake_front, 0)
    sys.connect(driver, LongitudinalDriver.BRAKE, brake_rear, 0)

    # wheels: the front is braked only, the rear is driven and braked
    sys.connect(no_drive, 0, wheel_front, 0)
    sys.connect(brake_front, 0, wheel_front, 1)
    sys.connect(tire_front, FialaTire.FX, wheel_front, 2)
    sys.connect(throttle_gain, 0, wheel_rear, 0)
    sys.connect(brake_rear, 0, wheel_rear, 1)
    sys.connect(tire_rear, FialaTire.FX, wheel_rear, 2)

    # tires: hub kinematics and normal load in, contact forces out
    sys.connect(wheel_front, Wheel.OMEGA, tire_front, 0)
    sys.connect(body, VehicleBody3DOF.VX, tire_front, 1)
    sys.connect(body, VehicleBody3DOF.VY_F, tire_front, 2)
    sys.connect(body, VehicleBody3DOF.FZ_F, tire_front, 3)
    sys.connect(steering, 0, tire_front, 4)

    sys.connect(wheel_rear, Wheel.OMEGA, tire_rear, 0)
    sys.connect(body, VehicleBody3DOF.VX, tire_rear, 1)
    sys.connect(body, VehicleBody3DOF.VY_R, tire_rear, 2)
    sys.connect(body, VehicleBody3DOF.FZ_R, tire_rear, 3)

    # contact forces back into the chassis (front still in the wheel frame)
    sys.connect(tire_front, FialaTire.FX, body, 0)
    sys.connect(tire_front, FialaTire.FY, body, 1)
    sys.connect(tire_rear, FialaTire.FX, body, 2)
    sys.connect(tire_rear, FialaTire.FY, body, 3)
    sys.connect(steering, 0, body, 4)

    return VehicleAssembly(
        system=sys,
        body=body,
        tire_front=tire_front,
        tire_rear=tire_rear,
        wheel_front=wheel_front,
        wheel_rear=wheel_rear,
        driver=driver,
        steering=steering,
        speed_reference=reference,
    )


@dataclass
class FourWheelAssembly:
    """The blocks of an assembled four-corner vehicle.

    `tires` and `wheels` are in corner order: front left, front right,
    rear left, rear right.
    """

    system: System
    body: VehicleBody4Wheel
    tires: tuple
    wheels: tuple
    driver: LongitudinalDriver
    steering: SteeringManeuver
    speed_reference: object

    CORNERS = ("fl", "fr", "rl", "rr")

    def tire(self, corner: str) -> FialaTire:
        return self.tires[self.CORNERS.index(corner)]

    def wheel(self, corner: str) -> Wheel:
        return self.wheels[self.CORNERS.index(corner)]


def four_wheel_vehicle(
    speed: float = 20.0,
    body: Optional[VehicleBody4Wheel] = None,
    tires=None,
    driver: Optional[LongitudinalDriver] = None,
    steering: Optional[SteeringManeuver] = None,
    drive_torque: float = 2000.0,
    brake_torque: float = 6000.0,
    brake_bias: float = 0.6,
    system: Optional[System] = None,
) -> FourWheelAssembly:
    """Wire four corners onto a :class:`VehicleBody4Wheel`, ready to run.

    `tires` is four :class:`FialaTire` blocks in corner order (front left,
    front right, rear left, rear right); the two front ones must have
    ``steered=True``. Giving them different `mu` is how you set up a
    split-mu surface.

    Drive torque is split evenly across the rear wheels, which is what an
    open differential does; brake torque is split by `brake_bias` front to
    rear and evenly left to right.
    """
    if not 0.0 <= brake_bias <= 1.0:
        raise ValueError("brake_bias is a front fraction in [0, 1]")

    from .math import Gain
    from .sources import Constant

    sys = system if system is not None else System()
    body = body or VehicleBody4Wheel(x0=[speed, 0.0, 0.0, 0.0, 0.0, 0.0], name="body")
    if tires is None:
        tires = tuple(
            FialaTire(steered=corner in ("fl", "fr"), name=f"tire_{corner}")
            for corner in FourWheelAssembly.CORNERS
        )
    tires = tuple(tires)
    if len(tires) != 4:
        raise ValueError("four tires are needed, in order fl, fr, rl, rr")
    if not (tires[0].steered and tires[1].steered):
        raise ValueError("both front tires need steered=True")
    if tires[2].steered or tires[3].steered:
        raise ValueError("the rear tires of this vehicle are not steered")

    wheels = tuple(
        Wheel(Re=tire.Re, omega0=speed / tire.Re, name=f"wheel_{corner}")
        for tire, corner in zip(tires, FourWheelAssembly.CORNERS)
    )
    driver = driver or LongitudinalDriver(Kp=0.5, Ki=0.2, name="driver")
    steering = steering or SteeringManeuver(
        profile="step", amplitude=0.0, name="steering"
    )

    reference = Constant(value=speed, name="v_ref")
    # an open differential splits the drive torque evenly across the axle
    drive = Gain(K=0.5 * drive_torque, name="drive_torque")
    brake_f = Gain(K=0.5 * brake_torque * brake_bias, name="brake_front")
    brake_r = Gain(K=0.5 * brake_torque * (1.0 - brake_bias), name="brake_rear")
    no_drive = Constant(value=0.0, name="no_front_drive")

    for blk in (body, driver, steering, reference, drive, brake_f, brake_r, no_drive):
        sys.add(blk)
    for blk in tires + wheels:
        sys.add(blk)

    sys.connect(reference, 0, driver, 0)
    sys.connect(body, VehicleBody4Wheel.VX, driver, 1)
    sys.connect(driver, LongitudinalDriver.THROTTLE, drive, 0)
    sys.connect(driver, LongitudinalDriver.BRAKE, brake_f, 0)
    sys.connect(driver, LongitudinalDriver.BRAKE, brake_r, 0)

    hub_speed = (
        VehicleBody4Wheel.VX_FL,
        VehicleBody4Wheel.VX_FR,
        VehicleBody4Wheel.VX_RL,
        VehicleBody4Wheel.VX_RR,
    )
    axle_lateral = (
        VehicleBody4Wheel.VY_F,
        VehicleBody4Wheel.VY_F,
        VehicleBody4Wheel.VY_R,
        VehicleBody4Wheel.VY_R,
    )
    corner_load = (
        VehicleBody4Wheel.FZ_FL,
        VehicleBody4Wheel.FZ_FR,
        VehicleBody4Wheel.FZ_RL,
        VehicleBody4Wheel.FZ_RR,
    )

    for i, (tire, wheel) in enumerate(zip(tires, wheels)):
        front = i < 2
        sys.connect(no_drive if front else drive, 0, wheel, 0)
        sys.connect(brake_f if front else brake_r, 0, wheel, 1)
        sys.connect(tire, FialaTire.FX, wheel, 2)

        sys.connect(wheel, Wheel.OMEGA, tire, 0)
        sys.connect(body, hub_speed[i], tire, 1)
        sys.connect(body, axle_lateral[i], tire, 2)
        sys.connect(body, corner_load[i], tire, 3)
        if front:
            sys.connect(steering, 0, tire, 4)

        sys.connect(tire, FialaTire.FX, body, 2 * i)
        sys.connect(tire, FialaTire.FY, body, 2 * i + 1)

    sys.connect(steering, 0, body, VehicleBody4Wheel.DELTA)

    return FourWheelAssembly(
        system=sys,
        body=body,
        tires=tires,
        wheels=wheels,
        driver=driver,
        steering=steering,
        speed_reference=reference,
    )
