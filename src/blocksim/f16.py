"""
Nonlinear 6-DOF model of the F-16 fighter aircraft.

Formulation and data follow the standard open F-16 model documented in
Stevens & Lewis, "Aircraft Control and Simulation", and NASA TP-1538
(Nguyen et al., 1979, "Simulator Study of Stall/Post-Stall Characteristics
of a Fighter Airplane with Relaxed Longitudinal Static Stability"), which is
the basis of the widely mirrored `nlplant.c` / AeroBench simulations.

State (13), the classic wind-frame form, IMPERIAL units:
    0  vt     true airspeed              ft/s
    1  alpha  angle of attack            rad
    2  beta   sideslip angle             rad
    3  phi    roll (Euler)               rad
    4  theta  pitch (Euler)              rad
    5  psi    yaw (Euler)                rad
    6  P      body roll rate             rad/s
    7  Q      body pitch rate            rad/s
    8  R      body yaw rate              rad/s
    9  pn     north position             ft
    10 pe     east position              ft
    11 h      altitude                   ft
    12 pow    engine power state         percent (0..100)

Inputs (4):
    0  throttle   0..1
    1  elevator   deg   (symmetric stabilator)
    2  aileron    deg
    3  rudder     deg

Outputs: the 13 states, in order.

WHAT IS EXACT vs REPRESENTATIVE
    * Equations of motion (body-axis force / wind-frame conversion, Euler
      kinematics, full rotational dynamics with the Ixz product of inertia
      and the engine gyroscopic term), geometry, mass and inertias, and the
      engine power-lag are the standard F-16 values from the references.
    * The AERODYNAMIC COEFFICIENTS here are a compact, physically-consistent
      representation (lift/drag polar + stability & control derivatives)
      configured to F-16 magnitudes -- enough for trim, the flight modes and
      handling-quality studies. For certification-grade fidelity, override
      `aero_coefficients()` with the exact Nguyen TP-1538 lookup tables or
      the Morelli (1998) polynomial model; the rest of the block is unchanged.
"""

import numpy as np

from .core import Block

__all__ = ["F16", "atmosphere_imperial"]

# ---- constants --------------------------------------------------------------
G = 32.17  # ft/s^2
RAD = np.pi / 180.0

# F-16 geometry / mass (Stevens & Lewis)
S_REF = 300.0  # wing area, ft^2
B_REF = 30.0  # span, ft
CBAR = 11.32  # mean aero chord, ft
WEIGHT = 20500.0  # lb
MASS = WEIGHT / G  # slug
IXX, IYY, IZZ, IXZ = 9496.0, 55814.0, 63100.0, 982.0  # slug ft^2
HENG = 160.0  # engine angular momentum, slug ft^2 / s
XCG_REF = 0.35  # reference c.g. (fraction of cbar)
XCG = 0.35  # actual c.g. (== ref -> no moment shift by default)


def atmosphere_imperial(vt, h):
    """The atmosphere fit the F-16 references use. Returns (mach, qbar,
    rho) for airspeed `vt` [ft/s] and altitude `h` [ft].

    Deliberately NOT `blocksim.atmosphere`. This is the curve Stevens &
    Lewis publish alongside the model -- temperature frozen at 390 R
    above 35,000 ft, density from a single power law -- and matching
    their trim points is what this model is for. The two agree to 0.2%
    up to the tropopause and part company by 9% at 15 km; use
    `atmosphere.standard_atmosphere_imperial` for anything that is not
    reproducing this reference.
    """
    tfac = 1.0 - 0.703e-5 * h
    temp = 519.0 * tfac
    if h >= 35000.0:
        temp = 390.0
    rho = 0.002377 * tfac**4.14
    a = np.sqrt(1.4 * 1716.3 * temp)  # speed of sound, ft/s
    mach = vt / a
    qbar = 0.5 * rho * vt * vt  # dynamic pressure, lb/ft^2
    return mach, qbar, rho


# ---- engine model (Stevens & Lewis) -----------------------------------------
def tgear(thtl):
    """Throttle gearing: commanded power (percent) from throttle 0..1."""
    return 64.94 * thtl if thtl <= 0.77 else 217.38 * thtl - 117.38


def _rtau(dp):
    if dp <= 25.0:
        return 1.0
    if dp >= 50.0:
        return 0.1
    return 1.9 - 0.036 * dp


def pdot(p3, p1):
    """Engine power-state lag: d(pow)/dt from actual p3 and commanded p1."""
    if p1 >= 50.0:
        if p3 >= 50.0:
            p2, tau_inv = p1, 5.0
        else:
            p2, tau_inv = 60.0, _rtau(60.0 - p3)
    else:
        if p3 >= 50.0:
            p2, tau_inv = 40.0, 5.0
        else:
            p2, tau_inv = p1, _rtau(p1 - p3)
    return tau_inv * (p2 - p3)


def thrust(pow_pct, h, rho):
    """Installed thrust [lb] from power state, altitude and density. A
    representative F100-class lapse model (sea-level mil ~ 12000 lb, max
    afterburner ~ 25000 lb, idle ~ 1000 lb), blended by the power state."""
    sigma = rho / 0.002377  # density ratio
    lapse = sigma**0.7
    t_idle = 1000.0 * lapse
    t_mil = 12000.0 * lapse
    t_max = 25000.0 * lapse
    if pow_pct < 50.0:
        return t_idle + (t_mil - t_idle) * pow_pct / 50.0
    return t_mil + (t_max - t_mil) * (pow_pct - 50.0) / 50.0


class F16(Block):
    """Nonlinear 6-DOF F-16. See the module docstring for state/input layout
    and the fidelity note. Construct with a nominal state or trim it with
    trim_level()."""

    #: representative F-16 aerodynamic derivatives (per radian unless noted)
    CL0, CLA, CLDE = 0.1, 4.5, 0.4  # lift: bias, alpha, elevator
    ALPHA_STALL = 0.45  # rad (~26 deg)
    CD0, KDRAG = 0.020, 0.10  # drag polar CD = CD0 + K CL^2
    CM0, CMA, CMDE, CMQ = 0.0, -0.30, -0.70, -6.0  # pitch
    CYB, CYDR = -0.90, 0.25  # side force
    CLB, CLP, CLR, CLDA, CLDR = -0.12, -0.35, 0.10, 0.12, 0.02  # roll
    CNB, CNP, CNR, CNDA, CNDR = 0.16, -0.02, -0.40, 0.00, -0.10  # yaw

    def __init__(self, x0=None, name=None):
        super().__init__(
            num_inputs=4,
            num_outputs=13,
            num_states=13,
            name=name or "F16",
            inputs=[
                ("throttle", None),
                ("elevator", "deg"),
                ("aileron", "deg"),
                ("rudder", "deg"),
            ],
            outputs=[
                ("vt", "ft/s"),
                ("alpha", "rad"),
                ("beta", "rad"),
                ("phi", "rad"),
                ("theta", "rad"),
                ("psi", "rad"),
                ("P", "rad/s"),
                ("Q", "rad/s"),
                ("R", "rad/s"),
                ("pn", "ft"),
                ("pe", "ft"),
                ("h", "ft"),
                ("pow", "%"),
            ],
            states=[
                ("vt", "ft/s"),
                ("alpha", "rad"),
                ("beta", "rad"),
                ("phi", "rad"),
                ("theta", "rad"),
                ("psi", "rad"),
                ("P", "rad/s"),
                ("Q", "rad/s"),
                ("R", "rad/s"),
                ("pn", "ft"),
                ("pe", "ft"),
                ("h", "ft"),
                ("pow", "%"),
            ],
        )
        self.x0 = (
            np.array(
                [
                    500.0,
                    0.05,
                    0.0,
                    0.0,
                    0.05,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    10000.0,
                    50.0,
                ]
            )
            if x0 is None
            else np.asarray(x0, float).copy()
        )

    # ---- aerodynamics (override this to drop in exact tables) --------------
    def aero_coefficients(self, alpha, beta, de, da, dr, P, Q, R, vt):
        """Return the six body-axis aerodynamic coefficients
        (Cx, Cy, Cz, Cl, Cm, Cn). Controls de/da/dr are in RADIANS."""
        # lift with a soft stall, and a quadratic drag polar
        cl_lin = self.CL0 + self.CLA * alpha + self.CLDE * de
        # smooth roll-off past the stall angle
        stall = 1.0 / (1.0 + (alpha / self.ALPHA_STALL) ** 4)
        CL = cl_lin * (0.5 + 0.5 * stall) if alpha > 0 else cl_lin
        CD = self.CD0 + self.KDRAG * CL * CL

        ca, sa = np.cos(alpha), np.sin(alpha)
        Cx = -CD * ca + CL * sa  # body axial (forward +)
        Cz = -CD * sa - CL * ca  # body normal (down +)

        b2v = B_REF / (2.0 * vt)
        c2v = CBAR / (2.0 * vt)
        Cm = self.CM0 + self.CMA * alpha + self.CMDE * de + c2v * self.CMQ * Q
        Cy = self.CYB * beta + self.CYDR * dr
        Cl = (
            self.CLB * beta
            + self.CLDA * da
            + self.CLDR * dr
            + b2v * (self.CLP * P + self.CLR * R)
        )
        Cn = (
            self.CNB * beta
            + self.CNDA * da
            + self.CNDR * dr
            + b2v * (self.CNP * P + self.CNR * R)
        )
        return Cx, Cy, Cz, Cl, Cm, Cn

    # ---- equations of motion ------------------------------------------------
    def derivative(self, t, x, u):
        vt, alpha, beta, phi, theta, psi, P, Q, R, pn, pe, h, powr = x
        thtl = float(u[0])
        de, da, dr = float(u[1]) * RAD, float(u[2]) * RAD, float(u[3]) * RAD

        # atmosphere & engine
        mach, qbar, rho = atmosphere_imperial(vt, h)
        T = self.engine_thrust(powr, h, mach, rho)

        # aerodynamic coefficients and forces/moments
        Cx, Cy, Cz, Cl, Cm, Cn = self.aero_coefficients(
            alpha, beta, de, da, dr, P, Q, R, vt
        )
        qS = qbar * S_REF
        # c.g. shift correction (0 by default)
        Cm = Cm + Cz * (XCG_REF - XCG)
        Cn = Cn - Cy * (XCG_REF - XCG) * CBAR / B_REF

        Fx = qS * Cx + T
        Fy = qS * Cy
        Fz = qS * Cz
        Lm, Mm, Nm = qS * B_REF * Cl, qS * CBAR * Cm, qS * B_REF * Cn

        # body velocities
        ca, sa = np.cos(alpha), np.sin(alpha)
        cb, sb = np.cos(beta), np.sin(beta)
        vu, vv, vw = vt * ca * cb, vt * sb, vt * sa * cb

        # gravity in body axes
        sphi, cphi = np.sin(phi), np.cos(phi)
        sth, cth = np.sin(theta), np.cos(theta)
        gx, gy, gz = -G * sth, G * cth * sphi, G * cth * cphi

        # body accelerations
        udot = R * vv - Q * vw + gx + Fx / MASS
        vdot = P * vw - R * vu + gy + Fy / MASS
        wdot = Q * vu - P * vv + gz + Fz / MASS

        # wind-frame state derivatives
        vt_dot = (vu * udot + vv * vdot + vw * wdot) / vt
        alpha_dot = (vu * wdot - vw * udot) / (vu * vu + vw * vw)
        beta_dot = (vdot * vt - vv * vt_dot) / (vt * vt * cb)

        # Euler kinematics
        phi_dot = P + sth / cth * (Q * sphi + R * cphi)
        theta_dot = Q * cphi - R * sphi
        psi_dot = (Q * sphi + R * cphi) / cth

        # rotational dynamics: I w' + w x (I w + h_eng) = M
        I_mat = np.array([[IXX, 0.0, -IXZ], [0.0, IYY, 0.0], [-IXZ, 0.0, IZZ]])
        omega = np.array([P, Q, R])
        h_eng = np.array([HENG, 0.0, 0.0])
        Mvec = np.array([Lm, Mm, Nm])
        omega_dot = np.linalg.solve(
            I_mat, Mvec - np.cross(omega, I_mat @ omega + h_eng)
        )
        P_dot, Q_dot, R_dot = omega_dot

        # navigation (body -> NED)
        cpsi, spsi = np.cos(psi), np.sin(psi)
        pn_dot = (
            vu * (cth * cpsi)
            + vv * (sphi * sth * cpsi - cphi * spsi)
            + vw * (cphi * sth * cpsi + sphi * spsi)
        )
        pe_dot = (
            vu * (cth * spsi)
            + vv * (sphi * sth * spsi + cphi * cpsi)
            + vw * (cphi * sth * spsi - sphi * cpsi)
        )
        h_dot = vu * sth - vv * sphi * cth - vw * cphi * cth

        # engine power state
        pow_dot = pdot(powr, tgear(thtl))

        return np.array(
            [
                vt_dot,
                alpha_dot,
                beta_dot,
                phi_dot,
                theta_dot,
                psi_dot,
                P_dot,
                Q_dot,
                R_dot,
                pn_dot,
                pe_dot,
                h_dot,
                pow_dot,
            ]
        )

    def engine_thrust(self, powr, h, mach, rho):
        """Installed thrust [lb]. Base model: the representative F100-class
        lapse. Overridden by F16Hifi with the Nguyen thrust tables."""
        return thrust(powr, h, rho)

    def output(self, t, x):
        return x

    # ---- numerical linearization -------------------------------------------
    def linearize(self, x0, u0, eps=1e-6):
        """Numerically linearize the bare-airframe dynamics about (x0, u0) by
        central differences: returns (A, B) with A = df/dx (13x13) and
        B = df/du (13x4), f = derivative(). Per-variable scaled steps."""
        x0 = np.asarray(x0, float)
        u0 = np.asarray(u0, float)
        n, m = x0.size, u0.size
        A = np.zeros((n, n))
        B = np.zeros((n, m))
        for i in range(n):
            h = eps * max(1.0, abs(x0[i]))
            xp = x0.copy()
            xp[i] += h
            xm = x0.copy()
            xm[i] -= h
            A[:, i] = (self.derivative(0.0, xp, u0) - self.derivative(0.0, xm, u0)) / (
                2.0 * h
            )
        for j in range(m):
            h = eps * max(1.0, abs(u0[j]))
            up = u0.copy()
            up[j] += h
            um = u0.copy()
            um[j] -= h
            B[:, j] = (self.derivative(0.0, x0, up) - self.derivative(0.0, x0, um)) / (
                2.0 * h
            )
        return A, B

    # ---- straight-and-level trim -------------------------------------------
    def trim_level(self, vt, h):
        """Solve for the wings-level, constant-altitude trim at (vt, h):
        returns (x_trim (13,), controls (throttle, elevator_deg, 0, 0)).

        Wings level with flight-path angle 0 means theta = alpha, and the
        trim conditions are vt_dot = alpha_dot = Q_dot = 0, solved for
        (alpha, elevator, throttle)."""
        from scipy.optimize import least_squares

        def residual(z):
            alpha, el_deg, thtl = z
            powr = tgear(thtl)
            x = np.array(
                [vt, alpha, 0.0, 0.0, alpha, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, h, powr]
            )
            dx = self.derivative(0.0, x, [thtl, el_deg, 0.0, 0.0])
            return [dx[0], dx[1], dx[7]]  # vt_dot, alpha_dot, Q_dot

        sol = least_squares(
            residual,
            [0.05, -2.0, 0.3],
            bounds=([-0.2, -25.0, 0.0], [0.5, 25.0, 1.0]),
            xtol=1e-12,
            ftol=1e-12,
        )
        alpha, el_deg, thtl = sol.x
        powr = tgear(thtl)
        x = np.array(
            [vt, alpha, 0.0, 0.0, alpha, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, h, powr]
        )
        return x, np.array([thtl, el_deg, 0.0, 0.0])
