"""
Gas thermodynamic properties for air-breathing propulsion cycles.

This module is the property layer the propulsion component library sits on
top of. It is deliberately free of `Block`: nothing here participates in a
block diagram, so a cycle model can call these functions from inside
`output()` without any simulation machinery in the way.

Two ideas from the gas-turbine performance literature shape the API.

**Total vs static.** Component-level cycle equations are written almost
entirely in total (stagnation) quantities, which lets you ignore flow areas
and velocities. A few components -- mixers, nozzles, anything that needs a
momentum balance -- do need the static state, so both are first-class here:
`TotalState` and `StaticState`, with `static_from_*` functions that resolve
one from the other.

**Fully rigorous, not constant-gamma.** The textbook relations

    Tt / Ts = (pt / ps) ** ((g - 1) / g)

assume a constant isentropic exponent, which is not true across the
temperature range inside an engine (roughly 220 K at the inlet to 1900 K at
turbine entry -- gamma falls from 1.40 to about 1.30 over that span). We use
the entropy function instead,

    phi(T) = integral of (cp / R) dT / T                                 (1)

whose defining property is that an isentropic process satisfies

    phi(T2) - phi(T1) = ln(p2 / p1)                                      (2)

exactly, for any cp(T). Every pressure-temperature relation in this module
goes through (2), so pressure ratios and isentropic work are correct over
the full range rather than only near the temperature the gamma was picked
at. See Kurzke (2007) and Sielemann et al., "The Jet Propulsion Library",
Modelica 2017, section 2.2, which this module's structure follows.

The price is that some conversions become implicit -- the Mach-number form
of (1) cannot be inverted in closed form -- so they are solved with
`brentq` on a bracket derived from the physics. Those solves are cheap
(tens of microseconds) but they are not free, which is why `PerfectGas` is
provided as a constant-cp model with analytic inverses: useful for unit
tests, for sanity-checking a cycle, and for the cold end of a rig where the
rigorous treatment buys nothing.
"""

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

__all__ = [
    "DRY_AIR",
    "FlowRegime",
    "GasModel",
    "P_REF",
    "PerfectGas",
    "StaticState",
    "T_REF",
    "TotalState",
    "WalshFletcherGas",
    "corrected_flow",
    "corrected_speed",
    "delta_ratio",
    "isentropic_total",
    "static_from_area",
    "static_from_mach",
    "static_from_ps",
    "theta_ratio",
    "total_from_pT",
    "total_from_ph",
    "total_from_static_mach",
]

# Standard-day reference conditions, used for corrected flow and speed.
#: Reference temperature in K.
T_REF = 288.15  # K
#: Reference pressure in Pa.
P_REF = 101325.0  # Pa

R_UNIVERSAL = 8314.46  # J / (kmol K)
M_AIR = 28.965  # kg / kmol
R_AIR = R_UNIVERSAL / M_AIR  # 287.05 J / (kg K)

# Sensitivity of the specific gas constant to fuel-air ratio. Burning
# kerosene (taken as C12H23) shifts the mean molar mass of the mixture only
# slightly: at the stoichiometric FAR of 0.0676 the products are
# 12 CO2 + 11.5 H2O + 66.76 N2, a mean 28.86 kg/kmol against air's 28.965,
# so R rises from 287.05 to 288.11. That is linear enough over the range an
# engine actually sees (FAR < 0.07) to carry as a single slope.
DR_DFAR = (R_UNIVERSAL / 28.86 - R_AIR) / 0.0676  # ~15.7 J / (kg K) per FAR


class FlowRegime(Enum):
    """Which branch to take when a static state has two solutions.

    Resolving a static state from a flow area is quadratic in disguise: the
    same mass flow through the same area is achieved by one subsonic and one
    supersonic state (they coincide at the sonic point). Nothing in the
    thermodynamics picks between them, so the caller must -- a convergent
    nozzle running unchoked is SUBSONIC, the divergent section of a
    con-di nozzle is SUPERSONIC.
    """

    SUBSONIC = "subsonic"
    SONIC = "sonic"
    SUPERSONIC = "supersonic"


# ==============================================================================
# gas models
# ==============================================================================
class GasModel:
    """Caloric properties of a gas as a function of temperature and FAR.

    Subclasses supply `cp`, `h` and `phi`; everything else on this class is
    derived from them. `far` is the fuel-air ratio by mass of the *local*
    stream (0 for dry air), which is how composition is tracked through a
    cycle -- a full mass-fraction vector buys nothing when the only reaction
    of interest is kerosene combustion.

    Temperatures are K, pressures Pa, enthalpies J/kg, cp J/(kg K). `phi` is
    dimensionless, so equation (2) in the module docstring reads
    `phi(T2) - phi(T1) == log(p2 / p1)` with no gas constant in sight.
    """

    #: valid temperature range of the correlation, K
    T_min = 200.0
    T_max = 2200.0

    def R(self, far=0.0):
        """Specific gas constant, J/(kg K)."""
        return R_AIR + DR_DFAR * far

    def cp(self, T, far=0.0):
        raise NotImplementedError

    def h(self, T, far=0.0):
        """Specific enthalpy on the model's own datum, J/kg.

        Only differences of `h` are ever physically meaningful, and every
        use in this module and in the component library is a difference, so
        the datum is unspecified on purpose -- but it must be the *same*
        datum across a mixing junction, which it is.
        """
        raise NotImplementedError

    def phi(self, T, far=0.0):
        """Entropy function of equation (1), dimensionless."""
        raise NotImplementedError

    # -- derived -------------------------------------------------------------
    def cv(self, T, far=0.0):
        return self.cp(T, far) - self.R(far)

    def gamma(self, T, far=0.0):
        """Ratio of specific heats. Falls from ~1.40 at 288 K to ~1.30 at
        1600 K for air, which is exactly why this module does not treat it
        as a constant."""
        cp = self.cp(T, far)
        return cp / (cp - self.R(far))

    def sound_speed(self, T, far=0.0):
        """Speed of sound at the *static* temperature T, m/s."""
        return math.sqrt(self.gamma(T, far) * self.R(far) * T)

    def T_from_h(self, h, far=0.0, extend=False):
        """Invert `h`. Monotone (cp > 0), so a plain bracketed solve.

        `extend` continues the inverse linearly beyond the correlation's
        fitted range using the boundary cp, instead of raising. That matters
        inside a solver: a Newton step that momentarily overshoots into a
        3000 K burner outlet must get a finite, monotone answer it can step
        back from, where an exception would end the whole solve. The
        extension is an extrapolation and is only as good as that -- but a
        converged answer that never leaves the range is unaffected by it.
        """
        if extend:
            h_lo, h_hi = float(self.h(self.T_min, far)), float(self.h(self.T_max, far))
            if h < h_lo:
                return self.T_min - (h_lo - h) / float(self.cp(self.T_min, far))
            if h > h_hi:
                return self.T_max + (h - h_hi) / float(self.cp(self.T_max, far))
        return self._invert(lambda T: self.h(T, far) - h)

    def T_from_phi(self, phi, far=0.0, extend=False):
        """Invert `phi`. Monotone (cp / T > 0). See `T_from_h` for `extend`."""
        if extend:
            p_lo = float(self.phi(self.T_min, far))
            p_hi = float(self.phi(self.T_max, far))
            if phi < p_lo:
                slope = float(self.cp(self.T_min, far)) / (self.R(far) * self.T_min)
                return self.T_min - (p_lo - phi) / slope
            if phi > p_hi:
                slope = float(self.cp(self.T_max, far)) / (self.R(far) * self.T_max)
                return self.T_max + (phi - p_hi) / slope
        return self._invert(lambda T: self.phi(T, far) - phi)

    def _invert(self, residual):
        from scipy.optimize import brentq

        lo, hi = self.T_min, self.T_max
        f_lo, f_hi = residual(lo), residual(hi)
        if f_lo > 0.0 or f_hi < 0.0:
            raise ValueError(
                f"value out of the gas model's range [{self.T_min:g}, {self.T_max:g}] K"
            )
        return brentq(residual, lo, hi, xtol=1e-10, rtol=1e-12)


class PerfectGas(GasModel):
    """Constant-cp gas: analytic, exact, and wrong above ~500 K.

    Kept because it makes the whole property layer analytically invertible,
    which is what you want when unit-testing a component model -- any error
    is then the component's, not the property solve's. With the defaults it
    is standard cold air (cp = 1004.5, gamma = 1.4).
    """

    # a perfect gas is not a correlation fitted over a range -- it is valid
    # wherever the caller cares to evaluate it, so it must not inherit the
    # polynomial model's 200-2200 K limits, which would otherwise reject
    # perfectly ordinary supersonic static states
    T_min = 1.0
    T_max = 1.0e5

    def __init__(self, cp=1004.5, R=R_AIR, T_datum=T_REF):
        self._cp = float(cp)
        self._R = float(R)
        self.T_datum = float(T_datum)

    def R(self, far=0.0):
        return self._R

    def cp(self, T, far=0.0):
        return self._cp * np.ones_like(np.asarray(T, dtype=float))

    def h(self, T, far=0.0):
        return self._cp * (np.asarray(T, dtype=float) - self.T_datum)

    def phi(self, T, far=0.0):
        return (self._cp / self._R) * np.log(np.asarray(T, dtype=float) / self.T_datum)

    # analytic inverses -- no root find
    def T_from_h(self, h, far=0.0, extend=False):
        return self.T_datum + h / self._cp

    def T_from_phi(self, phi, far=0.0, extend=False):
        return self.T_datum * math.exp(phi * self._R / self._cp)


class WalshFletcherGas(GasModel):
    """Polynomial cp(T, FAR) for air and kerosene combustion products.

    The coefficient sets are the ones tabulated by Walsh & Fletcher, *Gas
    Turbine Performance* (2nd ed.), which are the de-facto standard for
    cycle work and are what the Modelica Jet Propulsion Library uses as its
    first property implementation. cp is a polynomial in `Tz = T / 1000`;
    the enthalpy and entropy functions are its analytic integrals, so `h`,
    `phi` and `cp` are consistent by construction rather than by separate
    fits agreeing to within a fit error.

    Dissociation is not modelled, so results drift above roughly 2000 K --
    acceptable for the compressor and the turbine, optimistic for the
    primary zone of a burner, which is why burner models work on an energy
    balance with a combustion efficiency rather than on flame temperature.
    """

    T_min = 200.0
    T_max = 2200.0

    # dry air, cp in kJ/(kg K) with Tz = T / 1000
    A = (
        0.992313,
        0.236688,
        -1.852148,
        6.083152,
        -8.893933,
        7.097112,
        -3.234725,
        0.794571,
        -0.081873,
    )
    A_H = 0.422178  # enthalpy integration constant, MJ/kg
    A_S = 0.001053  # entropy integration constant

    # excess of the combustion products over dry air, same units, applied
    # with the mass-fraction weight far / (1 + far)
    B = (
        -0.718874,
        8.747481,
        -15.863157,
        17.254096,
        -10.233795,
        3.081778,
        -0.361112,
        -0.003919,
    )
    B_H = 0.055593  # MJ/kg
    B_S = -0.0016079

    def _far_weight(self, far):
        # the polynomials are per unit mass of the mixture, so the products'
        # contribution enters weighted by their mass fraction, not by FAR
        return far / (1.0 + far)

    def cp(self, T, far=0.0):
        Tz = np.asarray(T, dtype=float) / 1000.0
        c = _poly(self.A, Tz)
        if np.any(np.asarray(far) != 0.0):
            c = c + self._far_weight(far) * _poly(self.B, Tz)
        return 1000.0 * c  # kJ/(kg K) -> J/(kg K)

    def h(self, T, far=0.0):
        Tz = np.asarray(T, dtype=float) / 1000.0
        e = _poly_integral(self.A, Tz) + self.A_H
        if np.any(np.asarray(far) != 0.0):
            e = e + self._far_weight(far) * (_poly_integral(self.B, Tz) + self.B_H)
        return 1.0e6 * e  # MJ/kg -> J/kg

    def phi(self, T, far=0.0):
        # integral of (cp / R) dT / T; with cp a polynomial in Tz the
        # integral of cp dT / T is the same polynomial integrated in
        # d(ln Tz), i.e. a log term for the constant coefficient and
        # A_i * Tz**i / i for the rest
        Tz = np.asarray(T, dtype=float) / 1000.0
        s = _poly_log_integral(self.A, Tz) + self.A_S
        if np.any(np.asarray(far) != 0.0):
            s = s + self._far_weight(far) * (_poly_log_integral(self.B, Tz) + self.B_S)
        return 1000.0 * s / self.R(far)  # kJ/(kg K) -> J/(kg K), then / R


def _poly(coeffs, Tz):
    """sum(c_i * Tz**i), Horner from the top."""
    acc = 0.0
    for c in reversed(coeffs):
        acc = acc * Tz + c
    return acc


def _poly_integral(coeffs, Tz):
    """Antiderivative in Tz: sum(c_i * Tz**(i+1) / (i+1))."""
    acc = 0.0
    for i, c in reversed(list(enumerate(coeffs))):
        acc = acc * Tz + c / (i + 1)
    return acc * Tz


def _poly_log_integral(coeffs, Tz):
    """Antiderivative of the polynomial against d(ln Tz):

    integral of (sum c_i Tz**i) dTz / Tz
        = c_0 ln(Tz) + sum_{i>=1} c_i Tz**i / i
    """
    acc = 0.0
    for i, c in reversed(list(enumerate(coeffs[1:], start=1))):
        acc = acc * Tz + c / i
    return coeffs[0] * np.log(Tz) + acc * Tz


#: default working fluid -- share one instance, the models are stateless
#: Default dry-air Walsh-Fletcher gas model.
DRY_AIR = WalshFletcherGas()


# ==============================================================================
# thermodynamic states
# ==============================================================================
@dataclass(frozen=True)
class TotalState:
    """Stagnation state of a stream: what a flow station carries.

    `w` (mass flow) rides along because every component equation that uses
    a total state also uses the flow, and keeping them together is what
    makes a station a single wire in a block diagram rather than four.
    """

    pt: float  # total pressure, Pa
    Tt: float  # total temperature, K
    ht: float  # total specific enthalpy, J/kg
    far: float = 0.0  # fuel-air ratio by mass
    w: float = 0.0  # mass flow rate, kg/s

    def as_array(self):
        """(w, Tt, pt, far) -- the flow-station wire order."""
        return np.array([self.w, self.Tt, self.pt, self.far], dtype=float)


@dataclass(frozen=True)
class StaticState:
    """The six static quantities, resolved together.

    Any two of (w, area, ps, Ts, mach, v) plus a `TotalState` determine the
    other four; the `static_from_*` functions each take a different pair.
    """

    ps: float  # static pressure, Pa
    Ts: float  # static temperature, K
    hs: float  # static specific enthalpy, J/kg
    rho: float  # density, kg/m^3
    v: float  # flow velocity, m/s
    mach: float
    area: float  # flow area, m^2
    w: float  # mass flow rate, kg/s


def total_from_pT(pt, Tt, far=0.0, w=0.0, gas=DRY_AIR):
    """Total state from total pressure and total temperature."""
    return TotalState(
        pt=float(pt), Tt=float(Tt), ht=float(gas.h(Tt, far)), far=float(far), w=float(w)
    )


def total_from_ph(pt, ht, far=0.0, w=0.0, gas=DRY_AIR, extend=False):
    """Total state from total pressure and total enthalpy.

    This is the one a component uses downstream of work or heat addition,
    where the enthalpy is what the energy balance produced and the
    temperature has to be backed out of it.
    """
    Tt = gas.T_from_h(ht, far, extend=extend)
    return TotalState(
        pt=float(pt), Tt=float(Tt), ht=float(ht), far=float(far), w=float(w)
    )


def total_from_static_mach(ps, Ts, mach, far=0.0, w=0.0, gas=DRY_AIR):
    """Total state from the STATIC state and a Mach number -- the reverse of
    `static_from_mach`, and the one a free-stream condition needs.

    This direction is explicit where the other is implicit: the velocity
    follows straight from the static sound speed, so the total enthalpy is
    known without iterating, and only the enthalpy inversion remains.
    """
    mach = float(mach)
    if mach < 0.0:
        raise ValueError("mach must be >= 0")
    hs = float(gas.h(Ts, far))
    v = mach * gas.sound_speed(Ts, far)
    ht = hs + 0.5 * v * v
    Tt = gas.T_from_h(ht, far)
    pt = float(ps) * math.exp(float(gas.phi(Tt, far) - gas.phi(Ts, far)))
    return TotalState(pt=pt, Tt=float(Tt), ht=ht, far=float(far), w=float(w))


# ==============================================================================
# total -> static
# ==============================================================================
def static_from_mach(total, mach, w=None, gas=DRY_AIR):
    """Static state at a given Mach number (paper eq. 5 and 6).

    Solves the implicit relation

        M = sqrt(2 (ht - hs(Ts))) / sqrt(gamma(Ts) R Ts)                 (3)

    for the static temperature -- implicit because both the enthalpy
    difference and the sound speed depend on the answer -- then takes the
    static pressure from the entropy function,

        ps = pt * exp(phi(Ts) - phi(Tt))                                 (4)

    which is equation (2) rearranged, and is exact for a temperature-varying
    cp where the usual (1 + (g-1)/2 M^2) ** (g/(g-1)) is not.
    """
    from scipy.optimize import brentq

    mach = float(mach)
    if mach < 0.0:
        raise ValueError("mach must be >= 0")
    w = total.w if w is None else float(w)
    far = total.far

    if mach == 0.0:
        Ts = total.Tt
    else:

        def residual(Ts):
            # (3) cleared of square roots: positive below the solution,
            # negative above it, and equal to -M^2 g R Tt at Ts = Tt
            return 2.0 * (total.ht - gas.h(Ts, far)) - (
                mach**2 * gas.gamma(Ts, far) * gas.R(far) * Ts
            )

        # The residual is monotone decreasing in Ts -- dropping Ts raises the
        # enthalpy difference and lowers the sound speed, both of which push
        # it up -- so it is largest at the model's floor and negative at Tt.
        # Try the constant-gamma estimate first to keep brentq's interval
        # tight, and fall back to the floor, which brackets whenever any
        # solution exists at all.
        g0 = gas.gamma(total.Tt, far)
        hi = total.Tt
        lo = min(max(total.Tt / (1.0 + 0.5 * (g0 - 1.0) * mach**2), gas.T_min), hi)
        if residual(lo) <= 0.0:
            lo = gas.T_min
        if residual(lo) <= 0.0:
            raise ValueError(
                f"M = {mach:g} from Tt = {total.Tt:g} K drives the static "
                f"temperature below the gas model's floor of {gas.T_min:g} K"
            )
        Ts = brentq(residual, lo, hi, xtol=1e-10, rtol=1e-12)

    return _assemble_static(total, Ts, w, gas)


def static_from_ps(total, ps, w=None, gas=DRY_AIR):
    """Static state at a given static pressure.

    The cheapest of the three: (4) inverts directly for `Ts` through the
    entropy function, with no nested velocity relation. This is the one a
    nozzle uses when it is unchoked and expanding to a known ambient.
    """
    ps = float(ps)
    if ps <= 0.0:
        raise ValueError("ps must be > 0")
    if ps > total.pt:
        raise ValueError(
            f"static pressure {ps:g} Pa exceeds total pressure "
            f"{total.pt:g} Pa (that is a negative dynamic head)"
        )
    w = total.w if w is None else float(w)
    Ts = gas.T_from_phi(
        gas.phi(total.Tt, total.far) + math.log(ps / total.pt), total.far
    )
    return _assemble_static(total, Ts, w, gas)


def static_from_area(total, area, w=None, gas=DRY_AIR, regime=FlowRegime.SUBSONIC):
    """Static state for a given flow area -- the two-root case.

    Mass flux rho*v rises as the flow accelerates, peaks at M = 1, then
    falls, so a given `w / area` is met at two static temperatures. We
    locate the sonic point first and then solve on whichever side `regime`
    asks for, which both picks the branch and gives `brentq` a bracket the
    root is guaranteed to be inside.

    Raises ValueError if the requested flow will not pass the area at all
    (`w / area` above the choked mass flux) -- a real and common modelling
    error, worth reporting as itself rather than as a solver failure.
    """
    from scipy.optimize import brentq

    area = float(area)
    if area <= 0.0:
        raise ValueError("area must be > 0")
    w = total.w if w is None else float(w)
    if w <= 0.0:
        raise ValueError("static state from an area needs a positive flow")

    target = w / area  # required mass flux, kg/(s m^2)
    sonic = static_from_mach(total, 1.0, w, gas)
    flux_max = sonic.rho * sonic.v
    if target > flux_max:
        raise ValueError(
            f"mass flux {target:.4g} kg/(s m^2) exceeds the choked value "
            f"{flux_max:.4g} at Tt = {total.Tt:g} K, pt = {total.pt:g} Pa: "
            f"{w:g} kg/s will not pass through {area:g} m^2"
        )

    if regime is FlowRegime.SONIC:
        return sonic

    def residual(Ts):
        st = _assemble_static(total, Ts, w, gas)
        return st.rho * st.v - target

    if regime is FlowRegime.SUBSONIC:
        # between the sonic point (flux at its maximum) and stagnation
        # (zero velocity, zero flux)
        lo, hi = sonic.Ts, total.Tt * (1.0 - 1e-12)
    else:
        lo, hi = gas.T_min, sonic.Ts
        if residual(lo) > 0.0:
            raise ValueError(
                "no supersonic solution inside the gas model's temperature "
                f"range for {w:g} kg/s through {area:g} m^2"
            )
    Ts = brentq(residual, lo, hi, xtol=1e-10, rtol=1e-12)
    return _assemble_static(total, Ts, w, gas)


def _assemble_static(total, Ts, w, gas):
    """The four remaining static quantities, once Ts is known."""
    far = total.far
    hs = float(gas.h(Ts, far))
    # negative only through round-off at Ts == Tt
    v = math.sqrt(max(2.0 * (total.ht - hs), 0.0))
    ps = total.pt * math.exp(float(gas.phi(Ts, far) - gas.phi(total.Tt, far)))
    rho = ps / (gas.R(far) * Ts)
    mach = v / gas.sound_speed(Ts, far)
    area = w / (rho * v) if (w > 0.0 and v > 0.0) else math.inf
    return StaticState(
        ps=ps, Ts=float(Ts), hs=hs, rho=rho, v=v, mach=mach, area=area, w=w
    )


# ==============================================================================
# isentropic processes
# ==============================================================================
def isentropic_total(total, pressure_ratio, gas=DRY_AIR, extend=False):
    """The ideal outlet total state after an isentropic pressure change.

    This is the workhorse behind every compressor and turbine: the ideal
    enthalpy change it returns is what the isentropic efficiency is defined
    against,

        compressor:  ht_out = ht_in + (ht_ideal - ht_in) / eta
        turbine:     ht_out = ht_in + (ht_ideal - ht_in) * eta

    Uses equation (2) directly, so it stays exact where the constant-gamma
    form drifts -- which for a modern core's pressure ratio of 45 is worth
    a percent or two of computed compressor work, and compounds through the
    cycle from there.
    """
    pressure_ratio = float(pressure_ratio)
    if pressure_ratio <= 0.0:
        raise ValueError("pressure_ratio must be > 0")
    Tt = gas.T_from_phi(
        gas.phi(total.Tt, total.far) + math.log(pressure_ratio),
        total.far,
        extend=extend,
    )
    return TotalState(
        pt=total.pt * pressure_ratio,
        Tt=float(Tt),
        ht=float(gas.h(Tt, total.far)),
        far=total.far,
        w=total.w,
    )


# ==============================================================================
# corrected (referred) quantities
# ==============================================================================
def theta_ratio(Tt):
    """Total temperature referred to the standard day, Tt / 288.15."""
    return Tt / T_REF


def delta_ratio(pt):
    """Total pressure referred to the standard day, pt / 101325."""
    return pt / P_REF


def corrected_flow(w, Tt, pt):
    """w * sqrt(theta) / delta, kg/s.

    Turbomachinery maps are tabulated against this rather than raw flow
    because it collapses every inlet condition onto one set of curves.
    """
    return w * math.sqrt(theta_ratio(Tt)) / delta_ratio(pt)


def corrected_speed(N, Tt):
    """N / sqrt(theta), in whatever units N is given in."""
    return N / math.sqrt(theta_ratio(Tt))
