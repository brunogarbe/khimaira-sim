"""
The standard atmosphere: one implementation, in both unit systems.

Three atmospheres had grown up in the library and they disagreed. The
two-layer fit in `aerospace` stopped at 20 km; the layered ISA inside
`propulsion.FlightCondition` ran to 47 km; and at 15 km they differed
by 9% in density -- enough that the answer depended on which module you
happened to import. This is the layered one, lifted out.

    T, p, rho, a = standard_atmosphere(altitude_m)

The 1976 US Standard Atmosphere as a stack of layers, each with a base
altitude, a base temperature and a lapse rate. Pressure integrates
hydrostatically through them: a linear-lapse layer gives a power law, an
isothermal one an exponential. That is the whole model, and carrying it
properly rather than fitting a curve through it is what makes it right
above the tropopause.

`dT` offsets the temperature column without touching the pressure
column, which is the standard convention for a hot or cold day: ISA+15
is a rating point, not a different atmosphere.

What this is *not*
------------------
`f16.atmosphere_imperial` stays where it is and is not routed through
here. It is the fit Stevens & Lewis publish with the F-16 model --
temperature frozen above 35,000 ft, density from a single power law --
and reproducing their numbers is the point of that model. Replacing its
atmosphere would make the F-16 more correct and less faithful, which is
the wrong trade for a reference implementation.

`astro.ExponentialAtmosphere` also stays: a single scale height above
200 km is a different model for a different job, and the ISA does not
reach there anyway.
"""

import numpy as np

__all__ = [
    "GAMMA_AIR",
    "P_SEA_LEVEL",
    "R_AIR",
    "T_SEA_LEVEL",
    "density_slug_ft3",
    "standard_atmosphere",
    "standard_atmosphere_imperial",
]

#: sea-level static pressure, Pa, and temperature, K
#: Reference sea-level pressure in Pa.
P_SEA_LEVEL = 101325.0
#: Reference sea-level temperature in K.
T_SEA_LEVEL = 288.15
#: specific gas constant for dry air, J/(kg K), and its ratio of heats
#: Specific gas constant of air in J/(kg K).
R_AIR = 287.05287
#: Ratio of specific heats for air (dimensionless).
GAMMA_AIR = 1.4

_G = 9.80665

#: (base altitude m, base temperature K, lapse rate K/m) per layer,
#: from the 1976 US Standard Atmosphere. The base temperatures are the
#: ones the lapse rates imply, so the column is continuous.
LAYERS = (
    (0.0, 288.15, -0.0065),  # troposphere
    (11000.0, 216.65, 0.0),  # tropopause
    (20000.0, 216.65, 0.001),  # lower stratosphere
    (32000.0, 228.65, 0.0028),  # upper stratosphere
    (47000.0, 270.65, 0.0),  # stratopause
)
#: the model is not carried past here
CEILING_M = 51000.0

FT_PER_M = 1.0 / 0.3048
SLUG_FT3_PER_KG_M3 = 1.0 / 515.378818393
PSF_PER_PA = 1.0 / 47.880259


def standard_atmosphere(altitude_m, dT=0.0):
    """(temperature K, pressure Pa, density kg/m^3, speed of sound m/s).

    `altitude_m` is **geopotential** altitude, which is the coordinate a
    layer table is written in: it is the one where gravity is constant,
    and that is what makes the power law within a layer exact rather
    than fitted. Geometric altitude is larger -- by 19 m at 11 km, 345 m
    at 47 km -- and passing it here instead moves every layer boundary
    and costs about 5% in density near the stratopause. Libraries that
    take geometric altitude, `ambiance` among them, convert internally
    and usually expose the converted value; `examples/atmosphere` checks
    this column against one of them and measures what the mix-up costs.

    `dT` shifts the temperature -- and through it the density and the
    speed of sound -- while the pressure column stays standard, which is
    what a "hot day" rating means.

    Below sea level and above `CEILING_M` the altitude is clamped: the
    model has nothing to say there, and extrapolating a lapse rate into
    the mesosphere would produce numbers rather than an answer.
    """
    altitude = float(np.clip(altitude_m, 0.0, CEILING_M))

    pressure = P_SEA_LEVEL
    temperature = T_SEA_LEVEL
    for index, (base, base_temperature, lapse) in enumerate(LAYERS):
        top = LAYERS[index + 1][0] if index + 1 < len(LAYERS) else CEILING_M
        height = min(altitude, top) - base
        if height > 0.0:
            if lapse == 0.0:
                pressure *= np.exp(-_G * height / (R_AIR * base_temperature))
            else:
                pressure *= (1.0 + lapse * height / base_temperature) ** (
                    -_G / (lapse * R_AIR)
                )
        if altitude <= top:
            temperature = base_temperature + lapse * max(height, 0.0)
            break

    temperature += dT
    density = pressure / (R_AIR * temperature)
    return (
        temperature,
        pressure,
        density,
        float(np.sqrt(GAMMA_AIR * R_AIR * temperature)),
    )


def standard_atmosphere_imperial(altitude_ft, dT=0.0):
    """The same column in (Rankine, psf, slug/ft^3, ft/s).

    `altitude_ft` is geopotential feet, for the same reason as above.

    For an aerodynamic deck written in imperial units -- which is most
    of them -- rather than making every caller carry its own conversions.
    """
    temperature, pressure, density, speed = standard_atmosphere(
        float(altitude_ft) / FT_PER_M, dT=dT
    )
    return (
        temperature * 1.8,
        pressure * PSF_PER_PA,
        density * SLUG_FT3_PER_KG_M3,
        speed * FT_PER_M,
    )


def density_slug_ft3(altitude_ft, dT=0.0):
    """Density alone, imperial -- the one an aero deck asks for most."""
    return standard_atmosphere_imperial(altitude_ft, dT=dT)[2]
