"""
Example -- the standard atmosphere, checked against someone else's
==================================================================

# THE MODEL
    `khimsim.atmosphere.standard_atmosphere` is the 1976 US Standard
    Atmosphere carried as a stack of layers: each has a base altitude, a
    base temperature and a lapse rate, and pressure integrates
    hydrostatically through them -- a power law where the lapse is
    non-zero, an exponential where it is not.

    `ambiance` is an independent implementation of the ICAO 1993
    standard atmosphere, which is the same column of air written down by
    different people. It is the reference here.

# WHY IT MATTERS
    Three atmospheres had grown up inside this library and they
    disagreed by 9% in density at 15 km, so the answer depended on which
    module you happened to import. They were consolidated into one --
    and a consolidation is only worth anything if the survivor is the
    correct one. Nothing inside this repository can establish that: the
    tests check the layer table against itself. This example is the
    first time the column is compared with an implementation that shares
    no code, no constants and no author with it.

# HOW IT IS SOLVED
    Evaluate both over 0 to 51 km and difference them. The subtlety, and
    the reason this example earns its place, is WHICH ALTITUDE each one
    takes.

    A layer table is written in GEOPOTENTIAL altitude -- the coordinate
    in which gravity is constant, which is what makes the power law
    exact. `ambiance` takes GEOMETRIC altitude and converts internally,
    exposing the converted value as `.H`. `standard_atmosphere` takes
    the geopotential altitude directly.

    They differ by 19 m at 11 km -- which sounds ignorable and is not,
    because it moves the tropopause.

# VERIFICATION
    * temperature must agree EXACTLY (both read the same layer table)
    * pressure and density must agree to a few parts per million, the
      residue of slightly different published constants
    * feeding geometric altitude where geopotential is meant must be
      shown to cost ~5% in density -- the same order as the discrepancy
      that caused the consolidation in the first place
    * the imperial column must be the metric one, converted
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim.atmosphere import (
    CEILING_M,
    standard_atmosphere,
    standard_atmosphere_imperial,
)

FT_PER_M = 1.0 / 0.3048


def _reference():
    try:
        from ambiance import Atmosphere
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example checks khimsim against `ambiance`, an independent "
            "ICAO standard atmosphere: uv sync --extra validation"
        ) from exc
    return Atmosphere


def create_system_and_simulate(show_plot=False):
    Atmosphere = _reference()

    # geometric altitudes; `ambiance` converts them to geopotential itself
    geometric = np.linspace(0.0, CEILING_M, 400)
    reference = Atmosphere(geometric)
    geopotential = np.asarray(reference.H)

    # ---- 1. the same column, given the altitude it actually wants ----------
    ours = np.array([standard_atmosphere(h) for h in geopotential])
    temperature, pressure, density, sound = ours.T

    d_temperature = np.max(np.abs(temperature - reference.temperature))
    d_pressure = np.max(np.abs(pressure / reference.pressure - 1.0))
    d_density = np.max(np.abs(density / reference.density - 1.0))
    d_sound = np.max(np.abs(sound / reference.speed_of_sound - 1.0))

    print(f"0 - {CEILING_M / 1000:.0f} km, against ambiance:")
    print(f"  temperature   max |dT|   = {d_temperature:.3e} K")
    print(f"  pressure      max rel    = {d_pressure:.3e}")
    print(f"  density       max rel    = {d_density:.3e}")
    print(f"  speed of sound max rel   = {d_sound:.3e}")

    # the layer table is shared, so the temperature column is not
    # approximately right, it is bit-for-bit right
    assert d_temperature == 0.0, "the temperature column must match exactly"
    assert d_pressure < 3e-6, "pressure is a different integration of the same layers"
    assert d_density < 3e-6
    assert d_sound < 3e-6

    # ---- 2. what the wrong altitude costs ----------------------------------
    # the same call, given GEOMETRIC altitude -- the mistake this example
    # exists to make expensive
    wrong = np.array([standard_atmosphere(h) for h in geometric])
    penalty = np.max(np.abs(wrong[:, 2] / reference.density - 1.0))
    at_11km = float(
        np.interp(11000.0, geometric, np.abs(wrong[:, 2] / reference.density - 1.0))
    )
    print(
        f"\ngeometric altitude fed in as geopotential: {100 * penalty:.2f}% peak "
        f"density error ({100 * at_11km:.2f}% at the tropopause)"
    )
    assert penalty > 0.03, (
        "if this ever stops mattering the function has silently changed "
        "which altitude it takes"
    )

    # ---- 3. the imperial column is the metric one, converted ---------------
    for altitude_m in (0.0, 5000.0, 11000.0, 30000.0):
        t_si, p_si, rho_si, a_si = standard_atmosphere(altitude_m)
        t_i, p_i, rho_i, a_i = standard_atmosphere_imperial(altitude_m * FT_PER_M)
        assert np.isclose(t_i, t_si * 1.8, rtol=1e-12)
        assert np.isclose(p_i, p_si / 47.880259, rtol=1e-12)
        assert np.isclose(rho_i, rho_si / 515.378818393, rtol=1e-12)
        assert np.isclose(a_i, a_si * FT_PER_M, rtol=1e-12)
    print("imperial column is the metric one converted: ok")

    _plot(geopotential, ours, reference, show_plot)
    print("-- all assertions passed --")


def _plot(altitude, ours, reference, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    km = altitude / 1000.0
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), constrained_layout=True)

    axes[0].plot(ours[:, 0], km, label="khimsim")
    axes[0].plot(reference.temperature, km, "k--", lw=1, label="ambiance")
    axes[0].set_xlabel("temperature [K]")
    axes[0].set_ylabel("geopotential altitude [km]")
    axes[0].legend()

    axes[1].semilogx(ours[:, 2], km, label="khimsim")
    axes[1].semilogx(reference.density, km, "k--", lw=1, label="ambiance")
    axes[1].set_xlabel("density [kg/m^3]")
    axes[1].legend()

    axes[2].semilogx(
        np.abs(ours[:, 2] / reference.density - 1.0) + 1e-18,
        km,
        label="geopotential in",
    )
    axes[2].set_xlabel("relative density error")
    axes[2].axvline(1e-6, color="grey", ls=":", lw=1)
    axes[2].legend()
    fig.suptitle("khimsim.atmosphere against an independent ICAO implementation")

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
