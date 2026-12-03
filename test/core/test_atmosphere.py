"""
The shared standard atmosphere.

Against the published ISA table, which is what makes this checkable at
all: 288.15 K and 101325 Pa at sea level, 216.65 K and 22632 Pa at the
tropopause, and the layer boundaries continuous through both.

The last group pins the reason this module exists -- the library had
three atmospheres and they disagreed by 9% in density at 15 km.
"""

import numpy as np
import pytest

from blocksim import StandardAtmosphere
from blocksim.atmosphere import (
    CEILING_M,
    GAMMA_AIR,
    LAYERS,
    P_SEA_LEVEL,
    R_AIR,
    T_SEA_LEVEL,
    density_slug_ft3,
    standard_atmosphere,
    standard_atmosphere_imperial,
)


# ==============================================================================
# against the table
# ==============================================================================
def test_sea_level_is_the_definition():
    T, p, rho, a = standard_atmosphere(0.0)
    assert T == pytest.approx(288.15)
    assert p == pytest.approx(101325.0)
    assert rho == pytest.approx(1.225, rel=1e-4)
    assert a == pytest.approx(340.29, rel=1e-4)


@pytest.mark.parametrize(
    "altitude, temperature, pressure",
    [
        (0.0, 288.150, 101325.0),
        (5000.0, 255.650, 54019.9),
        (11000.0, 216.650, 22632.0),
        (20000.0, 216.650, 5474.9),
        (32000.0, 228.650, 868.0),
    ],
)
def test_the_published_table(altitude, temperature, pressure):
    T, p, _, _ = standard_atmosphere(altitude)
    assert T == pytest.approx(temperature, abs=0.01)
    assert p == pytest.approx(pressure, rel=1e-4)


def test_the_ideal_gas_law_holds_all_the_way_up():
    for altitude in np.linspace(0.0, CEILING_M, 40):
        T, p, rho, a = standard_atmosphere(altitude)
        assert rho == pytest.approx(p / (R_AIR * T), rel=1e-12)
        assert a == pytest.approx(np.sqrt(GAMMA_AIR * R_AIR * T), rel=1e-12)


def test_the_column_is_continuous_across_every_layer_boundary():
    """A jump here would mean a lapse rate applied to the wrong base,
    which is exactly the error a two-layer fit makes when it is extended.

    The step has to be small: the atmosphere genuinely changes across
    any finite one. At the tropopause `dp/dh` is -rho g = -3.6 Pa/m, so
    straddling the boundary by a metre already moves the pressure by
    seven pascals -- real, and nothing to do with continuity.
    """
    step = 1e-3
    for base, _, _ in LAYERS[1:]:
        below = standard_atmosphere(base - step)
        above = standard_atmosphere(base + step)
        for k in range(4):
            assert below[k] == pytest.approx(above[k], rel=1e-6)


def test_the_pressure_gradient_is_hydrostatic():
    """dp/dh = -rho g, which is the equation the layers integrate --
    checking it back out is a stronger statement than continuity."""
    # not at zero: the model is clamped there, so a central difference
    # would straddle the clamp and halve its own step
    for altitude in (1000.0, 5000.0, 11000.0, 25000.0, 40000.0):
        step = 1.0
        _, low, _, _ = standard_atmosphere(altitude - step)
        _, high, _, _ = standard_atmosphere(altitude + step)
        _, _, density, _ = standard_atmosphere(altitude)
        assert (high - low) / (2 * step) == pytest.approx(-density * 9.80665, rel=1e-3)


def test_pressure_and_density_fall_monotonically():
    altitudes = np.linspace(0.0, CEILING_M, 200)
    pressure = np.array([standard_atmosphere(h)[1] for h in altitudes])
    density = np.array([standard_atmosphere(h)[2] for h in altitudes])
    assert np.all(np.diff(pressure) < 0.0)
    assert np.all(np.diff(density) < 0.0)


def test_the_temperature_turns_round_in_the_stratosphere():
    """It falls to the tropopause, holds, then rises again -- the shape
    that a single lapse rate cannot produce."""
    assert standard_atmosphere(11000.0)[0] < standard_atmosphere(0.0)[0]
    assert standard_atmosphere(20000.0)[0] == pytest.approx(
        standard_atmosphere(11000.0)[0]
    )
    assert standard_atmosphere(32000.0)[0] > standard_atmosphere(20000.0)[0]


# ==============================================================================
# offsets and limits
# ==============================================================================
def test_a_hot_day_moves_the_temperature_and_not_the_pressure():
    """The rating-point convention: ISA+15 is a temperature offset on a
    standard pressure column."""
    standard = standard_atmosphere(3000.0)
    hot = standard_atmosphere(3000.0, dT=15.0)
    assert hot[0] == pytest.approx(standard[0] + 15.0)
    assert hot[1] == pytest.approx(standard[1])
    assert hot[2] < standard[2]  # hotter air is thinner
    assert hot[3] > standard[3]  # and sound travels faster in it


def test_the_model_is_clamped_rather_than_extrapolated():
    """Below sea level and above the stratopause it has nothing to say,
    and a lapse rate carried into the mesosphere would produce numbers
    rather than an answer."""
    assert standard_atmosphere(-500.0) == standard_atmosphere(0.0)
    assert standard_atmosphere(CEILING_M + 10000.0) == standard_atmosphere(CEILING_M)


# ==============================================================================
# imperial
# ==============================================================================
def test_the_imperial_column_is_the_same_column():
    T, p, rho, a = standard_atmosphere(0.0)
    Ti, pi, rhoi, ai = standard_atmosphere_imperial(0.0)
    assert Ti == pytest.approx(T * 1.8)
    assert pi == pytest.approx(2116.22, rel=1e-4)  # psf at sea level
    assert rhoi == pytest.approx(0.0023769, rel=1e-4)  # slug/ft^3
    assert ai == pytest.approx(1116.45, rel=1e-4)  # ft/s


def test_the_imperial_altitude_is_in_feet():
    metres = standard_atmosphere(10000.0)
    imperial = standard_atmosphere_imperial(10000.0 / 0.3048)
    assert imperial[0] == pytest.approx(metres[0] * 1.8)
    assert imperial[2] == pytest.approx(metres[2] / 515.378818393, rel=1e-9)


def test_the_density_shortcut_agrees_with_the_full_call():
    for altitude in (0.0, 5000.0, 20000.0, 40000.0):
        assert density_slug_ft3(altitude) == pytest.approx(
            standard_atmosphere_imperial(altitude)[2]
        )


# ==============================================================================
# what it replaced
# ==============================================================================
def test_the_block_is_a_thin_wrapper_now():
    block = StandardAtmosphere()
    for altitude in (0.0, 8000.0, 15000.0, 30000.0):
        assert np.allclose(
            block.output(np.array([altitude])), standard_atmosphere(altitude)
        )


def test_the_block_carries_the_hot_day_offset_too():
    assert StandardAtmosphere(dT=20.0).output(np.array([3000.0]))[0] == pytest.approx(
        standard_atmosphere(3000.0)[0] + 20.0
    )


def test_the_propulsion_flight_condition_uses_the_same_column():
    from blocksim.propulsion import FlightCondition

    condition = FlightCondition()
    for altitude in (0.0, 6000.0, 11000.0, 20000.0):
        pressure, temperature = condition.isa(altitude)
        T, p, _, _ = standard_atmosphere(altitude)
        assert temperature == pytest.approx(T)
        assert pressure == pytest.approx(p)


def test_the_f16_fit_is_deliberately_still_its_own():
    """It reproduces the numbers Stevens & Lewis publish, which is what
    that model is for. The two agree near the ground and part company
    above the tropopause -- and *that* disagreement is why the rest of
    the library now shares one atmosphere."""
    from blocksim.f16 import atmosphere_imperial

    K = 515.378818393
    near_ground = atmosphere_imperial(100.0, 0.0)[2] * K
    assert near_ground == pytest.approx(standard_atmosphere(0.0)[2], rel=2e-3)

    high = atmosphere_imperial(100.0, 15000.0 / 0.3048)[2] * K
    shared = standard_atmosphere(15000.0)[2]
    assert abs(high - shared) / shared > 0.05  # they really do differ up there


def test_the_sea_level_constants_are_the_ones_everything_refers_to():
    assert P_SEA_LEVEL == 101325.0
    assert T_SEA_LEVEL == 288.15
    assert standard_atmosphere(0.0)[:2] == (T_SEA_LEVEL, P_SEA_LEVEL)
