"""
Thermal networks.

Checked against closed forms where one exists -- Newton cooling is an
exponential with time constant `C/(hA)`, a two-mass network equilibrates
at the capacitance-weighted mean, effectiveness-NTU has known limits --
and against the first law where one does not: whatever leaves one node
arrives at another, and no network invents energy.
"""

import numpy as np
import pytest

from blocksim import AlgebraicGroup, Constant, Simulator, Sum, System
from blocksim.thermal import (
    ALUMINIUM,
    SIGMA,
    STEEL,
    WATER,
    ZERO_CELSIUS,
    Advection,
    Conduction,
    Convection,
    HeatExchanger,
    Material,
    Radiation,
    ThermalMass,
    conductance_of_slab,
    exchanger_effectiveness,
)


def run(system, t_final, method="RK45", **kw):
    return Simulator(system, method=method, **kw).run(0.0, t_final)


def channel(sys, block, port, result):
    return result.y[sys.blocks_spec[block].output_index[port], :]


# ==============================================================================
# materials
# ==============================================================================
def test_capacitance_is_density_times_specific_heat_times_volume():
    assert ALUMINIUM.capacitance(1e-3) == pytest.approx(2700.0 * 900.0 * 1e-3)


def test_diffusivity_orders_the_materials_the_way_physics_does():
    """Aluminium spreads heat far faster than steel, and steel than
    water -- if this inverts, the numbers are wrong."""
    assert ALUMINIUM.diffusivity() > STEEL.diffusivity() > WATER.diffusivity()


def test_slab_conductance_is_ka_over_l():
    material = Material(conductivity=45.0)
    assert conductance_of_slab(0.02, 0.005, material) == pytest.approx(
        45.0 * 0.02 / 0.005
    )


def test_slab_geometry_is_checked():
    with pytest.raises(ValueError, match="positive"):
        conductance_of_slab(0.0, 0.01)
    with pytest.raises(ValueError, match="positive"):
        conductance_of_slab(0.01, -1.0)


# ==============================================================================
# one mass
# ==============================================================================
def test_a_heated_mass_rises_linearly():
    """dT/dt = Q/C, so constant power is a straight line."""
    mass = ThermalMass(capacitance=500.0, T0=300.0, name="lump")
    sys = System()
    heater = sys.add(Constant(50.0, name="Q"))
    sys.add(mass)
    sys.connect(heater, 0, mass, 0)
    sys.compile()

    res = run(sys, 20.0, rtol=1e-11, atol=1e-13)
    assert np.allclose(channel(sys, mass, 0, res), 300.0 + 50.0 / 500.0 * res.t)


def test_newton_cooling_is_an_exponential():
    """A hot lump losing heat to a fixed ambient by convection decays
    with time constant C / (h A)."""
    capacitance, h, area, ambient = 500.0, 12.0, 0.4, 293.15
    mass = ThermalMass(capacitance=capacitance, T0=373.15, name="lump")
    film = Convection(h=h, area=area, name="film")

    sys = System()
    air = sys.add(Constant(ambient, name="air"))
    negate = sys.add(Sum(signs="-", name="loss"))
    sys.add(mass)
    sys.add(film)
    sys.connect(mass, 0, film, 0)
    sys.connect(air, 0, film, 1)
    sys.connect(film, 0, negate, 0)
    sys.connect(negate, 0, mass, 0)
    sys.compile()

    tau = capacitance / (h * area)
    res = run(sys, 3 * tau, rtol=1e-11, atol=1e-13)
    exact = ambient + (373.15 - ambient) * np.exp(-res.t / tau)
    assert np.allclose(channel(sys, mass, 0, res), exact, rtol=1e-8)


def test_celsius_is_reported_alongside_kelvin():
    mass = ThermalMass(capacitance=100.0, T0=300.0)
    kelvin, celsius = mass.output(0.0, np.array([300.0]))
    assert kelvin == 300.0
    assert celsius == pytest.approx(300.0 - ZERO_CELSIUS)


def test_a_mass_can_be_sized_from_geometry():
    mass = ThermalMass.of(2e-3, STEEL, T0=300.0)
    assert mass.capacitance == pytest.approx(STEEL.capacitance(2e-3))


def test_a_mass_must_have_capacitance():
    with pytest.raises(ValueError, match="capacitance must be positive"):
        ThermalMass(capacitance=0.0)


# ==============================================================================
# two masses
# ==============================================================================
def test_two_masses_equilibrate_at_the_weighted_mean():
    """Energy is conserved, so the final temperature is the
    capacitance-weighted average of where they started -- and nothing
    about the conductance changes it, only how long it takes."""
    c_a, c_b, t_a, t_b = 400.0, 900.0, 350.0, 290.0
    hot = ThermalMass(capacitance=c_a, T0=t_a, name="hot")
    cold = ThermalMass(capacitance=c_b, T0=t_b, name="cold")
    link = Conduction(conductance=8.0, name="link")

    sys = System()
    negate = sys.add(Sum(signs="-", name="neg"))
    sys.add(hot)
    sys.add(cold)
    sys.add(link)
    sys.connect(hot, 0, link, 0)
    sys.connect(cold, 0, link, 1)
    sys.connect(link, 0, negate, 0)
    sys.connect(negate, 0, hot, 0)  # what the link carries leaves the hot side
    sys.connect(link, 0, cold, 0)
    sys.compile()

    assert not [s for s in sys.eval_plan if isinstance(s, AlgebraicGroup)]

    res = run(sys, 2000.0, rtol=1e-11, atol=1e-13)
    final = (c_a * t_a + c_b * t_b) / (c_a + c_b)
    assert channel(sys, hot, 0, res)[-1] == pytest.approx(final, rel=1e-6)
    assert channel(sys, cold, 0, res)[-1] == pytest.approx(final, rel=1e-6)

    # and the total energy never moved
    energy = c_a * channel(sys, hot, 0, res) + c_b * channel(sys, cold, 0, res)
    assert np.allclose(energy, energy[0], rtol=1e-9)


def test_a_conducting_chain_settles_on_a_linear_profile():
    """Three lumps between two fixed temperatures with equal
    conductances: the steady state is an even ladder, which is the
    discrete version of a linear profile through a slab."""
    conductance = 5.0
    masses = [
        ThermalMass(capacitance=200.0, T0=300.0, n_ports=2, name=f"m{k}")
        for k in range(3)
    ]
    sys = System()
    hot = sys.add(Constant(400.0, name="hot"))
    cold = sys.add(Constant(300.0, name="cold"))
    for mass in masses:
        sys.add(mass)

    ends = [hot] + masses + [cold]
    for k in range(4):
        link = sys.add(Conduction(conductance=conductance, name=f"g{k}"))
        negate = sys.add(Sum(signs="-", name=f"n{k}"))
        sys.connect(ends[k], 0, link, 0)
        sys.connect(ends[k + 1], 0, link, 1)
        sys.connect(link, 0, negate, 0)
        if k > 0:
            sys.connect(negate, 0, masses[k - 1], 1)  # leaves the upstream lump
        if k < 3:
            sys.connect(link, 0, masses[k], 0)  # arrives at the downstream lump
    sys.compile()

    res = run(sys, 1000.0, method="BDF", rtol=1e-10, atol=1e-12)
    profile = [channel(sys, m, 0, res)[-1] for m in masses]
    assert np.allclose(profile, [375.0, 350.0, 325.0], rtol=1e-4)


# ==============================================================================
# radiation
# ==============================================================================
def test_radiation_follows_the_fourth_power_law():
    block = Radiation(area=0.25, emissivity=0.8, view_factor=1.0)
    hot, cold = 800.0, 300.0
    expected = SIGMA * 0.8 * 0.25 * (hot**4 - cold**4)
    assert block.output(0.0, np.array([hot, cold]))[0] == pytest.approx(expected)


def test_radiation_reverses_with_the_temperature_difference():
    block = Radiation(area=1.0)
    forward = block.output(0.0, np.array([500.0, 300.0]))[0]
    backward = block.output(0.0, np.array([300.0, 500.0]))[0]
    assert forward == pytest.approx(-backward)
    assert block.output(0.0, np.array([400.0, 400.0]))[0] == 0.0


def test_the_linearized_conductance_matches_a_small_swing():
    """4 sigma eps A F T^3 is the slope of the fourth-power law, so it
    should reproduce a small difference."""
    block = Radiation(area=0.5, emissivity=0.9)
    T, delta = 350.0, 0.01
    exact = block.output(0.0, np.array([T + delta, T]))[0]
    assert exact == pytest.approx(block.linearized_conductance(T) * delta, rel=1e-3)


def test_radiation_parameters_are_checked():
    with pytest.raises(ValueError, match="emissivity"):
        Radiation(emissivity=1.5)
    with pytest.raises(ValueError, match="view factor"):
        Radiation(view_factor=2.0)


# ==============================================================================
# advection
# ==============================================================================
def test_advection_carries_enthalpy_downstream():
    stream = Advection(specific_heat=1005.0)
    heat, outlet = stream.output(0.0, np.array([0.5, 400.0, 300.0]))
    assert heat == pytest.approx(0.5 * 1005.0 * 100.0)
    assert outlet == 400.0


def test_advection_upwinds_when_the_flow_reverses():
    """With the flow going the other way the source is the downstream
    node, which is what stops a reversing loop importing energy."""
    stream = Advection(specific_heat=1005.0)
    heat, outlet = stream.output(0.0, np.array([-0.5, 400.0, 300.0]))
    assert outlet == 300.0
    assert heat == 0.0  # source and sink are the same node


def test_advection_needs_a_specific_heat():
    with pytest.raises(ValueError, match="specific heat"):
        Advection(specific_heat=0.0)


# ==============================================================================
# heat exchanger
# ==============================================================================
def test_effectiveness_limits_are_right():
    """NTU -> 0 gives nothing; a condensing side (ratio 0) gives
    1 - exp(-NTU) whatever the arrangement; a balanced counterflow gives
    NTU/(1+NTU)."""
    for arrangement in ("counter", "parallel", "crossflow"):
        assert exchanger_effectiveness(0.0, 0.5, arrangement) == pytest.approx(0.0)
        assert exchanger_effectiveness(2.0, 0.0, arrangement) == pytest.approx(
            1.0 - np.exp(-2.0)
        )
    assert exchanger_effectiveness(3.0, 1.0, "counter") == pytest.approx(3.0 / 4.0)


def test_counterflow_beats_parallel_flow():
    """The textbook ordering, and the reason exchangers are plumbed
    counterflow when they can be.

    Only once there is enough exchanger for the arrangement to matter.
    Below about NTU = 1 all three land within a percent of each other --
    a short exchanger cannot tell which way its streams are going -- and
    the crossflow correlation, which is a fit rather than a closed form,
    can cross parallel flow by a hair down there.
    """
    for ntu in (1.5, 2.0, 5.0):
        counter = exchanger_effectiveness(ntu, 0.7, "counter")
        parallel = exchanger_effectiveness(ntu, 0.7, "parallel")
        cross = exchanger_effectiveness(ntu, 0.7, "crossflow")
        assert counter > cross > parallel


def test_the_arrangements_converge_when_there_is_little_exchanger():
    for arrangement in ("counter", "parallel", "crossflow"):
        assert exchanger_effectiveness(0.1, 0.7, arrangement) == pytest.approx(
            0.095, abs=0.005
        )


def test_counterflow_approaches_one_but_parallel_flow_does_not():
    """An infinitely long counterflow exchanger transfers everything; a
    parallel one saturates at 1/(1+Cr) because both streams meet in the
    middle."""
    assert exchanger_effectiveness(50.0, 0.6, "counter") == pytest.approx(1.0, abs=1e-6)
    assert exchanger_effectiveness(50.0, 0.6, "parallel") == pytest.approx(
        1.0 / 1.6, rel=1e-6
    )


def test_an_unknown_arrangement_is_refused():
    with pytest.raises(ValueError, match="unknown arrangement"):
        exchanger_effectiveness(1.0, 0.5, "spiral")


def test_the_exchanger_conserves_energy():
    """Whatever the hot side loses, the cold side gains."""
    block = HeatExchanger(UA=2000.0, cp_hot=4182.0, cp_cold=1005.0)
    mdot_h, t_h, mdot_c, t_c = 0.2, 360.0, 0.5, 290.0
    heat, th_out, tc_out, eff, ntu = block.output(
        0.0, np.array([mdot_h, t_h, mdot_c, t_c])
    )

    assert heat == pytest.approx(mdot_h * 4182.0 * (t_h - th_out))
    assert heat == pytest.approx(mdot_c * 1005.0 * (tc_out - t_c))
    assert 0.0 < eff <= 1.0
    assert ntu == pytest.approx(2000.0 / min(mdot_h * 4182.0, mdot_c * 1005.0))


def test_the_exchanger_never_crosses_the_temperatures():
    """The second law: the hot outlet cannot go below the cold inlet."""
    block = HeatExchanger(UA=1e6, cp_hot=4182.0, cp_cold=4182.0)
    _, th_out, tc_out, _, _ = block.output(0.0, np.array([0.1, 400.0, 0.1, 300.0]))
    assert th_out >= 300.0 - 1e-9
    assert tc_out <= 400.0 + 1e-9


def test_a_stopped_stream_transfers_nothing():
    block = HeatExchanger(UA=2000.0)
    heat, th_out, tc_out, eff, _ = block.output(0.0, np.array([0.0, 400.0, 0.5, 300.0]))
    assert heat == 0.0 and eff == 0.0
    assert th_out == 400.0 and tc_out == 300.0


def test_exchanger_ua_is_checked():
    with pytest.raises(ValueError, match="UA"):
        HeatExchanger(UA=0.0)
