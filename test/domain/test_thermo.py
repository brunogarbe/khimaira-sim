"""Tests for the gas property layer: Walsh & Fletcher cp against tabulated
air data, internal consistency of cp/h/phi (they are one polynomial and its
integrals, so they must agree to machine precision), PerfectGas against the
closed-form isentropic relations, and round trips through the three static
state solvers."""

import math

import numpy as np
import pytest
from scipy.integrate import quad

from blocksim import (
    DRY_AIR,
    FlowRegime,
    PerfectGas,
    WalshFletcherGas,
    corrected_flow,
    corrected_speed,
    isentropic_total,
    static_from_area,
    static_from_mach,
    static_from_ps,
    total_from_ph,
    total_from_pT,
)


# ==============================================================================
# cp of dry air against published tables
# ==============================================================================
# cp of dry air in kJ/(kg K); standard tabulated values. The correlation is a
# fit, so 1% is the bar -- it comes in an order of magnitude under that.
AIR_CP = [
    (200.0, 1.0025),
    (250.0, 1.0029),
    (288.15, 1.0048),
    (300.0, 1.0052),
    (400.0, 1.0135),
    (500.0, 1.0297),
    (600.0, 1.0511),
    (800.0, 1.0991),
    (1000.0, 1.1410),
    (1200.0, 1.1732),
    (1500.0, 1.2107),
    (1800.0, 1.2384),
    (2000.0, 1.2544),
]


@pytest.mark.parametrize("T, cp_kj", AIR_CP)
def test_cp_of_air_matches_tables(T, cp_kj):
    assert float(DRY_AIR.cp(T)) / 1000.0 == pytest.approx(cp_kj, rel=0.01)


@pytest.mark.parametrize(
    "T, gam", [(288.15, 1.400), (500.0, 1.386), (1000.0, 1.336), (1500.0, 1.311)]
)
def test_gamma_falls_with_temperature(T, gam):
    """The whole reason this module exists: gamma is not a constant."""
    assert float(DRY_AIR.gamma(T)) == pytest.approx(gam, rel=0.01)


def test_cp_is_vectorised():
    T = np.array([300.0, 800.0, 1500.0])
    assert DRY_AIR.cp(T).shape == T.shape


# ==============================================================================
# cp, h and phi are one polynomial and its two integrals
# ==============================================================================
@pytest.mark.parametrize("T", [300.0, 800.0, 1600.0])
@pytest.mark.parametrize("far", [0.0, 0.03])
def test_dh_dT_is_cp(T, far):
    dT = 1e-3
    slope = (float(DRY_AIR.h(T + dT, far)) - float(DRY_AIR.h(T - dT, far))) / (2 * dT)
    assert slope == pytest.approx(float(DRY_AIR.cp(T, far)), rel=1e-6)


@pytest.mark.parametrize("T1, T2", [(300.0, 900.0), (900.0, 1800.0)])
@pytest.mark.parametrize("far", [0.0, 0.03])
def test_phi_is_the_integral_of_cp_over_RT(T1, T2, far):
    R = DRY_AIR.R(far)
    want, _ = quad(lambda T: DRY_AIR.cp(T, far) / (R * T), T1, T2, epsabs=1e-12)
    got = float(DRY_AIR.phi(T2, far) - DRY_AIR.phi(T1, far))
    assert got == pytest.approx(want, rel=1e-8)


@pytest.mark.parametrize("T", [250.0, 700.0, 1900.0])
def test_property_inverses_round_trip(T):
    assert DRY_AIR.T_from_h(float(DRY_AIR.h(T))) == pytest.approx(T, rel=1e-9)
    assert DRY_AIR.T_from_phi(float(DRY_AIR.phi(T))) == pytest.approx(T, rel=1e-9)


def test_inverse_out_of_range_is_reported():
    with pytest.raises(ValueError, match="out of the gas model's range"):
        DRY_AIR.T_from_h(1.0e9)


# ==============================================================================
# combustion products
# ==============================================================================
@pytest.mark.parametrize("T", [500.0, 1000.0, 1500.0])
def test_burnt_gas_has_higher_cp_than_air(T):
    air = float(DRY_AIR.cp(T))
    lean = float(DRY_AIR.cp(T, 0.02))
    stoich = float(DRY_AIR.cp(T, 0.0676))
    assert air < lean < stoich
    # a few percent at cruise FAR, ~10% at stoichiometric -- the right size
    assert 1.01 < lean / air < 1.06
    assert 1.05 < stoich / air < 1.15


def test_gas_constant_rises_slightly_with_far():
    """Kerosene products are a touch lighter than air: 287.05 -> 288.11."""
    assert DRY_AIR.R(0.0) == pytest.approx(287.05, rel=1e-4)
    assert DRY_AIR.R(0.0676) == pytest.approx(288.11, rel=1e-3)


# ==============================================================================
# PerfectGas must reproduce the closed-form relations exactly
# ==============================================================================
@pytest.mark.parametrize("mach", [0.3, 0.8, 1.0, 2.0])
def test_perfect_gas_matches_textbook_isentropic_relations(mach):
    gas = PerfectGas()
    gam = float(gas.gamma(300.0))
    total = total_from_pT(101325.0, 288.15, w=10.0, gas=gas)
    st = static_from_mach(total, mach, gas=gas)

    f = 1.0 + 0.5 * (gam - 1.0) * mach**2
    assert st.Ts == pytest.approx(288.15 / f, rel=1e-9)
    assert st.ps == pytest.approx(101325.0 * f ** (-gam / (gam - 1.0)), rel=1e-9)
    assert st.mach == pytest.approx(mach, rel=1e-9)


def test_perfect_gas_isentropic_total():
    gas = PerfectGas()
    gam = float(gas.gamma(300.0))
    total = total_from_pT(101325.0, 288.15, gas=gas)
    out = isentropic_total(total, 10.0, gas=gas)
    assert out.Tt == pytest.approx(288.15 * 10.0 ** ((gam - 1.0) / gam), rel=1e-9)
    assert out.pt == pytest.approx(1013250.0, rel=1e-12)


def test_perfect_gas_is_not_range_limited():
    """It is not a fit, so it must not inherit the polynomial's 200 K floor."""
    gas = PerfectGas()
    total = total_from_pT(101325.0, 288.15, gas=gas)
    assert static_from_mach(total, 3.0, gas=gas).Ts < 200.0


# ==============================================================================
# static state solvers: the three entry points must agree
# ==============================================================================
HOT = total_from_pT(20e5, 1500.0, far=0.025, w=50.0)


@pytest.mark.parametrize("mach", [0.2, 0.5, 0.9, 1.0, 1.6])
def test_static_solvers_agree(mach):
    st = static_from_mach(HOT, mach)

    assert st.mach == pytest.approx(mach, rel=1e-9)
    assert static_from_ps(HOT, st.ps).Ts == pytest.approx(st.Ts, rel=1e-9)

    regime = (
        FlowRegime.SUBSONIC
        if mach < 1.0
        else FlowRegime.SONIC
        if mach == 1.0
        else FlowRegime.SUPERSONIC
    )
    assert static_from_area(HOT, st.area, regime=regime).Ts == pytest.approx(
        st.Ts, rel=1e-7
    )
    # continuity closes on the state the solver produced
    assert st.rho * st.v * st.area == pytest.approx(HOT.w, rel=1e-9)


def test_area_has_two_solutions():
    """Same area, same flow, two states -- that is what FlowRegime picks."""
    sub = static_from_mach(HOT, 0.4)
    sup = static_from_area(HOT, sub.area, regime=FlowRegime.SUPERSONIC)
    assert sup.mach > 1.0 > sub.mach
    assert sup.area == pytest.approx(sub.area, rel=1e-7)


def test_stagnation_state_has_zero_velocity():
    st = static_from_mach(HOT, 0.0)
    assert st.v == 0.0
    assert st.Ts == pytest.approx(HOT.Tt, rel=1e-12)
    assert st.ps == pytest.approx(HOT.pt, rel=1e-12)
    assert math.isinf(st.area)  # zero velocity needs infinite area


def test_rigorous_differs_from_frozen_gamma():
    """If these agreed there would be no reason to solve (3) at all."""
    st = static_from_mach(HOT, 0.8)
    gam = float(DRY_AIR.gamma(HOT.Tt, HOT.far))
    frozen = HOT.Tt / (1.0 + 0.5 * (gam - 1.0) * 0.8**2)
    assert abs(st.Ts - frozen) > 1.0  # K


# ==============================================================================
# error conditions worth reporting as themselves
# ==============================================================================
def test_static_pressure_above_total_is_rejected():
    with pytest.raises(ValueError, match="exceeds total pressure"):
        static_from_ps(HOT, 21e5)


def test_flow_that_will_not_pass_the_area_is_rejected():
    with pytest.raises(ValueError, match="exceeds the choked value"):
        static_from_area(HOT, 1e-4)


def test_negative_mach_is_rejected():
    with pytest.raises(ValueError, match="mach must be >= 0"):
        static_from_mach(HOT, -1.0)


def test_bad_pressure_ratio_is_rejected():
    with pytest.raises(ValueError, match="pressure_ratio must be > 0"):
        isentropic_total(HOT, 0.0)


# ==============================================================================
# compression work and corrected quantities
# ==============================================================================
def test_compression_work_through_a_jt9d_like_core():
    """The paper's JT9D design point: fan 1.603, LPC 2.25, HPC 5.679 at
    sea-level static on an ISA+15 day. Tt3 should land near 770 K."""
    inlet = total_from_pT(101325.0, 288.15 + 15.0, w=698.0)
    pr = 1.60306 * 2.25 * 5.67905
    ideal = isentropic_total(inlet, pr)
    ht_out = inlet.ht + (ideal.ht - inlet.ht) / 0.86
    out = total_from_ph(inlet.pt * pr, ht_out)

    assert out.pt == pytest.approx(inlet.pt * pr, rel=1e-12)
    assert 730.0 < out.Tt < 810.0
    # ideal work is less than actual, and the ideal outlet is cooler
    assert ideal.Tt < out.Tt
    assert ideal.ht - inlet.ht < ht_out - inlet.ht


def test_efficiency_of_one_gives_the_isentropic_state():
    ideal = isentropic_total(HOT, 0.25)
    out = total_from_ph(HOT.pt * 0.25, HOT.ht + (ideal.ht - HOT.ht) * 1.0, far=HOT.far)
    assert out.Tt == pytest.approx(ideal.Tt, rel=1e-9)


def test_composition_must_be_carried_across_a_state_conversion():
    """A live trap for the component library: `far` defaults to dry air, so
    inverting a burnt-gas enthalpy without passing it back reads the
    temperature off the wrong curve -- silently, and by tens of kelvin."""
    dropped = total_from_ph(HOT.pt, HOT.ht)
    assert abs(dropped.Tt - HOT.Tt) > 10.0
    assert total_from_ph(HOT.pt, HOT.ht, far=HOT.far).Tt == pytest.approx(
        HOT.Tt, rel=1e-9
    )


def test_corrected_quantities_are_identity_on_a_standard_day():
    assert corrected_flow(698.0, 288.15, 101325.0) == pytest.approx(698.0, rel=1e-12)
    assert corrected_speed(8000.0, 288.15) == pytest.approx(8000.0, rel=1e-12)


def test_corrected_flow_rises_as_inlet_pressure_falls():
    """Same physical flow at altitude is a much larger corrected flow."""
    assert corrected_flow(100.0, 250.0, 25000.0) > corrected_flow(
        100.0, 288.15, 101325.0
    )


# ==============================================================================
# the model is swappable, as the paper's structure requires
# ==============================================================================
def test_gas_model_is_pluggable():
    """Same call, different property model -- PerfectGas is wrong at 1500 K,
    which is the point: the difference must show up."""
    hot_perfect = total_from_pT(20e5, 1500.0, w=50.0, gas=PerfectGas())
    hot_rigorous = total_from_pT(20e5, 1500.0, w=50.0, gas=WalshFletcherGas())
    a = static_from_mach(hot_perfect, 0.8, gas=PerfectGas())
    b = static_from_mach(hot_rigorous, 0.8, gas=WalshFletcherGas())
    assert abs(a.Ts - b.Ts) > 5.0  # K
