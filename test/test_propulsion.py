"""Tests for the gas-turbine cycle components.

Component tests check each block against the physics it claims to
implement -- energy balances closing, thrust equations, choking, map
scaling. The integration test at the end is the one that matters: a
turbojet is sized by a forward thermodynamic pass, then the block diagram
is asked to rediscover that same operating point through the Newton
balance, knowing only the hardware. Two independent computations agreeing
to 1e-10 is a much stronger statement than either one looking plausible.
"""

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from khimsim import (
    Balance,
    Block,
    Burner,
    Compressor,
    Constant,
    Duct,
    EngineLoopSolver,
    FlightCondition,
    Inlet,
    Nozzle,
    Shaft,
    Simulator,
    Splitter,
    System,
    Turbine,
    compressor_map,
    isentropic_total,
    seed_algebraic_loops,
    static_from_mach,
    steady_state,
    total_from_ph,
    total_from_pT,
    turbine_map,
)
from khimsim.propulsion import LHV_KEROSENE, T_DATUM
from khimsim.thermo import DRY_AIR, corrected_flow

GAS = DRY_AIR


# ==============================================================================
# Balance: the solver independent
# ==============================================================================
def test_balance_drives_its_error_to_zero():
    """z is found such that the error wired into it vanishes."""

    class Err(Block):
        def __init__(self):
            super().__init__(num_inputs=1, num_outputs=1, name="err")

        def output(self, t, u):
            return np.array([7.0 - u[0] ** 2])

    sys = System()
    bal = sys.add(Balance(guess=2.0, name="bal"))
    err = sys.add(Err())
    sys.connect(bal, 0, err, 0)
    sys.connect(err, 0, bal, 1)
    sys.compile()
    assert seed_algebraic_loops(sys) == 1

    res = Simulator(sys).run(0.0, 1.0, dt_max=0.5)
    assert np.atleast_2d(res[bal])[0][-1] == pytest.approx(math.sqrt(7.0), rel=1e-9)


def test_balance_self_wires_into_a_loop():
    sys = System()
    sys.add(Balance(name="b"))
    sys.compile()
    assert any(hasattr(step, "blocks") for step in sys.eval_plan)


def test_seed_plants_guesses_and_counts_them():
    sys = System()
    for i in range(3):
        sys.add(Balance(guess=float(i + 1), name=f"b{i}"))
    sys.compile()
    assert seed_algebraic_loops(sys) == 3


# ==============================================================================
# flight condition
# ==============================================================================
@pytest.mark.parametrize(
    "alt, ps, Ts",
    [(0.0, 101325.0, 288.15), (11000.0, 22632.0, 216.65), (20000.0, 5474.9, 216.65)],
)
def test_isa_matches_the_standard_table(alt, ps, Ts):
    got_p, got_T = FlightCondition().isa(alt)
    assert got_p == pytest.approx(ps, rel=1e-3)
    assert got_T == pytest.approx(Ts, rel=1e-4)


def test_isa_offset_shifts_temperature_only():
    cold, hot = FlightCondition(), FlightCondition(dT_isa=15.0)
    a = cold.output(0.0, [0.0, 0.0])
    b = hot.output(0.0, [0.0, 0.0])
    assert b[1] - a[1] == pytest.approx(15.0)
    assert b[0] == pytest.approx(a[0])  # pressure column unchanged


def test_free_stream_total_rises_with_mach():
    fc = FlightCondition()
    static = fc.output(0.0, [0.0, 0.0])
    moving = fc.output(0.0, [0.0, 0.8])
    assert moving[2] > static[2]  # pt0
    assert moving[3] > static[3]  # Tt0
    assert moving[4] == pytest.approx(0.8 * GAS.sound_speed(288.15), rel=1e-9)


def test_static_conditions_fall_with_altitude():
    fc = FlightCondition()
    assert fc.output(0.0, [11000.0, 0.0])[0] < fc.output(0.0, [0.0, 0.0])[0]


# ==============================================================================
# inlet
# ==============================================================================
def test_inlet_holds_total_temperature_and_drops_pressure():
    inlet = Inlet(ram_recovery=0.97)
    w, Tt, pt, far, drag = inlet.output(0.0, [100.0, 300.0, 2.0e5, 250.0, 0.8])
    assert w == 100.0
    assert Tt == 300.0  # no work, no heat
    assert pt == pytest.approx(2.0e5 * 0.97)
    assert far == 0.0
    assert drag == pytest.approx(100.0 * 250.0)  # ram drag = W v


def test_default_ram_recovery_is_unity_subsonically():
    inlet = Inlet()
    assert inlet.recovery(0.8) == 1.0
    assert inlet.recovery(1.0) == 1.0
    assert inlet.recovery(2.0) < 1.0


def test_ram_recovery_accepts_a_callable():
    inlet = Inlet(ram_recovery=lambda m: 0.9)
    assert inlet.output(0.0, [1.0, 300.0, 1e5, 0.0, 0.0])[2] == pytest.approx(0.9e5)


# ==============================================================================
# compressor and turbine
# ==============================================================================
def design_compressor(pr=5.0, eff=0.86, wc=100.0, nc=8000.0):
    c = Compressor(compressor_map(), name="c")
    c.scale_to_design((1.0, 3.0), wc_des=wc, nc_des=nc, eff_des=eff, pr_des=pr)
    return c


def test_compressor_hits_its_design_point_exactly():
    c = design_compressor()
    st = total_from_pT(101325.0, 288.15, w=100.0)
    out = c.output(0.0, [st.w, st.Tt, st.pt, st.far, 8000.0, 3.0])
    W, Tt, pt, far, power, w_err, pr, eff = out
    assert pr == pytest.approx(5.0, rel=1e-9)
    assert eff == pytest.approx(0.86, rel=1e-9)
    assert w_err == pytest.approx(0.0, abs=1e-12)  # design flow matches the map
    assert pt == pytest.approx(st.pt * 5.0, rel=1e-12)
    assert W == st.w and far == st.far


def test_compressor_power_is_flow_times_enthalpy_rise():
    c = design_compressor()
    st = total_from_pT(101325.0, 288.15, w=100.0)
    out = c.output(0.0, [st.w, st.Tt, st.pt, st.far, 8000.0, 3.0])
    dh = float(GAS.h(out[1], out[3])) - st.ht
    assert out[4] == pytest.approx(st.w * dh, rel=1e-9)


def test_compressor_efficiency_relates_actual_to_ideal_work():
    c = design_compressor(eff=0.80)
    st = total_from_pT(101325.0, 288.15, w=100.0)
    out = c.output(0.0, [st.w, st.Tt, st.pt, st.far, 8000.0, 3.0])
    ideal = isentropic_total(st, out[6])
    actual_dh = float(GAS.h(out[1])) - st.ht
    assert (ideal.ht - st.ht) / actual_dh == pytest.approx(0.80, rel=1e-9)


def test_compressor_flow_error_signs_the_mismatch():
    """Too much flow arriving reads as a negative error."""
    c = design_compressor()
    st = total_from_pT(101325.0, 288.15, w=120.0)
    assert c.output(0.0, [st.w, st.Tt, st.pt, st.far, 8000.0, 3.0])[5] < 0.0
    st = total_from_pT(101325.0, 288.15, w=80.0)
    assert c.output(0.0, [st.w, st.Tt, st.pt, st.far, 8000.0, 3.0])[5] > 0.0


def test_turbine_expands_and_delivers_power():
    t = Turbine(turbine_map(), name="t")
    st = total_from_pT(20e5, 1500.0, far=0.025, w=30.0)
    nc = 8000.0 / math.sqrt(st.Tt / 288.15)
    t.scale_to_design(
        (2.5, 1.0), wc_des=corrected_flow(st.w, st.Tt, st.pt), nc_des=nc, eff_des=0.90
    )
    out = t.output(0.0, [st.w, st.Tt, st.pt, st.far, 8000.0, 2.5])
    W, Tt, pt, far, power, w_err, eff = out
    assert eff == pytest.approx(0.90, rel=1e-9)
    assert w_err == pytest.approx(0.0, abs=1e-12)
    assert pt == pytest.approx(st.pt / 2.5, rel=1e-12)
    assert Tt < st.Tt and power > 0.0
    assert power == pytest.approx(st.w * (st.ht - float(GAS.h(Tt, far))), rel=1e-9)


def test_turbine_scaling_accepts_mechanical_speed_with_Tt_des():
    st = total_from_pT(20e5, 1500.0, far=0.025, w=30.0)
    a, b = Turbine(turbine_map()), Turbine(turbine_map())
    a.scale_to_design((2.5, 1.0), nc_des=8000.0 / math.sqrt(st.Tt / 288.15))
    b.scale_to_design((2.5, 1.0), nc_des=8000.0, Tt_des=st.Tt)
    assert a.s_nc == pytest.approx(b.s_nc, rel=1e-12)


# ==============================================================================
# burner
# ==============================================================================
def test_burner_energy_balance_closes_on_sensible_enthalpy():
    b = Burner(efficiency=1.0, dp_frac=0.0)
    st = total_from_pT(20e5, 750.0, w=100.0)
    W, Tt, pt, far, far_out = b.output(0.0, [st.w, st.Tt, st.pt, st.far, 2.0])

    lhs = W * (float(GAS.h(Tt, far)) - float(GAS.h(T_DATUM, far)))
    rhs = st.w * (st.ht - float(GAS.h(T_DATUM, 0.0))) + 2.0 * LHV_KEROSENE
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_burner_conserves_mass_and_tracks_far():
    b = Burner()
    out = b.output(0.0, [100.0, 750.0, 20e5, 0.0, 2.0])
    assert out[0] == pytest.approx(102.0)
    assert out[4] == pytest.approx(2.0 / 100.0)  # fuel per unit AIR


def test_burner_with_no_fuel_is_a_pressure_loss_only():
    b = Burner(dp_frac=0.05)
    out = b.output(0.0, [100.0, 750.0, 20e5, 0.0, 0.0])
    assert out[1] == pytest.approx(750.0, rel=1e-9)
    assert out[2] == pytest.approx(20e5 * 0.95)
    assert out[4] == 0.0


def test_burner_saturates_instead_of_exploding():
    """A vanishing air flow against fixed fuel must stay finite -- this is
    the guard that keeps a Newton step from poisoning the loop with NaN."""
    b = Burner()
    out = b.output(0.0, [0.01, 750.0, 20e5, 0.0, 5.0])
    assert np.all(np.isfinite(out))
    assert out[1] <= b.t_max * 1.000001


# ==============================================================================
# duct, splitter, shaft
# ==============================================================================
def test_duct_drops_pressure_only():
    assert Duct(dp_frac=0.02).output(0.0, [50.0, 400.0, 3e5, 0.01]) == pytest.approx(
        [50.0, 400.0, 3e5 * 0.98, 0.01]
    )


def test_splitter_divides_flow_and_shares_state():
    out = Splitter().output(0.0, [120.0, 300.0, 2e5, 0.0, 5.0])
    assert out[0] == pytest.approx(20.0)  # core = W / (1 + BPR)
    assert out[4] == pytest.approx(100.0)
    assert out[0] + out[4] == pytest.approx(120.0)
    assert out[1:4] == pytest.approx(out[5:8])  # same thermodynamic state


def test_shaft_accelerates_on_surplus_power_and_holds_on_balance():
    sh = Shaft(inertia=50.0, N0=8000.0, n_powers=2, signs=[1.0, -1.0])
    assert sh.derivative(0.0, [8000.0], [30e6, 25e6])[0] > 0.0
    assert sh.derivative(0.0, [8000.0], [25e6, 30e6])[0] < 0.0
    assert sh.derivative(0.0, [8000.0], [30e6, 30e6])[0] == pytest.approx(0.0)


def test_shaft_outputs_speed_only_and_breaks_loops():
    """The shaft must not be direct feedthrough; see its docstring."""
    sh = Shaft(inertia=10.0, N0=1000.0)
    assert sh.num_outputs == 1
    assert not sh.has_direct_feedthrough


def test_shaft_rejects_a_mismatched_sign_list():
    with pytest.raises(ValueError, match="signs"):
        Shaft(1.0, 1000.0, n_powers=2, signs=[1.0])


# ==============================================================================
# nozzle
# ==============================================================================
def test_nozzle_chokes_at_high_pressure_ratio():
    nz = Nozzle(area=0.5, cfg=1.0)
    st = total_from_pT(4.0e5, 800.0, w=50.0)
    Fg, w_err, ps_e, Ts_e, v_e, M_e, w_pass = nz.output(
        0.0, [st.w, st.Tt, st.pt, st.far, 101325.0]
    )
    assert M_e == pytest.approx(1.0, rel=1e-9)
    assert ps_e > 101325.0  # unexpanded


def test_nozzle_expands_fully_when_unchoked():
    nz = Nozzle(area=0.5, cfg=1.0)
    st = total_from_pT(1.2e5, 800.0, w=50.0)
    out = nz.output(0.0, [st.w, st.Tt, st.pt, st.far, 101325.0])
    assert out[5] < 1.0
    assert out[2] == pytest.approx(101325.0, rel=1e-9)
    assert out[0] == pytest.approx(st.w * out[4], rel=1e-9)  # momentum only


def test_choked_thrust_carries_a_pressure_term():
    st = total_from_pT(4.0e5, 800.0, w=50.0)
    nz = Nozzle(area=0.5, cfg=1.0)
    Fg, _, ps_e, _, v_e, _, _ = nz.output(0.0, [st.w, st.Tt, st.pt, st.far, 101325.0])
    assert Fg == pytest.approx(st.w * v_e + (ps_e - 101325.0) * 0.5, rel=1e-9)


def test_thrust_coefficient_scales_the_gross_thrust():
    st = total_from_pT(4.0e5, 800.0, w=50.0)
    args = [st.w, st.Tt, st.pt, st.far, 101325.0]
    full = Nozzle(area=0.5, cfg=1.0).output(0.0, args)[0]
    lossy = Nozzle(area=0.5, cfg=0.98).output(0.0, args)[0]
    assert lossy == pytest.approx(0.98 * full, rel=1e-12)


def test_nozzle_flow_error_vanishes_at_the_area_that_passes_the_flow():
    st = total_from_pT(4.0e5, 800.0, w=50.0)
    sonic = static_from_mach(st, 1.0, w=st.w)
    area = st.w / (sonic.rho * sonic.v)
    out = Nozzle(area=area, cfg=1.0).output(0.0, [st.w, st.Tt, st.pt, st.far, 101325.0])
    assert out[1] == pytest.approx(0.0, abs=1e-12)
    assert out[6] == pytest.approx(st.w, rel=1e-12)


def test_nozzle_below_ambient_is_inert():
    nz = Nozzle(area=0.5)
    assert np.all(nz.output(0.0, [50.0, 800.0, 9e4, 0.0, 101325.0]) == 0.0)


# ==============================================================================
# maps
# ==============================================================================
def test_compressor_map_has_the_right_shape():
    m = compressor_map()
    # along an R-line: flow rises, pressure ratio falls
    lo, hi = m.lookup(1.0, 1.5), m.lookup(1.0, 4.5)
    assert hi["Wc"] > lo["Wc"]
    assert hi["PR"] < lo["PR"]
    # with speed: both rise
    slow, fast = m.lookup(0.5, 3.0), m.lookup(1.0, 3.0)
    assert fast["Wc"] > slow["Wc"] and fast["PR"] > slow["PR"]
    assert 0.0 < slow["eff"] < 1.0 and 0.0 < fast["eff"] < 1.0


def test_turbine_map_chokes():
    """Corrected flow must flatten with pressure ratio -- the feature that
    makes pressure ratio the independent and flow the error."""
    m = turbine_map()
    rise_low = m.lookup(1.5, 1.0)["Wc"] - m.lookup(1.2, 1.0)["Wc"]
    rise_high = m.lookup(5.5, 1.0)["Wc"] - m.lookup(5.2, 1.0)["Wc"]
    assert rise_low > 0.0
    assert abs(rise_high) < 0.1 * rise_low


def test_map_scaling_moves_the_design_point():
    c = Compressor(compressor_map())
    raw = c.map.lookup(1.0, 3.0)
    c.scale_to_design((1.0, 3.0), wc_des=250.0, eff_des=0.9, pr_des=12.0)
    assert c.s_wc == pytest.approx(250.0 / raw["Wc"])
    assert c.s_eff == pytest.approx(0.9 / raw["eff"])
    assert c.s_pr == pytest.approx(11.0 / (raw["PR"] - 1.0))


# ==============================================================================
# integration: design a turbojet, then make the solver rediscover it
# ==============================================================================
PR_C, ETA_C, ETA_T, ETA_B, DP_B = 10.0, 0.85, 0.90, 0.99, 0.05
W_DES, N_DES, TT4, R_DES = 50.0, 10000.0, 1400.0, 3.0


@pytest.fixture(scope="module")
def turbojet():
    """Forward design pass, then the equivalent block diagram."""
    st2 = total_from_pT(101325.0, 288.15, w=W_DES)
    ideal = isentropic_total(st2, PR_C)
    ht3 = st2.ht + (ideal.ht - st2.ht) / ETA_C
    st3 = total_from_ph(st2.pt * PR_C, ht3, w=W_DES)
    P_c = W_DES * (ht3 - st2.ht)

    def burner_out(wf):
        hs = (
            W_DES * (st3.ht - float(GAS.h(T_DATUM, 0.0))) + wf * LHV_KEROSENE * ETA_B
        ) / (W_DES + wf)
        far = wf / W_DES
        return total_from_ph(
            st3.pt * (1 - DP_B), hs + float(GAS.h(T_DATUM, far)), far=far, w=W_DES + wf
        )

    wf = brentq(lambda w: burner_out(w).Tt - TT4, 0.01, 2.0, xtol=1e-13)
    st4 = burner_out(wf)

    def power(pr):
        return st4.w * (st4.ht - isentropic_total(st4, 1.0 / pr).ht) * ETA_T

    pr_t = brentq(lambda p: power(p) - P_c, 1.01, 6.0, xtol=1e-13)
    ht5 = st4.ht + (isentropic_total(st4, 1.0 / pr_t).ht - st4.ht) * ETA_T
    st5 = total_from_ph(st4.pt / pr_t, ht5, far=st4.far, w=st4.w)
    sonic = static_from_mach(st5, 1.0, w=st5.w)
    area = st5.w / (sonic.rho * sonic.v)

    sys = System(algebraic_solver=EngineLoopSolver())
    alt = sys.add(Constant(0.0, name="alt"))
    mach = sys.add(Constant(0.0, name="mach"))
    fuel = sys.add(Constant(wf, name="wf"))
    fc = sys.add(FlightCondition(name="fc"))
    bw = sys.add(Balance(W_DES, gain=W_DES, name="bal_W"))
    br = sys.add(Balance(R_DES, gain=-4.0, name="bal_R"))
    bp = sys.add(Balance(pr_t, gain=2.0, name="bal_PR"))
    inlet = sys.add(Inlet(ram_recovery=1.0, name="inlet"))
    comp = sys.add(Compressor(compressor_map(), name="comp"))
    comp.scale_to_design(
        (1.0, R_DES),
        wc_des=corrected_flow(W_DES, st2.Tt, st2.pt),
        nc_des=N_DES,
        Tt_des=st2.Tt,
        eff_des=ETA_C,
        pr_des=PR_C,
    )
    burn = sys.add(Burner(efficiency=ETA_B, dp_frac=DP_B, name="burn"))
    turb = sys.add(Turbine(turbine_map(), name="turb"))
    turb.scale_to_design(
        (pr_t, 1.0),
        wc_des=corrected_flow(st4.w, st4.Tt, st4.pt),
        nc_des=N_DES,
        Tt_des=st4.Tt,
        eff_des=ETA_T,
    )
    noz = sys.add(Nozzle(area=area, cfg=1.0, name="noz"))
    shaft = sys.add(Shaft(20.0, N_DES, 2, signs=[1.0, -1.0], name="shaft"))

    sys.connect(alt, 0, fc, 0)
    sys.connect(mach, 0, fc, 1)
    sys.connect(bw, 0, inlet, 0)
    sys.connect(fc, 3, inlet, 1)
    sys.connect(fc, 2, inlet, 2)
    sys.connect(fc, 4, inlet, 3)
    sys.connect(mach, 0, inlet, 4)
    for i in range(4):
        sys.connect(inlet, i, comp, i)
        sys.connect(comp, i, burn, i)
        sys.connect(burn, i, turb, i)
        sys.connect(turb, i, noz, i)
    sys.connect(shaft, 0, comp, 4)
    sys.connect(br, 0, comp, 5)
    sys.connect(fuel, 0, burn, 4)
    sys.connect(shaft, 0, turb, 4)
    sys.connect(bp, 0, turb, 5)
    sys.connect(fc, 0, noz, 4)
    sys.connect(turb, 4, shaft, 0)
    sys.connect(comp, 4, shaft, 1)
    sys.connect(comp, 5, br, 1)
    sys.connect(turb, 5, bp, 1)
    sys.connect(noz, 1, bw, 1)
    sys.compile()
    seed_algebraic_loops(sys)

    design = {
        "pr_t": pr_t,
        "wf": wf,
        "Tt3": st3.Tt,
        "Tt4": st4.Tt,
        "Tt5": st5.Tt,
        "area": area,
    }
    blocks = {
        "sys": sys,
        "bw": bw,
        "br": br,
        "bp": bp,
        "comp": comp,
        "burn": burn,
        "turb": turb,
        "noz": noz,
    }
    x = steady_state(sys, np.array([N_DES]), tol=1e-2)
    out = sys.output(0.0, x)
    return design, blocks, x, out


def read(blocks, out, blk, port):
    sys = blocks["sys"]
    return out[sys.blocks_spec[blocks[blk]].output_index[port]]


def test_turbojet_recovers_its_design_shaft_speed(turbojet):
    _, _, x, _ = turbojet
    assert x[0] == pytest.approx(N_DES, rel=1e-8)


@pytest.mark.parametrize(
    "blk, port, key",
    [
        ("bw", 0, None),
        ("br", 0, None),
        ("bp", 0, "pr_t"),
        ("comp", 1, "Tt3"),
        ("burn", 1, "Tt4"),
        ("turb", 1, "Tt5"),
    ],
)
def test_turbojet_recovers_every_design_unknown(turbojet, blk, port, key):
    design, blocks, _, out = turbojet
    want = {"bw": W_DES, "br": R_DES}.get(blk) if key is None else design[key]
    assert read(blocks, out, blk, port) == pytest.approx(want, rel=1e-8)


def test_turbojet_matching_conditions_are_all_satisfied(turbojet):
    _, blocks, _, out = turbojet
    for blk, port in (("comp", 5), ("turb", 5), ("noz", 1)):
        assert abs(read(blocks, out, blk, port)) < 1e-9


def test_turbojet_shaft_power_balances(turbojet):
    _, blocks, x, _ = turbojet
    assert abs(blocks["sys"].derivative(0.0, x)[0]) < 1e-2  # rpm/s


def test_turbojet_produces_plausible_thrust(turbojet):
    _, blocks, _, out = turbojet
    thrust = read(blocks, out, "noz", 0)
    assert 20e3 < thrust < 80e3  # kN-class turbojet at sea-level static


def test_turbojet_nozzle_is_choked(turbojet):
    _, blocks, _, out = turbojet
    assert read(blocks, out, "noz", 5) == pytest.approx(1.0, rel=1e-9)
