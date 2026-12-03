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

from blocksim import (
    AlgebraicGroup,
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
    Plenum,
    PowerOfftake,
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
from blocksim.propulsion import LHV_KEROSENE, T_DATUM
from blocksim.thermo import DRY_AIR, corrected_flow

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


# ==============================================================================
# secondary air: compressor bleed
# ==============================================================================
DESIGN_IN = [100.0, 288.15, 101325.0, 0.0, 8000.0, 3.0]


def bled_compressor(bleeds):
    c = Compressor(compressor_map(), bleeds=bleeds, name="c")
    c.scale_to_design((1.0, 3.0), wc_des=100.0, nc_des=8000.0, eff_des=0.86, pr_des=5.0)
    return c


def test_a_compressor_with_no_bleeds_has_the_ports_it_always_had():
    assert design_compressor().num_outputs == 8
    assert bled_compressor([(0.05, 1.0)]).num_outputs == 12
    assert bled_compressor([0.05, (0.02, 0.4)]).num_outputs == 16


def test_a_bleed_of_nothing_changes_nothing():
    """The zero-fraction path has to be exactly the unbled answer, or
    every cycle grows a small error the moment a port is declared."""
    plain = design_compressor().output(0.0, DESIGN_IN)
    bled = bled_compressor([(0.0, 0.5)]).output(0.0, DESIGN_IN)
    assert np.allclose(bled[:8], plain, rtol=0.0, atol=0.0)


def test_a_bleed_takes_its_flow_out_of_the_exit():
    out = bled_compressor([0.05, (0.02, 0.4)]).output(0.0, DESIGN_IN)
    assert out[8] == pytest.approx(5.0)
    assert out[12] == pytest.approx(2.0)
    assert out[0] + out[8] + out[12] == pytest.approx(100.0, rel=1e-14)


def test_an_exit_bleed_leaves_at_the_exit_conditions():
    out = bled_compressor([(0.05, 1.0)]).output(0.0, DESIGN_IN)
    assert out[9] == pytest.approx(out[1], rel=1e-12)  # Tt
    assert out[10] == pytest.approx(out[2], rel=1e-12)  # pt


def test_an_inlet_bleed_leaves_at_the_inlet_conditions():
    out = bled_compressor([(0.05, 0.0)]).output(0.0, DESIGN_IN)
    assert out[9] == pytest.approx(288.15, rel=1e-9)
    assert out[10] == pytest.approx(101325.0, rel=1e-12)


def test_an_interstage_bleed_lies_between_the_two():
    out = bled_compressor([(0.05, 0.5)]).output(0.0, DESIGN_IN)
    assert 288.15 < out[9] < out[1]
    assert 101325.0 < out[10] < out[2]


def test_the_bleed_energy_balance_closes_across_every_port():
    """Flow in times enthalpy in, plus the work put in, equals what
    leaves through the exit and through every bleed. Written this way the
    linear interpolation of `work_frac` is not an approximation of the
    balance -- it is exact in it."""
    c = bled_compressor([(0.05, 0.35), (0.02, 0.8)])
    out = c.output(0.0, DESIGN_IN)
    in_state = total_from_pT(101325.0, 288.15, w=100.0)

    leaving = out[0] * float(GAS.h(out[1], out[3]))
    for base in (8, 12):
        leaving += out[base] * float(GAS.h(out[base + 1], out[base + 3]))
    assert in_state.w * in_state.ht + out[4] == pytest.approx(leaving, rel=1e-12)


def test_air_taken_further_along_costs_more_work():
    """A port at the inlet is free; one at the exit is charged the whole
    rise. This is the only reason to model where a bleed is tapped."""
    powers = [
        bled_compressor([(0.05, f)]).output(0.0, DESIGN_IN)[4]
        for f in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    assert all(b > a for a, b in zip(powers, powers[1:]))
    assert powers[-1] == pytest.approx(design_compressor().output(0.0, DESIGN_IN)[4])


def test_a_bled_compressor_still_matches_on_what_enters_it():
    """The map is drawn against inlet corrected flow, and bleed happens
    behind it -- so the matching condition must not move."""
    plain = design_compressor().output(0.0, DESIGN_IN)
    bled = bled_compressor([(0.08, 0.5)]).output(0.0, DESIGN_IN)
    assert bled[5] == pytest.approx(plain[5], rel=1e-14)
    assert bled[6] == pytest.approx(plain[6], rel=1e-14)


def test_a_bare_fraction_means_a_port_at_the_exit():
    assert bled_compressor([0.05]).bleeds == ((0.05, 1.0),)


def test_bleeds_that_take_the_whole_flow_are_refused():
    with pytest.raises(ValueError, match="leaving nothing"):
        Compressor(compressor_map(), bleeds=[0.6, 0.5])


def test_a_bleed_port_outside_the_machine_is_refused():
    with pytest.raises(ValueError, match="between 0"):
        Compressor(compressor_map(), bleeds=[(0.05, 1.5)])
    with pytest.raises(ValueError, match="not be negative"):
        Compressor(compressor_map(), bleeds=[(-0.05, 0.5)])


# ==============================================================================
# secondary air: turbine cooling
# ==============================================================================
COOLANT = total_from_pT(25e5, 700.0, w=2.0)


def cooled_turbine(cooling):
    t = Turbine(turbine_map(), cooling=cooling, name="t")
    st = total_from_pT(20e5, 1500.0, far=0.025, w=30.0)
    t.scale_to_design(
        (2.5, 1.0),
        wc_des=corrected_flow(st.w, st.Tt, st.pt),
        nc_des=8000.0 / math.sqrt(st.Tt / 288.15),
        eff_des=0.90,
    )
    return t, st


def turbine_input(st, *coolants):
    u = [st.w, st.Tt, st.pt, st.far, 8000.0, 2.5]
    for c in coolants:
        u += [c.w, c.Tt, c.pt, c.far]
    return u


def test_a_turbine_grows_a_station_of_inputs_per_coolant_stream():
    assert cooled_turbine(())[0].num_inputs == 6
    assert cooled_turbine([0.0])[0].num_inputs == 10
    assert cooled_turbine([0.0, 1.0])[0].num_inputs == 14


def test_an_integer_means_that_many_streams_doing_no_work():
    assert cooled_turbine(2)[0].cooling == (0.0, 0.0)


def test_coolant_leaves_with_the_flow():
    t, st = cooled_turbine([0.0])
    assert t.output(0.0, turbine_input(st, COOLANT))[0] == pytest.approx(32.0)


def test_coolant_that_does_no_work_adds_no_power():
    """Air dumped behind the last rotor is carried out and nothing more.
    Its power contribution has to be exactly zero, not nearly."""
    plain, st = cooled_turbine(())
    cooled, _ = cooled_turbine([0.0])
    assert cooled.output(0.0, turbine_input(st, COOLANT))[4] == pytest.approx(
        plain.output(0.0, turbine_input(st))[4], rel=1e-14
    )


def test_coolant_that_expands_through_the_machine_adds_power():
    _, st = cooled_turbine(())
    powers = [
        cooled_turbine([f])[0].output(0.0, turbine_input(st, COOLANT))[4]
        for f in (0.0, 0.5, 1.0)
    ]
    assert powers[0] < powers[1] < powers[2]


def test_the_cooling_energy_balance_closes():
    t, st = cooled_turbine([0.0, 1.0])
    out = t.output(0.0, turbine_input(st, COOLANT, COOLANT))
    arriving = st.w * st.ht + 2.0 * COOLANT.w * COOLANT.ht
    leaving = out[0] * float(GAS.h(out[1], out[3])) + out[4]
    assert arriving == pytest.approx(leaving, rel=1e-12)


def test_coolant_cools_the_exit_and_dilutes_the_fuel_air_ratio():
    plain, st = cooled_turbine(())
    cooled, _ = cooled_turbine([0.0])
    hot = plain.output(0.0, turbine_input(st))
    mixed = cooled.output(0.0, turbine_input(st, COOLANT))
    assert mixed[1] < hot[1]
    assert mixed[3] < hot[3] == pytest.approx(0.025)
    # fuel is conserved: the same fuel, spread over more air
    assert mixed[0] * mixed[3] / (1.0 + mixed[3]) == pytest.approx(
        hot[0] * hot[3] / (1.0 + hot[3]), rel=1e-12
    )


def test_a_cooled_turbine_still_matches_on_the_main_flow():
    plain, st = cooled_turbine(())
    cooled, _ = cooled_turbine([0.5])
    assert cooled.output(0.0, turbine_input(st, COOLANT))[5] == pytest.approx(
        plain.output(0.0, turbine_input(st))[5], rel=1e-14
    )


def test_an_unconnected_coolant_port_is_no_coolant():
    """Cooling wired but not yet driven must not perturb the cycle: the
    all-zero station is an unconnected wire, and reads as one."""
    plain, st = cooled_turbine(())
    cooled, _ = cooled_turbine([1.0])
    dry = total_from_pT(1.0, 288.15, w=0.0)
    assert np.allclose(
        cooled.output(0.0, turbine_input(st, dry)),
        plain.output(0.0, turbine_input(st)),
        rtol=0.0,
        atol=0.0,
    )


def test_a_cooling_work_fraction_outside_the_expansion_is_refused():
    with pytest.raises(ValueError, match="between 0"):
        Turbine(turbine_map(), cooling=[1.2])


# ==============================================================================
# shaft power extraction
# ==============================================================================
def test_an_offtake_gives_the_shaft_a_negative_power():
    """So it wires into a `Shaft` port the same way a turbine does."""
    assert PowerOfftake().output(0.0, [8000.0, 100e3])[0] == pytest.approx(-100e3)


def test_the_gearbox_costs_the_shaft_what_it_loses():
    off = PowerOfftake(efficiency=0.9)
    assert off.output(0.0, [8000.0, 90e3])[0] == pytest.approx(-100e3)


def test_the_constant_load_and_the_demanded_one_add():
    off = PowerOfftake(power=50e3)
    assert off.output(0.0, [8000.0, 30e3])[0] == pytest.approx(-80e3)


def test_offtake_torque_is_the_power_over_the_speed():
    off = PowerOfftake()
    power, torque = off.output(0.0, [8000.0, 100e3])
    assert torque == pytest.approx(power / (8000.0 * 2.0 * math.pi / 60.0))


def test_an_offtake_reads_the_speed_only_for_the_torque():
    """The load is a load whatever the spool is doing, and saying so is
    what keeps an offtake out of a loop through the shaft speed."""
    assert np.array_equal(
        PowerOfftake().feedthrough_pattern(),
        np.array([[False, True], [True, True]]),
    )


def test_an_impossible_gearbox_is_refused():
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="efficiency"):
            PowerOfftake(efficiency=bad)


def test_an_offtake_slows_a_balanced_spool():
    """A spool whose turbine exactly feeds its compressor holds speed;
    hang a generator on it and it comes down."""
    shaft = Shaft(inertia=50.0, N0=8000.0, n_powers=3, signs=[1.0, -1.0, 1.0])
    assert shaft.derivative(0.0, [8000.0], [4e6, 4e6, 0.0])[0] == pytest.approx(0.0)
    drawn = PowerOfftake(power=200e3).output(0.0, [8000.0, 0.0])[0]
    assert shaft.derivative(0.0, [8000.0], [4e6, 4e6, drawn])[0] < 0.0


# ==============================================================================
# the other way to close an engine: intercomponent volumes
# ==============================================================================
def plenum_and_nozzle(volume=0.05, w_in=30.0, Tt_in=900.0, area=0.05):
    """Flow into a plenum, out through a choked nozzle, and nothing to
    make the two agree except the volume between them filling up."""
    system = System()
    supply = system.add(Constant([w_in, Tt_in, 5e5, 0.0], name="supply"))
    plenum = system.add(Plenum(volume, 4e5, Tt_in, name="V"))
    nozzle = system.add(Nozzle(area=area, cfg=1.0, name="noz"))
    ambient = system.add(Constant(101325.0, name="pamb"))
    heat = system.add(Constant(0.0, name="Q"))

    for port in range(4):
        system.connect(supply, port, plenum, port)
        system.connect(plenum, port, nozzle, port)
    system.connect(nozzle, 6, plenum, 4)  # W_pass back as the flow leaving
    system.connect(heat, 0, plenum, 5)
    system.connect(ambient, 0, nozzle, 4)
    return system.compile(), plenum, nozzle


def test_a_plenum_starts_where_it_was_put():
    p = Plenum(0.05, 4e5, 900.0)
    W, Tt, pt, far = p.output(0.0, p.x0, [0.0, 0.0, 0.0, 0.0, 7.0, 0.0])
    assert (Tt, pt, far) == pytest.approx((900.0, 4e5, 0.0))
    assert W == 7.0  # whatever downstream is taking, passed through


def test_a_plenum_fills_when_more_arrives_than_leaves():
    p = Plenum(0.05, 4e5, 900.0)
    filling = p.derivative(0.0, p.x0, [40.0, 900.0, 5e5, 0.0, 30.0, 0.0])
    assert filling[0] == pytest.approx(10.0)
    emptying = p.derivative(0.0, p.x0, [20.0, 900.0, 5e5, 0.0, 30.0, 0.0])
    assert emptying[0] == pytest.approx(-10.0)


def test_a_plenum_reports_only_the_flow_as_feedthrough():
    """The whole point: the pressure and temperature it hands downstream
    are states, so nothing downstream can be simultaneous with it."""
    pattern = Plenum(0.05, 4e5, 900.0).feedthrough_pattern()
    assert pattern[0, 4] and pattern.sum() == 1


def test_a_plenum_and_a_nozzle_close_without_an_algebraic_loop():
    """The same continuity that needs a `Balance` and a Newton solve in
    the constant-mass-flow cycle, closed here by a state -- and it only
    opens because both blocks declare feedthrough per port."""
    system, _, _ = plenum_and_nozzle()
    assert [s for s in system.eval_plan if isinstance(s, AlgebraicGroup)] == []


def test_a_settled_plenum_passes_exactly_what_it_is_given():
    """Continuity, arrived at rather than imposed. And the temperature
    settles at the inlet total temperature, which is the adiabatic
    steady state of the energy equation."""
    system, plenum, _ = plenum_and_nozzle()
    result = Simulator(system, method="BDF", rtol=1e-10, atol=1e-10).run(0.0, 5.0)
    index = system.blocks_spec[plenum].output_index
    assert result.y[index[0], -1] == pytest.approx(30.0, rel=1e-7)
    assert result.y[index[1], -1] == pytest.approx(900.0, rel=1e-7)


def test_the_settled_pressure_is_the_one_that_passes_that_flow():
    """Checked against the nozzle equation solved directly, which is a
    different computation from integrating to it."""
    system, plenum, nozzle = plenum_and_nozzle()
    result = Simulator(system, method="BDF", rtol=1e-10, atol=1e-10).run(0.0, 5.0)
    settled = result.y[system.blocks_spec[plenum].output_index[2], -1]

    def passes(pt):
        state = total_from_pT(pt, 900.0, w=30.0)
        exit_state, _ = nozzle.exit_state(state, 101325.0)
        return exit_state.rho * exit_state.v * nozzle.area - 30.0

    assert settled == pytest.approx(brentq(passes, 1.2e5, 50e5, xtol=1e-9), rel=1e-6)


def test_a_bigger_plenum_takes_longer_to_fill():
    """Which is the cost of the method: the volume is a real time
    constant, and a small one is a stiff state."""
    times = []
    for volume in (0.02, 0.2):
        system, plenum, _ = plenum_and_nozzle(volume=volume)
        result = Simulator(system, method="BDF", rtol=1e-9, atol=1e-9).run(0.0, 5.0)
        index = system.blocks_spec[plenum].output_index[2]
        final = result.y[index, -1]
        start = result.y[index, 0]
        reached = np.argmax(
            np.abs(result.y[index, :] - start) > 0.9 * abs(final - start)
        )
        times.append(result.t[reached])
    assert times[1] > 3.0 * times[0]


def test_heating_a_sealed_plenum_raises_its_temperature():
    """With no flow the energy equation is just `m cv dT/dt = Q`, and
    `cv` is the real one at that temperature, not a constant."""
    p = Plenum(0.05, 4e5, 900.0)
    rate = p.derivative(0.0, p.x0, [0.0, 0.0, 0.0, 0.0, 0.0, 1e5])
    mass = p.x0[0]
    assert rate[0] == 0.0
    assert rate[1] == pytest.approx(1e5 / (mass * float(GAS.cv(900.0, 0.0))), rel=1e-12)


def test_a_plenum_tracks_the_fuel_air_ratio_of_what_fills_it():
    """Fuel and air are carried separately, so a clean plenum filled with
    burnt gas takes on its composition rather than jumping to it."""
    p = Plenum(0.05, 4e5, 900.0)
    rate = p.derivative(0.0, p.x0, [1.0, 900.0, 5e5, 0.02, 1.0, 0.0])
    assert rate[2] == pytest.approx(0.02 / 1.02, rel=1e-12)

    # once it is at that ratio, in and out cancel and it stops moving
    at_ratio = np.array([p.x0[0], 900.0, p.x0[0] * 0.02 / 1.02])
    assert p.derivative(0.0, at_ratio, [1.0, 900.0, 5e5, 0.02, 1.0, 0.0])[2] == (
        pytest.approx(0.0, abs=1e-15)
    )


def test_a_plenum_refuses_a_size_of_nothing():
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="volume must be positive"):
            Plenum(bad, 4e5, 900.0)
