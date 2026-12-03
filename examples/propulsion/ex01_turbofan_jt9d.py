"""
Two-spool unmixed turbofan, sized at the JT9D design point.

Two computations of the same engine, which have to agree.

The first is a *forward design pass*: pure thermodynamics out of
`blocksim.thermo`, walking station by station with the component pressure
ratios and efficiencies of the Pratt & Whitney JT9D as tabulated by
Sielemann et al., "The Jet Propulsion Library" (Modelica 2017), tables
1-6. Nothing iterates; each station follows from the one before it. It
ends by sizing the two nozzle throats to pass exactly the flows the cycle
produced, and by computing the four map scale factors per component.

The second is the *block diagram*: eighteen blocks and seven `Balance`
independents, closed by a Newton solve on seven flow mismatches, with the
two shaft speeds found by `steady_state` driving dN/dt to zero. It is told
none of the design pass's answers -- only the scale factors and the nozzle
areas, which is what an engine's hardware is -- and has to rediscover the
flow, the bypass ratio, three R-lines, two turbine pressure ratios and both
spool speeds.

They agree to about 1e-12 relative.

Two caveats worth reading before believing any number here:

*The maps are synthetic.* `compressor_map()` and `turbine_map()` have the
right shape but are not the JT9D's data, which is not open. Scaling them to
the design point makes the design point right by construction; it does not
make the *off*-design behaviour right. Swap in real maps before trusting a
throttle line.

*The cycle is the simple one.* No bleed, no turbine cooling, no power
extraction, no inlet or duct losses beyond the two modelled here. That is
why the design pass lands near 237 kN against the paper's 223 kN, about 6%
high -- the missing losses all subtract. The agreement that this example
actually demonstrates is between its own two computations, which is a test
of the solver architecture, not of the engine data.
"""

import numpy as np
from scipy.optimize import brentq

from blocksim import (
    Balance,
    Burner,
    Compressor,
    Constant,
    Duct,
    EngineLoopSolver,
    FlightCondition,
    Inlet,
    Nozzle,
    Shaft,
    Splitter,
    System,
    Turbine,
    compressor_map,
    turbine_map,
    seed_algebraic_loops,
    static_from_mach,
    isentropic_total,
    total_from_ph,
    total_from_pT,
    static_from_ps,
    steady_state,
    DRY_AIR,
)
from blocksim.thermo import corrected_flow

gas = DRY_AIR
LHV, ETA_B, DP_B, T_DATUM = 43.031e6, 0.995, 0.05, 298.15

# JT9D design point, Sielemann et al. 2017 tables 1-6
W_DES, BPR = 698.0, 5.2751
PR_FAN, EFF_FAN = 1.60306, 0.9038
PR_LPC, EFF_LPC = 2.25, 0.86575
PR_HPC, EFF_HPC = 5.67905, 0.862469
EFF_HPT, N_HP = 0.91445, 8000.0
EFF_LPT, N_LP = 0.9288, 3750.0
TIT = 1260.0 + 273.15
PS_AMB = 101325.0
R_DES = 3.0


def compress(st, pr, eff, w=None):
    ideal = isentropic_total(st, pr, gas=gas)
    ht = st.ht + (ideal.ht - st.ht) / eff
    out = total_from_ph(st.pt * pr, ht, far=st.far, w=st.w if w is None else w, gas=gas)
    return out, (st.w if w is None else w) * (ht - st.ht)


# ---------------------------------------------------------------- design pass
st2 = total_from_pT(PS_AMB, 288.15 + 15.0, w=W_DES)
st13, P_fan = compress(st2, PR_FAN, EFF_FAN)
W_core, W_byp = W_DES / (1.0 + BPR), W_DES * BPR / (1.0 + BPR)
st13_core = total_from_pT(st13.pt, st13.Tt, w=W_core, gas=gas)
st13_byp = total_from_pT(st13.pt, st13.Tt, w=W_byp, gas=gas)
P_fan_core = W_core * (st13.ht - st2.ht)
P_fan_byp = W_byp * (st13.ht - st2.ht)
st25, P_lpc = compress(st13_core, PR_LPC, EFF_LPC)
st3, P_hpc = compress(st25, PR_HPC, EFF_HPC)
print(f"fan   PR={PR_FAN} Tt13={st13.Tt:6.1f} K  P={P_fan / 1e6:7.3f} MW")
print(f"core  W={W_core:6.2f}  bypass W={W_byp:6.2f}")
print(f"LPC   PR={PR_LPC} Tt25={st25.Tt:6.1f} K  P={P_lpc / 1e6:7.3f} MW")
print(f"HPC   PR={PR_HPC} Tt3 ={st3.Tt:6.1f} K  P={P_hpc / 1e6:7.3f} MW")
print(f"OPR   {st3.pt / st2.pt:.2f}")


def burner_out(wf):
    far = wf / W_core
    hs_in = st3.ht - float(gas.h(T_DATUM, 0.0))
    hs = (W_core * hs_in + wf * LHV * ETA_B) / (W_core + wf)
    return total_from_ph(
        st3.pt * (1 - DP_B),
        hs + float(gas.h(T_DATUM, far)),
        far=far,
        w=W_core + wf,
        gas=gas,
    )


WF = brentq(lambda wf: burner_out(wf).Tt - TIT, 0.5, 4.0, xtol=1e-13)
st4 = burner_out(WF)
print(f"burner Wf={WF:.4f} kg/s FAR={st4.far:.5f} Tt4={st4.Tt:.1f} K")


def expand_to_power(st, eff, target):
    def power(pr):
        ideal = isentropic_total(st, 1.0 / pr, gas=gas)
        return st.w * (st.ht - ideal.ht) * eff

    pr = brentq(lambda p: power(p) - target, 1.001, 20.0, xtol=1e-13)
    ideal = isentropic_total(st, 1.0 / pr, gas=gas)
    ht = st.ht + (ideal.ht - st.ht) * eff
    return pr, total_from_ph(st.pt / pr, ht, far=st.far, w=st.w, gas=gas)


PR_HPT, st45 = expand_to_power(st4, EFF_HPT, P_hpc)
PR_LPT, st5 = expand_to_power(st45, EFF_LPT, P_fan_core + P_fan_byp + P_lpc)
print(f"HPT   PR={PR_HPT:.4f} Tt45={st45.Tt:6.1f} K")
print(f"LPT   PR={PR_LPT:.4f} Tt5 ={st5.Tt:6.1f} K  pt5={st5.pt / 1e5:.3f} bar")

# nozzles sized to pass exactly the design flows
byp_duct_dp = 0.02
st17 = total_from_pT(st13_byp.pt * (1 - byp_duct_dp), st13_byp.Tt, w=W_byp, gas=gas)


def size_nozzle(st):
    sonic = static_from_mach(st, 1.0, w=st.w, gas=gas)
    if sonic.ps > PS_AMB:
        area = st.w / (sonic.rho * sonic.v)
        return area, st.w * sonic.v + (sonic.ps - PS_AMB) * area, True
    ex = static_from_ps(st, PS_AMB, w=st.w, gas=gas)
    return st.w / (ex.rho * ex.v), st.w * ex.v, False


A_CORE, FG_CORE, CH_C = size_nozzle(st5)
A_BYP, FG_BYP, CH_B = size_nozzle(st17)
print(f"core nozzle  A={A_CORE:.5f} m^2 choked={CH_C} Fg={FG_CORE / 1e3:7.2f} kN")
print(f"byp  nozzle  A={A_BYP:.5f} m^2 choked={CH_B} Fg={FG_BYP / 1e3:7.2f} kN")
print(
    f"\nNET THRUST  {(FG_CORE + FG_BYP) / 1e3:.1f} kN   "
    f"(paper: 223 kN)   TSFC={WF * 3600 / ((FG_CORE + FG_BYP) / 1e3):.2f} kg/(h kN)"
)

# --------------------------------------------------------------- the diagram
WC2 = corrected_flow(W_DES, st2.Tt, st2.pt)
WC13 = corrected_flow(W_core, st13.Tt, st13.pt)
WC25 = corrected_flow(W_core, st25.Tt, st25.pt)
WC4 = corrected_flow(st4.w, st4.Tt, st4.pt)
WC45 = corrected_flow(st45.w, st45.Tt, st45.pt)

sys = System(algebraic_solver=EngineLoopSolver())
alt = sys.add(Constant(0.0, name="alt"))
mach = sys.add(Constant(0.0, name="mach"))
wf = sys.add(Constant(WF, name="wf"))
fc = sys.add(FlightCondition(dT_isa=15.0, name="fc"))

bw = sys.add(Balance(W_DES, gain=W_DES, name="bal_W"))
brf = sys.add(Balance(R_DES, gain=-4.0, name="bal_Rfan"))
brl = sys.add(Balance(R_DES, gain=-4.0, name="bal_Rlpc"))
brh = sys.add(Balance(R_DES, gain=-4.0, name="bal_Rhpc"))
bph = sys.add(Balance(PR_HPT, gain=2.0, name="bal_PRhpt"))
bpl = sys.add(Balance(PR_LPT, gain=2.0, name="bal_PRlpt"))
bb = sys.add(Balance(BPR, gain=-BPR, name="bal_BPR"))

inlet = sys.add(Inlet(ram_recovery=1.0, name="inlet"))
fan = sys.add(Compressor(compressor_map(), name="fan"))
fan.scale_to_design(
    (1.0, R_DES), wc_des=WC2, nc_des=N_LP, Tt_des=st2.Tt, eff_des=EFF_FAN, pr_des=PR_FAN
)
split = sys.add(Splitter(name="split"))
lpc = sys.add(Compressor(compressor_map(), name="lpc"))
lpc.scale_to_design(
    (1.0, R_DES),
    wc_des=WC13,
    nc_des=N_LP,
    Tt_des=st13.Tt,
    eff_des=EFF_LPC,
    pr_des=PR_LPC,
)
hpc = sys.add(Compressor(compressor_map(), name="hpc"))
hpc.scale_to_design(
    (1.0, R_DES),
    wc_des=WC25,
    nc_des=N_HP,
    Tt_des=st25.Tt,
    eff_des=EFF_HPC,
    pr_des=PR_HPC,
)
burn = sys.add(Burner(efficiency=ETA_B, dp_frac=DP_B, name="burn"))
hpt = sys.add(Turbine(turbine_map(), name="hpt"))
hpt.scale_to_design(
    (PR_HPT, 1.0), wc_des=WC4, nc_des=N_HP, Tt_des=st4.Tt, eff_des=EFF_HPT
)
lpt = sys.add(Turbine(turbine_map(), name="lpt"))
lpt.scale_to_design(
    (PR_LPT, 1.0), wc_des=WC45, nc_des=N_LP, Tt_des=st45.Tt, eff_des=EFF_LPT
)
cnoz = sys.add(Nozzle(area=A_CORE, cfg=1.0, name="core_nozzle"))
bduct = sys.add(Duct(dp_frac=byp_duct_dp, name="byp_duct"))
bnoz = sys.add(Nozzle(area=A_BYP, cfg=1.0, name="byp_nozzle"))
hp = sys.add(Shaft(400.0, N_HP, 2, signs=[1.0, -1.0], name="hp_shaft"))
lp = sys.add(Shaft(2000.0, N_LP, 3, signs=[1.0, -1.0, -1.0], name="lp_shaft"))


def station(src, dst, src0=0, dst0=0):
    for i in range(4):
        sys.connect(src, src0 + i, dst, dst0 + i)


sys.connect(alt, 0, fc, 0)
sys.connect(mach, 0, fc, 1)
sys.connect(bw, 0, inlet, 0)
sys.connect(fc, 3, inlet, 1)
sys.connect(fc, 2, inlet, 2)
sys.connect(fc, 4, inlet, 3)
sys.connect(mach, 0, inlet, 4)
station(inlet, fan)
sys.connect(lp, 0, fan, 4)
sys.connect(brf, 0, fan, 5)
station(fan, split)
sys.connect(bb, 0, split, 4)
station(split, lpc)  # core side
sys.connect(lp, 0, lpc, 4)
sys.connect(brl, 0, lpc, 5)
station(lpc, hpc)
sys.connect(hp, 0, hpc, 4)
sys.connect(brh, 0, hpc, 5)
station(hpc, burn)
sys.connect(wf, 0, burn, 4)
station(burn, hpt)
sys.connect(hp, 0, hpt, 4)
sys.connect(bph, 0, hpt, 5)
station(hpt, lpt)
sys.connect(lp, 0, lpt, 4)
sys.connect(bpl, 0, lpt, 5)
station(lpt, cnoz)
sys.connect(fc, 0, cnoz, 4)
station(split, bduct, src0=4)  # bypass side
station(bduct, bnoz)
sys.connect(fc, 0, bnoz, 4)

sys.connect(hpt, 4, hp, 0)
sys.connect(hpc, 4, hp, 1)
sys.connect(lpt, 4, lp, 0)
sys.connect(fan, 4, lp, 1)
sys.connect(lpc, 4, lp, 2)

sys.connect(fan, 5, brf, 1)
sys.connect(lpc, 5, brl, 1)
sys.connect(hpc, 5, brh, 1)
sys.connect(hpt, 5, bph, 1)
sys.connect(lpt, 5, bpl, 1)
sys.connect(cnoz, 1, bw, 1)
sys.connect(bnoz, 1, bb, 1)

sys.compile()
print(
    f"\nplanted {seed_algebraic_loops(sys)} guesses; "
    f"loop sizes {[len(s.blocks) for s in sys.eval_plan if hasattr(s, 'blocks')]}"
)

x = steady_state(sys, np.array([N_HP, N_LP]), tol=5.0)
out = sys.output(0.0, x)


def rd(blk, port):
    return out[sys.blocks_spec[blk].output_index[port]]


print(f"\nsolved: N_hp={x[0]:.2f} (design {N_HP})  N_lp={x[1]:.2f} (design {N_LP})")
for label, got, want in [
    ("W", rd(bw, 0), W_DES),
    ("BPR", rd(bb, 0), BPR),
    ("R_fan", rd(brf, 0), R_DES),
    ("R_lpc", rd(brl, 0), R_DES),
    ("R_hpc", rd(brh, 0), R_DES),
    ("PR_hpt", rd(bph, 0), PR_HPT),
    ("PR_lpt", rd(bpl, 0), PR_LPT),
    ("Tt3", rd(hpc, 1), st3.Tt),
    ("Tt4", rd(burn, 1), st4.Tt),
    ("Tt5", rd(lpt, 1), st5.Tt),
]:
    print(
        f"  {label:8s} = {got:12.5f}   design {want:12.5f}   "
        f"rel {abs(got - want) / abs(want):.2e}"
    )
fg = rd(cnoz, 0) + rd(bnoz, 0)
print(f"  thrust   = {fg / 1e3:.3f} kN   design {(FG_CORE + FG_BYP) / 1e3:.3f} kN")
print(
    f"  max |flow error| = {max(abs(rd(b, 5)) for b in (fan, lpc, hpc, hpt, lpt)):.2e}"
)
print(f"  dN/dt            = {sys.derivative(0.0, x)} rpm/s")
