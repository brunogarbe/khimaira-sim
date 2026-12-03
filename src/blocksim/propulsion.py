"""
Gas-turbine cycle components: enough to close a two-spool turbofan.

Architecture
------------
This follows the NPSS / T-MATS **causal** pattern rather than Modelica's
acausal one, because blocksim is a causal signal-flow simulator and because
NPSS solves engines the same way blocksim already solves algebraic loops --
Newton iteration on a set of guessed independents until a set of physical
mismatches goes to zero.

**Flow stations are four-wide signal bundles**, `(W, Tt, pt, FAR)`: mass
flow, total temperature, total pressure, fuel-air ratio. `PortBundle`
slicing wires a whole station in one line,

    inlet[0:4] >> fan[0:4]

so a station reads as one connection even though it is four signals. The
thermodynamics behind those four numbers is in `blocksim.thermo`, which is
where the entropy-function machinery lives; nothing in this module assumes
a constant gamma.

**Two kinds of unknown, closed two different ways.** Shaft speeds are
continuous states, so a transient run just integrates them and a
steady-state run is `analysis.steady_state()` driving dN/dt to zero. Flow
unknowns -- the inlet flow, each compressor's R-line, each turbine's
pressure ratio, the bypass ratio -- are not states; they are guesses that
must satisfy a matching condition right now. Those become `Balance` blocks
closing an algebraic loop, which is exactly NPSS's independent/dependent
pairing. For an unmixed two-spool turbofan the count works out at seven of
each:

    independents            dependents (relative errors driven to zero)
    ------------            ------------------------------------------
    inlet flow              fan flow mismatch
    fan R-line              LPC flow mismatch
    LPC R-line              HPC flow mismatch
    HPC R-line              HPT flow mismatch
    HPT pressure ratio      LPT flow mismatch
    LPT pressure ratio      core nozzle flow mismatch
    bypass ratio            bypass nozzle flow mismatch

Every component reports its mismatch as a *relative* error so that all
seven residuals are O(1) regardless of whether the quantity is a pressure
in pascals or an efficiency -- scaling the residual vector is most of what
makes a Newton solve on an engine converge at all.

On the maps
-----------
`compressor_map()` and `turbine_map()` here are **synthetic**. They have the
right shape -- R-lines that avoid vertical tangents, a turbine that chokes,
efficiency islands -- and they let the components be tested and an engine be
closed, but they are not any real machine's data and no cycle built on them
should be read as a prediction of a real engine. Swapping in real maps means
handing `Compressor`/`Turbine` a `MapTable` built from that data; nothing
else changes.
"""

import math

import numpy as np

from .atmosphere import standard_atmosphere
from .core import Block, ScaledAlgebraicSolver
from .table import MapTable
from .thermo import (
    DRY_AIR,
    P_REF,
    T_REF,
    TotalState,
    isentropic_total,
    static_from_mach,
    static_from_ps,
    total_from_ph,
    total_from_static_mach,
)

__all__ = [
    "Balance",
    "Burner",
    "Compressor",
    "Duct",
    "EngineLoopSolver",
    "FlightCondition",
    "Inlet",
    "Nozzle",
    "Plenum",
    "PowerOfftake",
    "STATION",
    "STATION_UNITS",
    "Shaft",
    "Splitter",
    "Turbine",
    "compressor_map",
    "seed_algebraic_loops",
    "station_ports",
    "turbine_map",
]

#: the four signals that make up a flow station, in port order
#: Flow-station component order: mass flow, total temperature, total pressure, fuel-air ratio.
STATION = ("W", "Tt", "pt", "FAR")
#: Units corresponding to STATION are kg/s, K, Pa, and dimensionless.
STATION_UNITS = ("kg/s", "K", "Pa", None)

#: lower heating value of kerosene, J/kg
LHV_KEROSENE = 43.031e6

#: datum for the burner's energy balance; see `Burner`
T_DATUM = 298.15


def station_ports(prefix="", suffix=""):
    """Port metadata for one flow station: [(name, unit), ...]."""
    return [(f"{prefix}{n}{suffix}", u) for n, u in zip(STATION, STATION_UNITS)]


def _state_in(u, gas, off=0):
    """Read a flow station off four consecutive input ports, bounded.

    The bounds are not physics, they are what makes the loop solvable.
    blocksim solves an algebraic loop over *every* output of every block in
    it, so during a Newton step the station variables are free unknowns and
    the solver will happily propose a 7900 K compressor exit on its way to
    somewhere sensible. Unbounded, that overflows the property polynomial
    and takes the whole solve down; bounded, the component returns a
    finite, continuous answer the solver can step back from. The ceiling
    sits at the correlation's own limit, which is already above any station
    in a real cycle, so a converged answer never touches it.
    """
    w, Tt, pt, far = (float(u[off + i]) for i in range(4))
    Tt = min(max(Tt, gas.T_min), gas.T_max)
    pt = max(pt, 1.0)
    far = min(max(far, 0.0), 0.25)
    return TotalState(pt=pt, Tt=Tt, ht=float(gas.h(Tt, far)), far=far, w=w)


def _state_out(state):
    """Write a flow station as four output values."""
    return [state.w, state.Tt, state.pt, state.far]


def _h_at(gas, T, far):
    """Enthalpy at T, continued linearly above the correlation's ceiling.

    Matches what `GasModel.T_from_h(..., extend=True)` inverts, so capping
    an enthalpy at `_h_at(gas, t_max, far)` really does produce `t_max`
    back. Evaluating the polynomial itself at 3000 K would not: an
    eighth-order fit in T/1000 is meaningless a kelvin past where it was
    fitted, and enormous a few hundred past.
    """
    T = float(T)
    if T <= gas.T_max:
        return float(gas.h(T, far))
    return float(gas.h(gas.T_max, far)) + float(gas.cp(gas.T_max, far)) * (
        T - gas.T_max
    )


def _corrected(w, Tt, pt):
    """Corrected flow, guarding the degenerate pt = 0 of an uninitialised
    signal so the first solver iteration does not divide by zero."""
    if pt <= 0.0:
        return 0.0
    return w * math.sqrt(Tt / T_REF) / (pt / P_REF)


# ==============================================================================
# solver plumbing
# ==============================================================================
class Balance(Block):
    """One solver independent: guess a number, drive an error to zero.

    NPSS calls these independent/dependent pairs; this is the same thing
    expressed as a block. Port 0 is wired to the block's **own output**
    (automatically, in the constructor), and port 1 takes the error signal.
    The output map is then

        z_next = z + gain * error

    whose fixed point is exactly `error == 0`, so when blocksim's algebraic
    loop solver converges the group, the matching condition holds. The
    self-wire is what puts this block in the loop's strongly-connected
    component in the first place.

    guess : the starting value. It matters -- an engine balance has more
            than one mathematical root and only one physical one -- and it
            reaches the solver through `Block.initial_output()`, which
            `System.compile()` plants into the loop's warm start.
    gain  : residual scaling. The loop residual for this block is
            `gain * error`, so raise it for an error the solver is
            under-weighting and lower it for one that dominates.
    """

    def __init__(self, guess=1.0, gain=1.0, name=None, unit=None):
        self.guess = float(guess)
        self.gain = float(gain)
        super().__init__(
            num_inputs=2,
            num_outputs=1,
            name=name,
            inputs=[("z_self", unit), ("err", None)],
            outputs=[("z", unit)],
        )
        self[0] >> self[0]  # the self-wire that forms the loop

    def output(self, t, u):
        return np.array([u[0] + self.gain * u[1]])

    def initial_output(self):
        """The guess, planted into the loop's warm start by compile()."""
        return np.array([self.guess])


def seed_algebraic_loops(system):
    """Warm-start every algebraic loop from its blocks' initial guesses.

    Kept for the explicit call in engine scripts; `System.compile()`
    already does this, through the general `Block.initial_output()`
    hook that `Balance` implements. Calling it again after compile is
    harmless -- it re-plants the same values -- and it still returns
    how many blocks contributed.
    """
    return system.seed_algebraic_loops()


class EngineLoopSolver(ScaledAlgebraicSolver):
    """`ScaledAlgebraicSolver` tuned for an engine, plus engine advice.

    The numerics -- Picard propagation from the planted `Balance`
    guesses, then a Newton solve in relative terms -- are the core
    solver's; every physical loop needs them, and an engine is just
    where they were first forced. What is engine-specific is the tuning
    and what a failure means:

    * `sweeps`/`patience` are large because a turbofan's flow path is
      deep: each sweep carries the guessed operating point one component
      further along, and the middle passes are *worse* than the zeros
      they replaced, so a short patience abandons the run one pass
      before it lands.
    * `ftol` is a design-point tolerance rather than an inner-loop one.
      1e-6 relative on a pressure near 1e6 Pa is a pascal.
    * `patient_above` is zero, so the sweeps always get the full
      patience. An engine started from a seeded-but-unpropagated vector
      can look deceptively close in scaled terms while being nowhere
      near a physical operating point.

    The sweeps run undamped by default, because with the `Balance`
    guesses already planted the sweep is mostly *propagation*. `relax`
    below 1 damps them for a loop that oscillates instead.
    """

    def __init__(
        self,
        sweeps=60,
        relax=1.0,
        maxfev=4000,
        ftol=1e-6,
        xtol=1e-12,
        patience=15,
        patient_above=0.0,
        scale_floor=1.0,
    ):
        super().__init__(
            ftol=ftol,
            xtol=xtol,
            maxfev=maxfev,
            sweeps=sweeps,
            relax=relax,
            patience=patience,
            patient_above=patient_above,
            scale_floor=scale_floor,
        )

    def failure_message(self, norm, ier, msg):
        return (
            f"engine loop failed to converge (max relative residual "
            f"{norm:.3g} > {self.ftol:g}; ier={ier}): {msg.strip()}. "
            f"Check the Balance guesses -- an engine balance has "
            f"non-physical roots and reaching one usually means the "
            f"seed was on the wrong side of a choke or surge line."
        )


# ==============================================================================
# flight condition and inlet
# ==============================================================================
class FlightCondition(Block):
    """Ambient and free-stream total conditions from altitude and Mach.

    The ISA is carried up through the tropopause and both stratospheric
    lapse layers (to 32 km), rather than stopping at 20 km as
    `aerospace.StandardAtmosphere` does, and it takes a temperature offset
    so ISA+15 -- a common engine rating point, and the one the JT9D case
    uses -- is expressible. The offset shifts temperature only; the
    pressure column is the standard one, which is the usual convention for
    a "hot day" rating.

    Inputs  : altitude [m], Mach
    Outputs : ps_amb [Pa], Ts_amb [K], pt0 [Pa], Tt0 [K], v0 [m/s]
    """

    # base altitude, base temperature, lapse rate (K/m) per ISA layer
    _LAYERS = (
        (0.0, 288.15, -0.0065),
        (11000.0, 216.65, 0.0),
        (20000.0, 216.65, 0.001),
        (32000.0, 228.65, 0.0028),
    )
    _G = 9.80665
    _R = 287.05

    def __init__(self, dT_isa=0.0, gas=DRY_AIR, name=None):
        self.dT_isa = float(dT_isa)
        self.gas = gas
        super().__init__(
            name=name,
            inputs=[("alt", "m"), ("mach", None)],
            outputs=[
                ("ps_amb", "Pa"),
                ("Ts_amb", "K"),
                ("pt0", "Pa"),
                ("Tt0", "K"),
                ("v0", "m/s"),
            ],
        )

    def isa(self, alt):
        """Standard-day static pressure and temperature at `alt`, before
        the temperature offset is applied.

        The layered column lives in `blocksim.atmosphere` now -- it was
        the best of the three the library had grown, so it became the
        one. Same numbers, one place.
        """
        temperature, pressure, _, _ = standard_atmosphere(alt)
        return pressure, temperature

    def output(self, t, u):
        ps, Ts_std = self.isa(u[0])
        Ts = Ts_std + self.dT_isa
        mach = max(float(u[1]), 0.0)
        total = total_from_static_mach(ps, Ts, mach, gas=self.gas)
        v0 = mach * self.gas.sound_speed(Ts)
        return np.array([ps, Ts, total.pt, total.Tt, v0])


class Inlet(Block):
    """Ram compression and the drag of capturing the air.

    Total temperature is unchanged across an inlet -- no work, no heat --
    and total pressure falls by the ram recovery, which is where the
    inlet's whole performance lives. `ram_recovery` may be a number or a
    callable of Mach; the default is the MIL-E-5008B supersonic
    correlation, flat at 1.0 subsonically.

    Ram drag `W * v0` is reported so the installed thrust can be formed as
    (gross thrust) - (ram drag); it is not subtracted here because the
    nozzles produce the gross thrust further downstream.

    Inputs  : W, Tt0, pt0, v0, mach
    Outputs : station 2 (W, Tt, pt, FAR), D_ram [N]
    """

    def __init__(self, ram_recovery=None, name=None):
        self.ram_recovery = ram_recovery
        super().__init__(
            name=name,
            inputs=[
                ("W", "kg/s"),
                ("Tt0", "K"),
                ("pt0", "Pa"),
                ("v0", "m/s"),
                ("mach", None),
            ],
            outputs=station_ports(suffix="2") + [("D_ram", "N")],
        )

    def recovery(self, mach):
        if self.ram_recovery is None:
            # MIL-E-5008B: unity to M=1, then the classic 1 - 0.075(M-1)^1.35
            return 1.0 if mach <= 1.0 else 1.0 - 0.075 * (mach - 1.0) ** 1.35
        if callable(self.ram_recovery):
            return float(self.ram_recovery(mach))
        return float(self.ram_recovery)

    def output(self, t, u):
        w, Tt0, pt0, v0, mach = (float(v) for v in u[:5])
        eta = self.recovery(mach)
        return np.array([w, Tt0, pt0 * eta, 0.0, w * v0])


def _bleed_ports(bleeds):
    """Normalise a compressor's bleed specification.

    Each entry is `(fraction, work_frac)`, or a bare fraction for air
    taken at the exit. `fraction` is of the flow *entering* the machine;
    `work_frac` is how far along the rise the port sits, 0 at the inlet
    and 1 at the exit.
    """
    out = []
    for entry in bleeds:
        try:
            fraction, work_frac = entry
        except TypeError:
            fraction, work_frac = entry, 1.0
        fraction, work_frac = float(fraction), float(work_frac)
        if not 0.0 <= work_frac <= 1.0:
            raise ValueError(
                f"work_frac must be between 0 (inlet) and 1 (exit), got {work_frac}"
            )
        if fraction < 0.0:
            raise ValueError(f"a bleed fraction must not be negative, got {fraction}")
        out.append((fraction, work_frac))
    total = sum(fraction for fraction, _ in out)
    if total >= 1.0:
        raise ValueError(f"the bleeds take {total:.3f} of the flow, leaving nothing")
    return tuple(out)


def _cooling_ports(cooling):
    """Normalise a turbine's cooling specification: one work fraction per
    stream, or an integer for that many streams doing no work."""
    if isinstance(cooling, int):
        cooling = [0.0] * cooling
    out = []
    for work_frac in cooling:
        work_frac = float(work_frac)
        if not 0.0 <= work_frac <= 1.0:
            raise ValueError(
                f"work_frac must be between 0 (no work) and 1 (full expansion), "
                f"got {work_frac}"
            )
        out.append(work_frac)
    return tuple(out)


# ==============================================================================
# turbomachinery
# ==============================================================================
class _Turbomachine(Block):
    """Shared map scaling for `Compressor` and `Turbine`.

    A map is a shape, not a size. Four scale factors stretch one onto the
    machine actually being modelled -- corrected flow, corrected speed,
    efficiency, and pressure ratio (which scales `PR - 1`, since a map's
    "pressure ratio of one" must stay one however it is stretched). This is
    the procedure in Jones (2007) and in section 2.5.2 of the Jet
    Propulsion Library paper.
    """

    def __init__(self, map_table, s_wc=1.0, s_nc=1.0, s_eff=1.0, s_pr=1.0, **kw):
        self.map = map_table
        self.s_wc = float(s_wc)
        self.s_nc = float(s_nc)
        self.s_eff = float(s_eff)
        self.s_pr = float(s_pr)
        super().__init__(**kw)

    def scale_to_design(
        self,
        map_point,
        wc_des=None,
        nc_des=None,
        eff_des=None,
        pr_des=None,
        Tt_des=None,
    ):
        """Set the four factors so that `map_point` on the raw map becomes
        the given design point. Anything left as None keeps its factor at
        the current value. Returns self, so it chains onto construction.

        `wc_des` and `nc_des` are **corrected** flow and speed, because
        that is what the map is drawn against and what the component looks
        up. Passing physical flow or mechanical rpm here is the easiest
        mistake to make in the whole module and it fails quietly, as a
        design point that simply is not where you asked for it. Give
        `Tt_des` (the design inlet total temperature) and `nc_des` is taken
        as mechanical rpm and referred for you.
        """
        raw = self.map.lookup(*map_point)
        if wc_des is not None:
            self.s_wc = wc_des / raw["Wc"]
        if nc_des is not None:
            if Tt_des is not None:
                nc_des = nc_des / math.sqrt(float(Tt_des) / T_REF)
            self.s_nc = nc_des / map_point[self._nc_axis]
        if eff_des is not None:
            self.s_eff = eff_des / raw["eff"]
        if pr_des is not None:
            self.s_pr = (pr_des - 1.0) / (raw["PR"] - 1.0)
        return self


class Compressor(_Turbomachine):
    """Fan, booster or high-pressure compressor -- they differ only in data.

    The map is read at (corrected speed, R-line) and returns corrected
    flow, pressure ratio and efficiency together. The R-line is a solver
    independent: nothing physical sets it directly, and it is adjusted
    until the flow the map says this machine swallows matches the flow
    actually arriving. That mismatch, relative, is `w_err`.

    R-lines exist precisely so this lookup stays well posed. Parameterising
    a map by (speed, pressure ratio) leaves the near-choke region where
    pressure ratio barely varies with flow, and the near-surge region where
    flow barely varies with pressure ratio, both effectively singular; a
    family of curves running parallel to the surge line avoids the vertical
    and horizontal tangents in either direction.

    Inputs  : station in (4), N [rpm], R-line
    Outputs : station out (4), power [W], w_err, PR, eff
    """

    _nc_axis = 0

    def __init__(
        self,
        map_table=None,
        s_wc=1.0,
        s_nc=1.0,
        s_eff=1.0,
        s_pr=1.0,
        bleeds=(),
        gas=DRY_AIR,
        name=None,
    ):
        self.gas = gas
        self.bleeds = _bleed_ports(bleeds)
        bled = []
        for i in range(len(self.bleeds)):
            bled += station_ports(suffix=f"_bld{i}")
        super().__init__(
            map_table if map_table is not None else compressor_map(),
            s_wc=s_wc,
            s_nc=s_nc,
            s_eff=s_eff,
            s_pr=s_pr,
            name=name,
            inputs=station_ports(suffix="_in") + [("N", "rpm"), ("rline", None)],
            outputs=(
                station_ports(suffix="_out")
                + [("power", "W"), ("w_err", None), ("PR", None), ("eff", None)]
                + bled
            ),
        )

    def output(self, t, u):
        # guard on the RAW signals, before _state_in's clamps: an
        # all-zero station is an uninitialised wire, not a cold one, and
        # must stay zero so the loop's first sweeps propagate cleanly
        if float(u[2]) <= 0.0 or float(u[1]) <= 0.0:
            return np.zeros(self.num_outputs)
        st = _state_in(u, self.gas)
        n_mech, rline = float(u[4]), float(u[5])

        nc = n_mech / math.sqrt(st.Tt / T_REF)
        raw = self.map.evaluate(nc / self.s_nc, rline)
        wc_map = raw[0] * self.s_wc
        pr = 1.0 + (raw[1] - 1.0) * self.s_pr
        eff = min(max(raw[2] * self.s_eff, 0.05), 0.9999)

        wc_in = _corrected(st.w, st.Tt, st.pt)
        w_err = (wc_map - wc_in) / wc_map if wc_map > 0.0 else 0.0

        ideal = isentropic_total(st, pr, gas=self.gas, extend=True)
        ht_out = min(
            st.ht + (ideal.ht - st.ht) / eff, _h_at(self.gas, self.gas.T_max, st.far)
        )
        pt_out = st.pt * pr

        # Bleed ports. Each is tapped part-way along, so it leaves with
        # part of the rise -- and is charged only that part of the work.
        # Everything is linear in `work_frac` on purpose: a map says
        # nothing about the machine's internal stations, so any
        # interpolation between inlet and exit is a modelling choice, and
        # the linear one is the choice that keeps the energy balance exact.
        power = st.w * (ht_out - st.ht)
        w_bled = 0.0
        bled = []
        for frac, work_frac in self.bleeds:
            w_b = st.w * frac
            ht_b = st.ht + work_frac * (ht_out - st.ht)
            pt_b = st.pt + work_frac * (pt_out - st.pt)
            bled += _state_out(
                total_from_ph(pt_b, ht_b, far=st.far, w=w_b, gas=self.gas, extend=True)
            )
            power -= w_b * (ht_out - ht_b)
            w_bled += w_b

        out = total_from_ph(
            pt_out, ht_out, far=st.far, w=st.w - w_bled, gas=self.gas, extend=True
        )
        return np.array(_state_out(out) + [power, w_err, pr, eff] + bled)


class Turbine(_Turbomachine):
    """High- or low-pressure turbine.

    Built like the compressor and scaled the same way, but read at
    (expansion pressure ratio, corrected speed) and returning corrected
    flow and efficiency -- pressure ratio and speed fix a turbine's
    operating point uniquely, so no R-line is needed. The pressure ratio is
    the solver independent here, and the flow mismatch is again the error.

    A turbine spends most of its life choked, where corrected flow is
    almost independent of pressure ratio. That is exactly why the pressure
    ratio has to be the guess and the flow the error, rather than the other
    way round: inverting a choked turbine map for pressure ratio at a given
    flow is singular.

    `pressure_ratio` is pt_in / pt_out and is >= 1.

    Inputs  : station in (4), N [rpm], PR
    Outputs : station out (4), power [W], w_err, eff
    """

    _nc_axis = 1

    def __init__(
        self,
        map_table=None,
        s_wc=1.0,
        s_nc=1.0,
        s_eff=1.0,
        cooling=(),
        gas=DRY_AIR,
        name=None,
    ):
        self.gas = gas
        self.cooling = _cooling_ports(cooling)
        coolant = []
        for i in range(len(self.cooling)):
            coolant += station_ports(suffix=f"_cool{i}")
        super().__init__(
            map_table if map_table is not None else turbine_map(),
            s_wc=s_wc,
            s_nc=s_nc,
            s_eff=s_eff,
            s_pr=1.0,
            name=name,
            inputs=(
                station_ports(suffix="_in") + [("N", "rpm"), ("PR", None)] + coolant
            ),
            outputs=(
                station_ports(suffix="_out")
                + [("power", "W"), ("w_err", None), ("eff", None)]
            ),
        )

    def output(self, t, u):
        if float(u[2]) <= 0.0 or float(u[1]) <= 0.0 or float(u[5]) < 1.0:
            return np.zeros(self.num_outputs)
        st = _state_in(u, self.gas)
        n_mech, pr = float(u[4]), float(u[5])

        nc = n_mech / math.sqrt(st.Tt / T_REF)
        raw = self.map.evaluate(pr, nc / self.s_nc)
        wc_map = raw[0] * self.s_wc
        eff = min(max(raw[1] * self.s_eff, 0.05), 0.9999)

        # matched on the flow through the first vane, which is what a
        # turbine map is drawn against -- coolant added behind it is not
        # part of the flow the throat sizes
        wc_in = _corrected(st.w, st.Tt, st.pt)
        w_err = (wc_map - wc_in) / wc_map if wc_map > 0.0 else 0.0

        pt_out = st.pt / pr
        ideal = isentropic_total(st, 1.0 / pr, gas=self.gas, extend=True)
        ht_out = max(
            st.ht + (ideal.ht - st.ht) * eff, _h_at(self.gas, self.gas.T_min, st.far)
        )
        power = st.w * (st.ht - ht_out)  # positive: delivered to the shaft

        # Cooling flows. `work_frac` is how much of the expansion each one
        # sees: 0 for air dumped behind the last rotor, 1 for air entering
        # ahead of the first that works the whole way through. That single
        # number is the honest version of the chargeable/non-chargeable
        # split, which names the two ends of this same scale and then
        # disagrees across the literature about which name is which.
        #
        # Coolant arrives from a compressor bleed at a higher pressure
        # than it needs; the excess is lost in the feed passages and
        # none of it appears here.
        w_mix, h_mix, fuel = st.w, st.w * ht_out, st.w * st.far / (1.0 + st.far)
        for i, work_frac in enumerate(self.cooling):
            off = 6 + 4 * i
            if float(u[off]) <= 0.0 or float(u[off + 2]) <= 0.0:
                continue
            cool = _state_in(u, self.gas, off=off)
            ideal_c = isentropic_total(cool, 1.0 / pr, gas=self.gas, extend=True)
            ht_c = max(
                cool.ht + (ideal_c.ht - cool.ht) * eff * work_frac,
                _h_at(self.gas, self.gas.T_min, cool.far),
            )
            power += cool.w * (cool.ht - ht_c)
            w_mix += cool.w
            h_mix += cool.w * ht_c
            fuel += cool.w * cool.far / (1.0 + cool.far)

        far_mix = fuel / (w_mix - fuel) if w_mix > fuel else 0.0
        out = total_from_ph(
            pt_out, h_mix / w_mix, far=far_mix, w=w_mix, gas=self.gas, extend=True
        )
        return np.array(_state_out(out) + [power, w_err, eff])


# ==============================================================================
# flow path
# ==============================================================================
class Duct(Block):
    """A pressure loss and nothing else: Tt, W and FAR pass through."""

    def __init__(self, dp_frac=0.0, name=None):
        self.dp_frac = float(dp_frac)
        super().__init__(
            name=name,
            inputs=station_ports(suffix="_in"),
            outputs=station_ports(suffix="_out"),
        )

    def output(self, t, u):
        return np.array([u[0], u[1], u[2] * (1.0 - self.dp_frac), u[3]], dtype=float)


class Splitter(Block):
    """Divide one stream into core and bypass by bypass ratio.

    Thermodynamic state is common to both sides -- only the flow divides --
    so with BPR the bypass-to-core ratio, the core takes W/(1+BPR).
    """

    def __init__(self, name=None):
        super().__init__(
            name=name,
            inputs=station_ports(suffix="_in") + [("BPR", None)],
            outputs=station_ports(suffix="_core") + station_ports(suffix="_byp"),
        )

    def output(self, t, u):
        w, Tt, pt, far = (float(v) for v in u[:4])
        bpr = max(float(u[4]), 0.0)
        w_core = w / (1.0 + bpr)
        return np.array([w_core, Tt, pt, far, w - w_core, Tt, pt, far])


class Burner(Block):
    """Heat release, with a combustion efficiency and a pressure loss.

    The energy balance is written on **sensible** enthalpy above a common
    datum,

        W_out (h_out(Tt_out) - h_out(T0)) =
            W_in (h_in(Tt_in) - h_in(T0)) + Wf * LHV * eta

    rather than on absolute enthalpies. Air and combustion products sit on
    slightly different enthalpy datums in the Walsh & Fletcher correlation
    (each has its own integration constant), so differencing each stream
    against T0 on its own composition cancels those constants instead of
    letting the difference leak into the computed temperature rise.

    Flame temperature is not modelled -- the correlation has no
    dissociation -- which is why the heat release goes in through an
    efficiency rather than out of a reaction.

    What that omission costs has been measured against Cantera
    equilibrium in `examples/propulsion/ex02`, burning the same fuel with
    the same heating value. Over the fuel-air ratios a gas turbine runs
    at, 0.015 to 0.030, dissociation is worth **at most 1 K**, under
    0.06% of the exit temperature -- so this is a justified omission and
    not merely a declared one. It reaches 130 K approaching
    stoichiometric, but the correlation's own 2200 K ceiling has been hit
    well before that and `t_max` saturates the answer rather than
    extrapolating.

    Inputs  : station in (4), Wf [kg/s]
    Outputs : station out (4), FAR_out
    """

    def __init__(
        self,
        efficiency=0.99,
        dp_frac=0.05,
        lhv=LHV_KEROSENE,
        t_max=None,
        gas=DRY_AIR,
        name=None,
    ):
        self.efficiency = float(efficiency)
        self.dp_frac = float(dp_frac)
        self.lhv = float(lhv)
        self.t_max = float(t_max) if t_max is not None else gas.T_max
        self.gas = gas
        super().__init__(
            name=name,
            inputs=station_ports(suffix="_in") + [("Wf", "kg/s")],
            outputs=station_ports(suffix="_out") + [("FAR_out", None)],
        )

    def output(self, t, u):
        if float(u[2]) <= 0.0 or float(u[0]) <= 0.0 or float(u[1]) <= 0.0:
            return np.zeros(self.num_outputs)
        st = _state_in(u, self.gas)
        wf = max(float(u[4]), 0.0)

        w_air = st.w / (1.0 + st.far)
        far_out = (st.w - w_air + wf) / w_air
        w_out = st.w + wf

        h_in_sens = st.ht - float(self.gas.h(T_DATUM, st.far))
        h_out_sens = (st.w * h_in_sens + wf * self.lhv * self.efficiency) / w_out
        ht_out = h_out_sens + float(self.gas.h(T_DATUM, far_out))

        # A numerical guard, not a physical model. A Newton step that drives
        # the air flow towards zero against a fixed fuel flow asks this
        # balance for a stagnation temperature of tens of thousands of
        # kelvin, which overflows an eighth-order polynomial in T/1000 and
        # poisons the whole loop with NaN. Saturating well above any real
        # flame temperature keeps the residual finite so the solver can step
        # back out; a converged cycle is never near it.
        ht_out = min(ht_out, _h_at(self.gas, self.t_max, far_out))

        out = total_from_ph(
            st.pt * (1.0 - self.dp_frac),
            ht_out,
            far=far_out,
            w=w_out,
            gas=self.gas,
            extend=True,
        )
        return np.array(_state_out(out) + [far_out])


class Nozzle(Block):
    """Convergent nozzle: gross thrust, and the flow the throat will pass.
    
    Two regimes, chosen by comparing the sonic static pressure with ambient.
    Unchoked, the flow expands to ambient and the whole of the thrust is
    momentum, `W v`. Choked, the throat sits at M = 1 with the exit still
    above ambient, and the unexpanded pressure contributes a second term::
    
        Fg = Cfg * (W v + (ps_exit - ps_amb) A)
    
    The flow the throat can pass at its area is the other half of the job
    and is what closes the engine: `w_err` compares it with the flow
    actually arriving, and driving that to zero is what sets the engine's
    mass flow. This is the component that makes an engine's flow determinate
    at all -- everything upstream is a ratio.
    
    Inputs
        station in (4), ps_amb [Pa]
    
    Outputs
        Fg [N], w_err, ps_exit [Pa], Ts_exit [K], v_exit [m/s],
        mach_exit, W_pass [kg/s]
    """

    def __init__(self, area, cfg=0.99, gas=DRY_AIR, name=None):
        self.area = float(area)
        self.cfg = float(cfg)
        self.gas = gas
        super().__init__(
            name=name,
            inputs=station_ports(suffix="_in") + [("ps_amb", "Pa")],
            outputs=[
                ("Fg", "N"),
                ("w_err", None),
                ("ps_exit", "Pa"),
                ("Ts_exit", "K"),
                ("v_exit", "m/s"),
                ("mach_exit", None),
                ("W_pass", "kg/s"),
            ],
        )

    def exit_state(self, st, ps_amb):
        """The throat state and whether it is choked."""
        sonic = static_from_mach(st, 1.0, w=st.w, gas=self.gas)
        if sonic.ps > ps_amb:
            return sonic, True
        return static_from_ps(st, ps_amb, w=st.w, gas=self.gas), False

    def output(self, t, u):
        ps_amb = float(u[4])
        if float(u[2]) <= max(ps_amb, 0.0) or float(u[1]) <= 0.0:
            return np.zeros(self.num_outputs)
        st = _state_in(u, self.gas)

        ex, choked = self.exit_state(st, ps_amb)
        w_pass = ex.rho * ex.v * self.area
        w_err = (w_pass - st.w) / w_pass if w_pass > 0.0 else 0.0

        fg = st.w * ex.v
        if choked:
            fg += (ex.ps - ps_amb) * self.area
        return np.array([self.cfg * fg, w_err, ex.ps, ex.Ts, ex.v, ex.mach, w_pass])

    def output_pattern(self):
        """What the throat passes does not depend on what arrives at it.

        Only the thrust and the mismatch read the incoming flow; the exit
        state and `W_pass` come from the total conditions and the area
        alone. That distinction is what lets a `Plenum` sit in front of a
        nozzle without the pair closing an algebraic loop.
        """
        feed = np.ones((7, 5), dtype=bool)
        feed[2:, 0] = False  # ps, Ts, v, mach, W_pass: not from W
        return np.zeros((7, 0), dtype=bool), feed


class Shaft(Block):
    """A spool: turbine power in, compressor power out, speed as a state.

    Every input port is a power, signed positive into the shaft, so a
    turbine's `power` output wires in directly and a compressor's wires in
    through a gain of -1 (or the shaft is given `signs`). The dynamics are
    the usual rotor equation written in rpm,

        dN/dt = P_net (60 / 2pi)^2 / (J N)

    which is singular at zero speed -- a spool at rest is not a state this
    model covers, and `n_min` holds the denominator off it.

    Because speed is a *state*, a steady-state cycle needs no balance for
    it: `analysis.steady_state()` drives dN/dt to zero, which is the power
    balance, while the algebraic loop handles the flow matching at every
    residual evaluation. A transient run integrates the same equation.

    The output is the speed alone, and deliberately does not include the
    net power. Reading `u` in `output()` would make the block direct
    feedthrough and pull it into the engine's algebraic loop, where the net
    power is a difference of two nearly equal multi-megawatt numbers: zero
    at balance, and therefore impossible to converge to any *absolute*
    tolerance, which would set a floor under the whole loop's residual
    that has nothing to do with the flow matching. Leaving `u` out makes
    this an integrator, and integrators break loops. Sum the turbine and
    compressor power ports with a `Sum` block if the imbalance is wanted as
    a signal.

    Inputs  : one power per source [W]
    Outputs : N [rpm]
    States  : N [rpm]
    """

    def __init__(self, inertia, N0, n_powers=2, signs=None, n_min=1.0, name=None):
        self.inertia = float(inertia)
        self.n_min = float(n_min)
        if signs is None:
            signs = [1.0] * n_powers
        self.signs = np.asarray(signs, dtype=float)
        if self.signs.size != n_powers:
            raise ValueError(f"{self.signs.size} signs for {n_powers} power inputs")
        super().__init__(
            name=name,
            inputs=[(f"P{i}", "W") for i in range(n_powers)],
            outputs=[("N", "rpm")],
            states=[("N", "rpm")],
        )
        self.x0 = np.array([float(N0)])

    def net_power(self, u):
        return float(np.dot(self.signs, np.asarray(u, dtype=float).ravel()))

    def derivative(self, t, x, u):
        n = max(abs(float(x[0])), self.n_min)
        return np.array(
            [self.net_power(u) * (60.0 / (2.0 * math.pi)) ** 2 / (self.inertia * n)]
        )

    def output(self, t, x):
        # no `u` on purpose -- see the class docstring; this is what keeps
        # the shaft out of the algebraic loop
        return np.array([x[0]])


class PowerOfftake(Block):
    """Accessory load on a spool: what customer bleed is to the flow path.

    A real engine never gives all its turbine power to its compressors.
    Generators, hydraulic pumps and the fuel pump itself come off the
    gearbox, and on a large turbofan that is a few hundred kilowatts --
    small against the core power, and not small against the *margin* at
    idle, which is where an offtake actually changes an answer.

    The demand port is the load asked for at the gearbox; `power` is the
    constant part, and the two add. `efficiency` is the gearbox: the
    shaft gives up `demand / efficiency` to deliver `demand`.

    The `power` output is already **negative**, so it wires straight into
    a `Shaft` power port with a sign of +1 the way a turbine does, rather
    than through a gain of -1 that has to be remembered.

    Inputs  : N [rpm], demand [W]
    Outputs : power [W] (negative, into the shaft), torque [N m]
    """

    def __init__(self, power=0.0, efficiency=1.0, n_min=1.0, name=None):
        self.power = float(power)
        self.efficiency = float(efficiency)
        self.n_min = float(n_min)
        if not 0.0 < self.efficiency <= 1.0:
            raise ValueError(f"efficiency must be in (0, 1], got {self.efficiency}")
        super().__init__(
            name=name,
            inputs=[("N", "rpm"), ("demand", "W")],
            outputs=[("power", "W"), ("torque", "N*m")],
        )

    def output(self, t, u):
        drawn = (self.power + float(u[1])) / self.efficiency
        omega = max(abs(float(u[0])), self.n_min) * 2.0 * math.pi / 60.0
        return np.array([-drawn, -drawn / omega])

    def output_pattern(self):
        # the power drawn does not depend on the speed it is drawn at;
        # only the torque does. Saying so keeps an offtake out of any
        # loop that would otherwise run through the shaft speed.
        return (
            np.zeros((2, 0), dtype=bool),
            np.array([[False, True], [True, True]]),
        )


class Plenum(Block):
    """An intercomponent volume: the flow mismatch as a rate, not a residual.

    This is the other way to close an engine, and the choice between the
    two is the oldest argument in cycle simulation. Everything else in
    this module follows the **constant mass flow** method: continuity is
    an algebraic constraint, and the solver iterates guesses until the
    flow leaving each component equals the flow arriving at the next.
    That is exact, and it costs a Newton solve at every derivative
    evaluation.

    The **intercomponent volume** method puts a real volume between the
    components instead. Flow in and flow out are then allowed to differ,
    and the difference fills or empties it:

        dm/dt      = W_in - W_out
        m cv dT/dt = W_in (ht_in - h(T) + R T) - W_out R T + Q
        p          = m R T / V

    The mismatch that was a residual becomes a derivative, the algebraic
    loop disappears, and what was a Newton solve becomes a stiff state.
    Neither method is free: a small volume gives a fast eigenvalue and a
    stiff integration, which is exactly the trade -- the iteration moves
    out of the solver and into the integrator. Use volumes when the
    transient *is* the question (surge, a bleed transient, a bodie), and
    balances when it is not.

    **Wiring, and why the loop really does open.** `W` out is the flow the
    downstream component takes, passed through; `Tt`, `pt` and `FAR` come
    from the states. Downstream reports what it will pass -- a `Nozzle`
    output `W_pass`, a turbine map flow -- and that wires back to `W_out`
    here. The ring only opens because the dependency is *per port*:
    `W_pass` is set by the pressure and temperature the volume holds, not
    by the flow arriving at it, and both blocks say so in
    `output_pattern()`. With one feedthrough bit per block the compiler
    would have to assume the worst and rebuild the loop.

    The energy equation is written in temperature rather than in internal
    energy so that nothing has to be inverted inside a derivative
    evaluation. `cv` and `R` are the real gas ones at the current state,
    so this is not a perfect-gas volume.

    `Q` is heat into the gas -- metal soak, a heat exchanger. Left
    unconnected it is zero.

    Inputs  : station in (4), W_out [kg/s], Q [W]
    Outputs : station out (4)
    States  : m [kg], Tt [K], m_fuel [kg]
    """

    def __init__(self, volume, pt0, Tt0, far0=0.0, gas=DRY_AIR, m_min=1e-9, name=None):
        self.volume = float(volume)
        self.gas = gas
        self.m_min = float(m_min)
        if self.volume <= 0.0:
            raise ValueError(f"volume must be positive, got {self.volume}")
        super().__init__(
            name=name,
            inputs=station_ports(suffix="_in") + [("W_out", "kg/s"), ("Q", "W")],
            outputs=station_ports(suffix="_out"),
            states=[("m", "kg"), ("Tt", "K"), ("m_fuel", "kg")],
        )
        far0 = float(far0)
        mass = float(pt0) * self.volume / (self.gas.R(far0) * float(Tt0))
        self.x0 = np.array([mass, float(Tt0), mass * far0 / (1.0 + far0)])

    def _unpack(self, x):
        """(mass, temperature, fuel-air ratio), all held to sane values.

        The same reasoning as `_state_in`: an integrator overshoot on the
        way to a solution has to give a finite answer, not a NaN that ends
        the run.
        """
        mass = max(float(x[0]), self.m_min)
        temperature = min(max(float(x[1]), self.gas.T_min), self.gas.T_max)
        fuel = min(max(float(x[2]), 0.0), 0.2 * mass)
        return mass, temperature, fuel / (mass - fuel)

    def output(self, t, x, u):
        mass, temperature, far = self._unpack(x)
        pressure = mass * self.gas.R(far) * temperature / self.volume
        return np.array([float(u[4]), temperature, pressure, far])

    def output_pattern(self):
        # the only feedthrough is the flow leaving, and it passes straight
        # through -- which is the whole point of the block
        state = np.array(
            [
                [False, False, False],  # W  : the input, passed on
                [False, True, False],  # Tt : a state
                [True, True, True],  # pt : m R(far) T / V
                [True, False, True],  # FAR: from the two masses
            ]
        )
        feed = np.zeros((4, 6), dtype=bool)
        feed[0, 4] = True
        return state, feed

    def derivative(self, t, x, u):
        mass, temperature, far = self._unpack(x)
        w_in, tt_in, far_in = float(u[0]), float(u[1]), float(u[3])
        w_out, heat = float(u[4]), float(u[5])

        far_in = min(max(far_in, 0.0), 0.25)
        tt_in = min(max(tt_in, self.gas.T_min), self.gas.T_max)
        gas_constant = self.gas.R(far)
        enthalpy = float(self.gas.h(temperature, far))
        h_in = float(self.gas.h(tt_in, far_in)) if w_in > 0.0 else enthalpy

        d_mass = w_in - w_out
        d_energy = (
            w_in * (h_in - enthalpy + gas_constant * temperature)
            - w_out * gas_constant * temperature
            + heat
        )
        d_temperature = d_energy / (mass * float(self.gas.cv(temperature, far)))
        d_fuel = w_in * far_in / (1.0 + far_in) - w_out * far / (1.0 + far)
        return np.array([d_mass, d_temperature, d_fuel])


# ==============================================================================
# synthetic maps -- shape only, not any real machine's data
# ==============================================================================
def compressor_map(
    n_speed=13,
    n_rline=11,
    rline_max=5.0,
    eff_max=0.88,
    pr_ref=6.0,
    method="pchip",
    name=None,
):
    """A synthetic, well-shaped compressor map on (Nc, R-line).

    NOT REAL DATA. The shape is right -- corrected flow rising and pressure
    ratio falling along an R-line, both rising with speed, an efficiency
    island near mid-R at high speed -- which is enough to exercise the
    solver and to close a cycle, and nothing more. Outputs are normalised
    (corrected flow and pressure ratio of about 1 and `pr_ref` at the
    nominal point); a `Compressor`'s scale factors stretch them onto a real
    machine.

    `method` defaults to 'pchip' rather than 'linear' because a Newton
    solver differentiates this map, and piecewise-linear interpolation
    gives it a discontinuous Jacobian at every breakpoint.
    """
    nc = np.linspace(0.30, 1.10, n_speed)
    rline = np.linspace(1.0, rline_max, n_rline)
    N, R = np.meshgrid(nc, rline, indexing="ij")
    r = (R - 1.0) / (rline_max - 1.0)  # 0 at surge, 1 at choke

    wc = N**0.9 * (0.60 + 0.40 * r)
    pr = 1.0 + (pr_ref - 1.0) * N**2 * (1.15 - 0.30 * r)
    eff = (
        eff_max
        * (1.0 - 0.28 * ((r - 0.55) / 0.55) ** 2)
        * (1.0 - 0.20 * (1.0 - N) ** 2)
    )
    return MapTable(
        [nc, rline],
        {"Wc": wc, "PR": pr, "eff": eff},
        units={"Wc": "kg/s", "PR": None, "eff": None},
        method=method,
        name=name or "compressor_map",
    )


def turbine_map(
    n_pr=15, n_speed=9, pr_max=6.0, eff_max=0.91, method="pchip", name=None
):
    """A synthetic, well-shaped turbine map on (PR, Nc).

    NOT REAL DATA. Corrected flow follows a flow function that rises with
    pressure ratio and then flattens as the throat chokes -- the flattening
    is the important feature, because it is what makes pressure ratio the
    right solver independent and flow the right error. Efficiency peaks at
    a design speed-to-pressure-ratio combination and falls away.
    """
    pr = np.linspace(1.05, pr_max, n_pr)
    nc = np.linspace(0.30, 1.20, n_speed)
    PR, N = np.meshgrid(pr, nc, indexing="ij")

    # a flow function that saturates: chokes at about PR = 2.5
    f = np.sqrt(np.maximum(1.0 - PR ** (-1.8), 1e-9))
    f_choke = math.sqrt(1.0 - 2.5**-1.8)
    wc = np.minimum(f / f_choke, 1.0) * (1.0 - 0.02 * (N - 1.0) ** 2)
    eff = (
        eff_max * (1.0 - 0.10 * (N - 1.0) ** 2) * (1.0 - 0.06 * ((PR - 2.5) / 2.5) ** 2)
    )
    return MapTable(
        [pr, nc],
        {"Wc": wc, "eff": eff},
        units={"Wc": "kg/s", "eff": None},
        method=method,
        name=name or "turbine_map",
    )
