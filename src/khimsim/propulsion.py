"""
Gas-turbine cycle components: enough to close a two-spool turbofan.

Architecture
------------
This follows the NPSS / T-MATS **causal** pattern rather than Modelica's
acausal one, because khimsim is a causal signal-flow simulator and because
NPSS solves engines the same way khimsim already solves algebraic loops --
Newton iteration on a set of guessed independents until a set of physical
mismatches goes to zero.

**Flow stations are four-wide signal bundles**, `(W, Tt, pt, FAR)`: mass
flow, total temperature, total pressure, fuel-air ratio. `PortBundle`
slicing wires a whole station in one line,

    inlet[0:4] >> fan[0:4]

so a station reads as one connection even though it is four signals. The
thermodynamics behind those four numbers is in `khimsim.thermo`, which is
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

from .core import AlgebraicLoopError, AlgebraicSolver, Block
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
STATION = ("W", "Tt", "pt", "FAR")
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
    khimsim solves an algebraic loop over *every* output of every block in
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

    whose fixed point is exactly `error == 0`, so when khimsim's algebraic
    loop solver converges the group, the matching condition holds. The
    self-wire is what puts this block in the loop's strongly-connected
    component in the first place.

    guess : the starting value. It matters -- an engine balance has more
            than one mathematical root and only one physical one -- and it
            reaches the solver through `seed_algebraic_loops(system)`,
            which must be called after `compile()`.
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


def seed_algebraic_loops(system):
    """Warm-start every algebraic loop from its `Balance` blocks' guesses.

    khimsim seeds a loop from whatever the output vector already holds,
    which on the first solve is zeros. Zero flow and zero pressure ratio is
    not merely a bad guess for an engine, it is a singular one, so this
    walks the compiled plan and plants each `Balance`'s `guess` in its
    group's warm-start vector. Call it after `system.compile()` and before
    the first solve; it returns the number of guesses planted.

    Blocks other than `Balance` keep whatever the group already had, so a
    partially seeded loop is fine.
    """
    from .core import AlgebraicGroup

    planted = 0
    for step in system.eval_plan:
        if not isinstance(step, AlgebraicGroup):
            continue
        idx = [i for data in step.blocks for i in data.output_index]
        y0 = step.last_y if step.last_y is not None else np.zeros(len(idx))
        y0 = np.asarray(y0, dtype=float).copy()
        pos = 0
        for data in step.blocks:
            n = len(data.output_index)
            if isinstance(data.model, Balance):
                y0[pos] = data.model.guess
                planted += 1
            pos += n
        step.last_y = y0
    return planted


class EngineLoopSolver(AlgebraicSolver):
    """Algebraic-loop solver that survives an engine.

    The default `FsolveAlgebraicSolver` is fine for a loop of a few
    well-scaled signals. An engine loop is neither. khimsim solves for
    *every* output of every block in the strongly-connected component, so a
    turbojet's loop carries pressures near 1e6 Pa, powers near 1e7 W, and
    flow errors near 1e-3, all in one residual vector -- and it starts from
    zeros, where an engine is not merely badly guessed but singular
    (zero pressure, zero speed, division by zero corrected flow).

    Two fixes, in order:

    1. **Propagate before solving.** A few damped fixed-point sweeps push
       the `Balance` guesses through the flow path, so the pressures and
       temperatures in the initial vector are the ones the guessed
       operating point implies rather than zeros. The best sweep seen is
       kept, so a sweep sequence that wanders does no harm.
    2. **Solve in relative terms.** Each unknown is divided by its own
       magnitude, so the Newton step sees a residual vector that is
       uniformly O(1) instead of one dominated by whichever signal happens
       to be measured in pascals.

    The sweeps run undamped by default, because with the `Balance` guesses
    already planted the sweep is mostly *propagation* -- each pass carries
    the guessed operating point one component further down the flow path,
    so a chain d components deep is resolved in about d sweeps. They are
    stopped as soon as they stop improving: the loop is not a contraction,
    and left running the sweeps reach their best point and then drift back
    off it. `relax` below 1 damps them for a loop that oscillates instead.

    `patience` has to exceed the flow path's depth, because the sweeps
    get *worse* before they get better: the half-propagated states of
    the middle passes are worse than the zeros they replaced, so
    stopping at the first few non-improving sweeps abandons the run one
    pass before it lands.
    """

    def __init__(
        self, sweeps=60, relax=1.0, maxfev=4000, ftol=1e-6, xtol=1e-12, patience=15
    ):
        self.sweeps = int(sweeps)
        self.relax = float(relax)
        self.maxfev = int(maxfev)
        self.ftol = float(ftol)
        self.xtol = float(xtol)
        self.patience = int(patience)

    @staticmethod
    def _scale(y):
        """Per-unknown weight: relative for the large signals, absolute for
        the small ones.

        Dividing by |y| alone looks right and is not: the mismatch signals
        this solver exists to zero *converge to zero*, so their own
        magnitude is a weight that vanishes underneath them and the
        normalised residual never settles. Flooring the weight at one gives
        relative accuracy on pressures, powers and speeds -- all far above
        one in SI -- and absolute accuracy on the errors, efficiencies and
        ratios, which are O(1) already.
        """
        return np.maximum(np.abs(y), 1.0)

    def _norm(self, residual, y):
        r = residual(y)
        if not np.all(np.isfinite(r)):
            return np.inf, r
        return float(np.max(np.abs(r) / self._scale(y))), r

    def solve(self, residual, y0):
        from scipy.optimize import fsolve

        y = np.array(y0, dtype=float)
        best, best_norm = y.copy(), self._norm(residual, y)[0]

        stale = 0
        for _ in range(self.sweeps):
            norm, r = self._norm(residual, y)
            if not np.all(np.isfinite(r)):
                break
            if norm < best_norm:
                best, best_norm, stale = y.copy(), norm, 0
            else:
                stale += 1
                if stale >= self.patience:
                    break  # past the best sweep; drifting off it
            if norm < self.ftol:
                return y
            y = y + self.relax * r  # r = g(y) - y, so this is Picard
        y = best

        scale = self._scale(y)

        def scaled(z):
            return residual(z * scale) / scale

        z, _info, ier, msg = fsolve(
            scaled,
            y / scale,
            xtol=self.xtol,
            maxfev=self.maxfev,
            full_output=True,
        )
        y_sol = np.atleast_1d(z) * scale
        norm, _ = self._norm(residual, y_sol)
        if norm > self.ftol:
            if best_norm <= self.ftol:
                return best
            raise AlgebraicLoopError(
                f"engine loop failed to converge (max relative residual "
                f"{norm:.3g} > {self.ftol:g}; ier={ier}): {msg.strip()}. "
                f"Check the Balance guesses -- an engine balance has "
                f"non-physical roots and reaching one usually means the "
                f"seed was on the wrong side of a choke or surge line."
            )
        return y_sol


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
        """Standard-day static pressure and temperature at `alt`, before the
        temperature offset is applied."""
        alt = min(max(float(alt), 0.0), 47000.0)
        p = P_REF
        for i, (h_b, T_b, lapse) in enumerate(self._LAYERS):
            h_top = self._LAYERS[i + 1][0] if i + 1 < len(self._LAYERS) else 47000.0
            dh = min(alt, h_top) - h_b
            if dh > 0.0:
                if lapse == 0.0:
                    p *= math.exp(-self._G * dh / (self._R * T_b))
                else:
                    p *= (1.0 + lapse * dh / T_b) ** (-self._G / (lapse * self._R))
            if alt <= h_top:
                T = T_b + lapse * max(min(alt, h_top) - h_b, 0.0)
                return p, T
        return p, self._LAYERS[-1][1]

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
        gas=DRY_AIR,
        name=None,
    ):
        self.gas = gas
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
        out = total_from_ph(
            st.pt * pr, ht_out, far=st.far, w=st.w, gas=self.gas, extend=True
        )
        power = st.w * (ht_out - st.ht)
        return np.array(_state_out(out) + [power, w_err, pr, eff])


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
        self, map_table=None, s_wc=1.0, s_nc=1.0, s_eff=1.0, gas=DRY_AIR, name=None
    ):
        self.gas = gas
        super().__init__(
            map_table if map_table is not None else turbine_map(),
            s_wc=s_wc,
            s_nc=s_nc,
            s_eff=s_eff,
            s_pr=1.0,
            name=name,
            inputs=station_ports(suffix="_in") + [("N", "rpm"), ("PR", None)],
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

        wc_in = _corrected(st.w, st.Tt, st.pt)
        w_err = (wc_map - wc_in) / wc_map if wc_map > 0.0 else 0.0

        ideal = isentropic_total(st, 1.0 / pr, gas=self.gas, extend=True)
        ht_out = max(
            st.ht + (ideal.ht - st.ht) * eff, _h_at(self.gas, self.gas.T_min, st.far)
        )
        out = total_from_ph(
            st.pt / pr, ht_out, far=st.far, w=st.w, gas=self.gas, extend=True
        )
        power = st.w * (st.ht - ht_out)  # positive: delivered to the shaft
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
    above ambient, and the unexpanded pressure contributes a second term:

        Fg = Cfg * (W v + (ps_exit - ps_amb) A)

    The flow the throat can pass at its area is the other half of the job
    and is what closes the engine: `w_err` compares it with the flow
    actually arriving, and driving that to zero is what sets the engine's
    mass flow. This is the component that makes an engine's flow determinate
    at all -- everything upstream is a ratio.

    Inputs  : station in (4), ps_amb [Pa]
    Outputs : Fg [N], w_err, ps_exit [Pa], Ts_exit [K], v_exit [m/s],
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
