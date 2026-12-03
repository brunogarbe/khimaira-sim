"""
Process and chemical plant: tanks, reactors, valves and columns.

The same causal pattern as `blocksim.hydraulics` and `blocksim.thermal`:
*holdups* are states -- a tank's level, a reactor's concentrations and
temperature, a tray's composition -- and everything that connects them
computes a flow from the states at its ends. A plant model is then a
diagram with no algebraic loop in it, which matters here more than in
most domains, because a process flowsheet is mostly recycle and a
simultaneous solve over a whole plant is exactly what nobody wants to
debug.

What is here is the set of units a control problem is actually built
from: a `Tank` with level dynamics, a `Reactor` with Arrhenius kinetics
and an energy balance, a `Valve` with the three standard inherent
characteristics and choked flow, a binary `DistillationColumn` written
tray by tray, and `StreamMixer`/`StreamSplitter` to connect them.

`blocksim.chemistry` keeps the two demonstration blocks it always had.
This module is the library.

Units are SI unless a convention is overwhelming: kmol/m^3 for
concentration, K for temperature, kg/s for mass flow, m^3/s for
volumetric flow, Pa for pressure.
"""

import numpy as np

from .core import Block

__all__ = [
    "DistillationColumn",
    "Reactor",
    "StreamMixer",
    "StreamSplitter",
    "Tank",
    "Valve",
    "relative_volatility_equilibrium",
]

#: universal gas constant, J/(mol K)
R_GAS = 8.314462618


# ==============================================================================
# holdup
# ==============================================================================
class Tank(Block):
    """A vessel with a level: the holdup state of a flowsheet node.

    Inputs  : [inflow (m^3/s), outflow (m^3/s)]
    Outputs : [level (m), volume (m^3), head pressure (Pa), overflowing?]

        A dh/dt = Q_in - Q_out

    The level is clamped at zero and at the vessel height, which is not
    cosmetic: a tank integrated past empty gives a negative level, and
    every downstream correlation that takes a square root of the head
    then returns a NaN and takes the run with it. Running dry and
    overflowing are both reported so a controller can see them.
    """

    def __init__(
        self,
        area=1.0,
        height=3.0,
        level0=1.0,
        density=997.0,
        gravity=9.80665,
        name=None,
    ):
        if area <= 0.0 or height <= 0.0:
            raise ValueError("area and height must be positive")
        self.area = float(area)
        self.height = float(height)
        self.density = float(density)
        self.gravity = float(gravity)
        super().__init__(
            num_inputs=2,
            num_outputs=4,
            num_states=1,
            name=name,
            inputs=[("Q_in", "m^3/s"), ("Q_out", "m^3/s")],
            outputs=[
                ("level", "m"),
                ("volume", "m^3"),
                ("head", "Pa"),
                ("overflow", None),
            ],
            states=[("level", "m")],
        )
        self.x0 = np.array([float(np.clip(level0, 0.0, height))])

    def derivative(self, t, x, u):
        level = float(x[0])
        rate = (float(u[0]) - float(u[1])) / self.area
        if level <= 0.0 and rate < 0.0:
            return np.array([0.0])  # empty: it cannot go negative
        if level >= self.height and rate > 0.0:
            return np.array([0.0])  # full: the surplus goes over the weir
        return np.array([rate])

    def output(self, t, x):
        level = float(np.clip(x[0], 0.0, self.height))
        return np.array(
            [
                level,
                level * self.area,
                self.density * self.gravity * level,
                float(x[0] >= self.height),
            ]
        )


# ==============================================================================
# valves
# ==============================================================================
class Valve(Block):
    """A control valve with an inherent characteristic and choked flow.

    Inputs  : [opening 0..1, p_upstream (Pa), p_downstream (Pa)]
    Outputs : [volumetric flow (m^3/s), effective opening, choked?]

        Q = Cv f(x) sqrt(dp / SG)

    `characteristic` is the relation between stem travel and flow area:

    * `linear` -- flow proportional to travel
    * `equal_percentage` -- equal fractional change in flow per unit of
      travel, `R^(x-1)`, which is what most flow-control loops use
      because it keeps the loop gain roughly constant against a
      resistance that rises with flow
    * `quick_opening` -- `sqrt(x)`, most of the flow in the first part of
      the travel, for on/off service

    Above the critical pressure ratio the flow chokes and stops
    responding to the downstream pressure at all, which is a real cliff
    in a control loop and worth having in the model rather than
    discovering on the plant.
    """

    CHARACTERISTICS = ("linear", "equal_percentage", "quick_opening")

    def __init__(
        self,
        cv=1e-4,
        characteristic="equal_percentage",
        rangeability=50.0,
        specific_gravity=1.0,
        critical_ratio=0.5,
        leakage=1e-4,
        name=None,
    ):
        if characteristic not in self.CHARACTERISTICS:
            raise ValueError(
                f"unknown characteristic {characteristic!r}; use one of "
                f"{self.CHARACTERISTICS}"
            )
        if rangeability <= 1.0:
            raise ValueError("rangeability must be above 1")
        self.cv = float(cv)
        self.characteristic = characteristic
        self.rangeability = float(rangeability)
        self.specific_gravity = float(specific_gravity)
        self.critical_ratio = float(critical_ratio)
        self.leakage = float(leakage)
        super().__init__(
            num_inputs=3,
            num_outputs=3,
            name=name,
            inputs=[("opening", None), ("p_up", "Pa"), ("p_down", "Pa")],
            outputs=[("Q", "m^3/s"), ("fraction", None), ("choked", None)],
        )

    def fraction(self, opening):
        """Flow fraction at this stem travel, 0..1."""
        x = float(np.clip(opening, 0.0, 1.0))
        if self.characteristic == "linear":
            value = x
        elif self.characteristic == "quick_opening":
            value = np.sqrt(x)
        else:  # equal percentage
            value = self.rangeability ** (x - 1.0)
            value = (value - 1.0 / self.rangeability) / (1.0 - 1.0 / self.rangeability)
        return float(np.clip(value, 0.0, 1.0)) if x > 0.0 else 0.0

    def output_pattern(self):
        """The opening fraction is a function of stem travel alone, and
        whether the valve is choked is a function of the pressures
        alone. Only the flow needs all three."""
        return (
            np.zeros((3, 0), dtype=bool),
            np.array(
                [
                    [True, True, True],
                    [True, False, False],
                    [False, True, True],
                ]
            ),
        )

    def output(self, t, u):
        opening, p_up, p_down = (float(v) for v in u)
        fraction = self.fraction(opening)
        effective = max(fraction, self.leakage if opening > 0.0 else 0.0)

        drop = p_up - p_down
        sign = 1.0 if drop >= 0.0 else -1.0
        magnitude = abs(drop)

        # the driving pressure saturates once the flow chokes
        upstream = max(abs(p_up), 1.0)
        limit = self.critical_ratio * upstream
        choked = magnitude > limit
        driving = min(magnitude, limit)

        flow = sign * self.cv * effective * np.sqrt(driving / self.specific_gravity)
        return np.array([flow, effective, float(choked)])


# ==============================================================================
# reactor
# ==============================================================================
class Reactor(Block):
    """A jacketed continuous stirred-tank reactor: `A -> B`, exothermic.
    
    States
        [C_A (kmol/m^3), temperature (K)]
    
    Inputs
        [feed flow (m^3/s), feed concentration, feed temperature,
        jacket temperature]
    
    Outputs
        [C_A, T, conversion, reaction rate, heat released (W)]
    
    ::
    
        dCa/dt = q/V (Caf - Ca) - k(T) Ca
        dT/dt  = q/V (Tf - T) + (-dH) k(T) Ca / (rho cp)
                 + UA (Tj - T) / (V rho cp)
        k(T)   = k0 exp(-E / (R T))
    
    The Arrhenius temperature dependence in the rate and the heat of
    reaction in the energy balance are a positive feedback loop: hotter
    means faster means hotter. Whether that runs away or settles is
    decided by whether the jacket can carry the heat off faster than the
    reaction makes it, which is why this model is the textbook example of
    multiple steady states and of a system whose open-loop stability
    depends on where you sit on its own curve.
    
    Units, and the one that bites
    -----------------------------
    Concentration is **kmol/m^3** throughout this module, so
    `heat_of_reaction` is **J/kmol**, not J/mol. Both the energy balance
    and the `Q_reaction` output require that::
    
        [dH] * kmol/(m^3 s) / (J/(m^3 K))  = K/s   -> [dH] = J/kmol
        [dH] * kmol/(m^3 s) * m^3          = W     -> [dH] = J/kmol
    
    A literature value in J/mol is therefore 1000x too small here. That
    is not hypothetical: the default USED to be `5.0e4`, the Seborg
    CSTR's 50 kJ/mol carried over without the conversion, while its
    `specific_heat` had been converted correctly from 0.239 J/(g K) to
    239 J/(kg K). The result was a reactor that could not run away, could
    not show multiple steady states, and released 70 W from 100 litres --
    a light bulb. Every test passed, because each one recomputed the same
    expression the block does; a formula checked against itself cannot
    catch a wrong constant. `test_the_adiabatic_temperature_rise_is_physical`
    checks the magnitude instead.
    
    The useful sanity check is the adiabatic temperature rise, which is
    what the reactor would do with the cooling switched off and all the
    feed converted::
    
        dT_adiabatic = dH * Caf / (rho * cp)
    
    For the defaults that is about 209 K, which is a plausible exotherm.
    If it comes out at a fraction of a kelvin, the units are wrong.
    """

    def __init__(
        self,
        volume=0.1,
        k0=7.2e10,
        activation_energy=8.314e4,
        heat_of_reaction=5.0e7,  # J/kmol -- i.e. 50 kJ/mol. See the docstring.
        density=1000.0,
        specific_heat=239.0,
        UA=5.0e4,
        Ca0=0.5,
        T0=350.0,
        name=None,
    ):
        if volume <= 0.0:
            raise ValueError("volume must be positive")
        self.volume = float(volume)
        self.k0 = float(k0)
        self.activation_energy = float(activation_energy)
        self.heat_of_reaction = float(heat_of_reaction)
        self.density = float(density)
        self.specific_heat = float(specific_heat)
        self.UA = float(UA)
        super().__init__(
            num_inputs=4,
            num_outputs=5,
            num_states=2,
            name=name,
            inputs=[
                ("q", "m^3/s"),
                ("Caf", "kmol/m^3"),
                ("Tf", "K"),
                ("Tj", "K"),
            ],
            outputs=[
                ("Ca", "kmol/m^3"),
                ("T", "K"),
                ("conversion", None),
                ("rate", "kmol/(m^3*s)"),
                ("Q_reaction", "W"),
            ],
            states=[("Ca", "kmol/m^3"), ("T", "K")],
        )
        self.x0 = np.array([float(Ca0), float(T0)])

    def rate_constant(self, temperature):
        """k(T), 1/s. Clamped at a floor temperature so a transient
        excursion toward absolute zero cannot divide by nothing."""
        return self.k0 * np.exp(
            -self.activation_energy / (R_GAS * max(float(temperature), 1.0))
        )

    def derivative(self, t, x, u):
        concentration, temperature = float(x[0]), float(x[1])
        flow, feed_conc, feed_temp, jacket = (float(v) for v in u)
        rate = self.rate_constant(temperature) * max(concentration, 0.0)
        residence = flow / self.volume
        heat_capacity = self.density * self.specific_heat
        return np.array(
            [
                residence * (feed_conc - concentration) - rate,
                residence * (feed_temp - temperature)
                + self.heat_of_reaction * rate / heat_capacity
                + self.UA * (jacket - temperature) / (self.volume * heat_capacity),
            ]
        )

    def output(self, t, x, u):
        concentration, temperature = float(x[0]), float(x[1])
        feed_conc = float(u[1])
        rate = self.rate_constant(temperature) * max(concentration, 0.0)
        conversion = (feed_conc - concentration) / feed_conc if feed_conc > 0.0 else 0.0
        return np.array(
            [
                concentration,
                temperature,
                conversion,
                rate,
                self.heat_of_reaction * rate * self.volume,
            ]
        )


# ==============================================================================
# separation
# ==============================================================================
def relative_volatility_equilibrium(x, alpha):
    """Vapour composition in equilibrium with liquid `x`.

        y = alpha x / (1 + (alpha - 1) x)

    The constant-relative-volatility model: one number for how much more
    eager the light component is to leave. `alpha = 1` means the two
    components are indistinguishable and no amount of column separates
    them, which the formula reproduces as `y = x`.
    """
    if alpha <= 0.0:
        raise ValueError("relative volatility must be positive")
    x = np.clip(x, 0.0, 1.0)
    return alpha * x / (1.0 + (alpha - 1.0) * x)


class DistillationColumn(Block):
    """A binary column, tray by tray, at constant molar overflow.

    States  : liquid mole fraction on each tray, condenser at index 0 and
              reboiler at index -1
    Inputs  : [reflux (kmol/s), boil-up (kmol/s), feed (kmol/s), feed
              composition]
    Outputs : [distillate composition, bottoms composition, every tray
              composition]

    Constant molar overflow -- the vapour rate is the same up the whole
    column and the liquid rate the same down each section -- is the
    assumption that turns a column into something that fits in a page. It
    holds when the components have similar molar heats of vaporization,
    which for a genuine binary separation they usually do, and it is what
    lets the energy balance be replaced by two flow numbers.

    Each tray is at equilibrium, so a tray's vapour leaves at
    `y = f(x)` from `relative_volatility_equilibrium` and its liquid
    holdup integrates the imbalance:

        M dx_i/dt = L(x_(i-1) - x_i) + V(y_(i+1) - y_i)

    with the condenser and reboiler as the two ends. This is the
    Wood-and-Berry-shaped model that most column control work is done on.
    """

    def __init__(
        self,
        trays=8,
        feed_tray=4,
        alpha=2.0,
        holdup=0.5,
        condenser_holdup=5.0,
        reboiler_holdup=5.0,
        x0=None,
        name=None,
    ):
        if trays < 3:
            raise ValueError("a column needs at least a condenser, a tray and a boiler")
        if not 0 < feed_tray < trays - 1:
            raise ValueError(
                f"the feed tray must be strictly inside the column, "
                f"got {feed_tray} of {trays}"
            )
        self.trays = int(trays)
        self.feed_tray = int(feed_tray)
        self.alpha = float(alpha)
        self.holdup = np.full(self.trays, float(holdup))
        self.holdup[0] = float(condenser_holdup)
        self.holdup[-1] = float(reboiler_holdup)

        super().__init__(
            num_inputs=4,
            num_outputs=2 + self.trays,
            num_states=self.trays,
            name=name,
            inputs=[
                ("L", "kmol/s"),
                ("V", "kmol/s"),
                ("F", "kmol/s"),
                ("zF", None),
            ],
            outputs=[("xD", None), ("xB", None)]
            + [(f"x{i}", None) for i in range(self.trays)],
            states=[(f"x{i}", None) for i in range(self.trays)],
        )
        if x0 is None:
            # a plausible starting profile: light at the top, heavy below
            x0 = np.linspace(0.9, 0.1, self.trays)
        self.x0 = np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)

    def vapour(self, x):
        return relative_volatility_equilibrium(np.clip(x, 0.0, 1.0), self.alpha)

    def derivative(self, t, x, u):
        reflux, boil_up, feed, feed_composition = (float(v) for v in u)
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        y = self.vapour(x)

        # liquid down: reflux above the feed, reflux plus feed below it
        liquid = np.where(
            np.arange(self.trays) >= self.feed_tray, reflux + feed, reflux
        )
        # what leaves each end: D = V - L over the top, B = L + F - V
        # out of the bottom, which is what closes the overall balance
        bottoms = reflux + feed - boil_up

        dx = np.zeros(self.trays)
        # condenser: total, so its liquid is the vapour it just condensed
        dx[0] = boil_up * (y[1] - x[0])
        for i in range(1, self.trays - 1):
            dx[i] = (
                liquid[i - 1] * x[i - 1]
                - liquid[i] * x[i]
                + boil_up * (y[i + 1] - y[i])
            )
            if i == self.feed_tray:
                dx[i] += feed * feed_composition
        # reboiler: what falls in, less what boils off and what is drawn
        dx[-1] = liquid[-2] * x[-2] - boil_up * y[-1] - bottoms * x[-1]

        return dx / self.holdup

    def output(self, t, x):
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        return np.concatenate([[x[0], x[-1]], x])


# ==============================================================================
# connections
# ==============================================================================
class StreamMixer(Block):
    """Adiabatic mixing of n streams.

    Inputs  : n triples of (flow, composition, temperature)
    Outputs : [total flow, mixed composition, mixed temperature]

    Composition and temperature come out flow-weighted, which is the
    statement that both species and enthalpy are conserved -- given equal
    heat capacities, which is the same approximation the column makes.
    With no flow at all the outputs hold the plain average rather than
    dividing by zero.
    """

    def __init__(self, n_streams=2, name=None):
        if n_streams < 2:
            raise ValueError("a mixer needs at least two streams")
        self.n_streams = int(n_streams)
        inputs = []
        for i in range(self.n_streams):
            inputs += [(f"F{i}", "kg/s"), (f"z{i}", None), (f"T{i}", "K")]
        super().__init__(
            num_inputs=3 * self.n_streams,
            num_outputs=3,
            name=name,
            inputs=inputs,
            outputs=[("F", "kg/s"), ("z", None), ("T", "K")],
        )

    def output(self, t, u):
        u = np.asarray(u, dtype=float).reshape(self.n_streams, 3)
        flows, compositions, temperatures = u[:, 0], u[:, 1], u[:, 2]
        total = float(np.sum(flows))
        if abs(total) < 1e-12:
            return np.array(
                [0.0, float(np.mean(compositions)), float(np.mean(temperatures))]
            )
        return np.array(
            [
                total,
                float(flows @ compositions / total),
                float(flows @ temperatures / total),
            ]
        )


class StreamSplitter(Block):
    """Split one stream into n, by fraction.

    Inputs  : [flow, composition, temperature, then n-1 split fractions]
    Outputs : n triples of (flow, composition, temperature)

    Splitting changes nothing but the flow: every branch carries the
    parent's composition and temperature. The last fraction is whatever
    is left, so the branches always sum to the feed exactly rather than
    to within a rounding error of it.
    """

    def __init__(self, n_streams=2, name=None):
        if n_streams < 2:
            raise ValueError("a splitter needs at least two branches")
        self.n_streams = int(n_streams)
        outputs = []
        for i in range(self.n_streams):
            outputs += [(f"F{i}", "kg/s"), (f"z{i}", None), (f"T{i}", "K")]
        super().__init__(
            num_inputs=3 + self.n_streams - 1,
            num_outputs=3 * self.n_streams,
            name=name,
            inputs=[("F", "kg/s"), ("z", None), ("T", "K")]
            + [(f"split{i}", None) for i in range(self.n_streams - 1)],
            outputs=outputs,
        )

    def fractions(self, given):
        """The n split fractions, with the last one taking the remainder."""
        head = np.clip(np.asarray(given, dtype=float), 0.0, 1.0)
        total = float(np.sum(head))
        if total > 1.0:
            head = head / total
            total = 1.0
        return np.append(head, 1.0 - total)

    def output_pattern(self):
        """Splitting changes only the flow: every branch carries the
        parent composition and temperature untouched, so those outputs
        need one input each and no split fraction at all."""
        splits = self.n_streams - 1
        pattern = np.zeros((3 * self.n_streams, 3 + splits), dtype=bool)
        for branch in range(self.n_streams):
            pattern[3 * branch, 0] = True  # flow needs the feed
            pattern[3 * branch, 3:] = True  # and every fraction
            pattern[3 * branch + 1, 1] = True  # composition passes through
            pattern[3 * branch + 2, 2] = True  # so does temperature
        return np.zeros((3 * self.n_streams, 0), dtype=bool), pattern

    def output(self, t, u):
        flow, composition, temperature = float(u[0]), float(u[1]), float(u[2])
        shares = self.fractions(u[3:])
        return np.concatenate(
            [[flow * share, composition, temperature] for share in shares]
        )
