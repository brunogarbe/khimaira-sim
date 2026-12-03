"""
Hydraulics and fluid power: lumped-parameter circuits in SI units.

Where `electrical.Circuit` has to eliminate an acausal network, a
hydraulic circuit does not need to be acausal at all. Oil is
compressible, so every enclosed volume has a pressure that is a *state*:

    dp/dt = (beta_eff / V) (sum of flows in - dV/dt)

and every component computes its flow from the pressures at its ends.
Pressures are outputs of `Volume`s and inputs to components; flows are
outputs of components and inputs to `Volume`s. The diagram is causal by
construction, with no algebraic loop anywhere -- which is why this
library needs no solver of its own, unlike `blocksim.propulsion`.

The price is stiffness. A small volume of stiff oil is a fast pole:
`beta/V` for 1 cm^3 of oil at 1.4 GPa is 1.4e12 Pa per m^3, so a
milliliter of dead volume between two orifices rings in microseconds
while the actuator moves over seconds. That is exactly the regime
`method="auto"` was built to detect; these models integrate with BDF and
crawl with RK45. Give a dead volume the size it really has rather than
the smallest number that looks safe.

A related trap: a `Cylinder` driven by a *commanded flow* is a very
lightly damped hydraulic spring -- `sqrt(beta A^2 / (V m))` with almost
nothing opposing it -- and if a chamber is drained at close to the rate
it is fed it will ring against its own cavitation limit and defeat the
integrator. Nothing is wrong with the model; that configuration simply
does not occur. In a machine the damping comes from metering across a
valve, so drive an actuator through a `DirectionalValve` or an `Orifice`
rather than by prescribing its flow.

Conventions
-----------
Everything is SI: pressure in Pa (absolute), flow in m^3/s, volume in
m^3, area in m^2, force in N, position in m. A component's flow is
positive from its first port to its second. Displacements are per
radian, not per revolution -- multiply a catalogue cc/rev by
1e-6/(2 pi).

Regularized orifices
--------------------
The square-root orifice law has infinite derivative at zero pressure
drop, which no implicit solver forgives. Every orifice here uses

    Q = Cd A sqrt(2/rho) * dp / (dp^2 + p_crit^2)^(1/4)

which is the turbulent law for `|dp| >> p_crit`, linear through the
origin below it, and smooth everywhere. `p_crit` is the laminar/turbulent
transition pressure; raising it trades a little accuracy near zero for a
much better-conditioned model.
"""

from dataclasses import dataclass

import numpy as np

from .core import Block

__all__ = [
    "Accumulator",
    "Cylinder",
    "DirectionalValve",
    "Fluid",
    "HydraulicMotor",
    "Line",
    "Orifice",
    "Pump",
    "ReliefValve",
    "Volume",
    "cavitation_gate",
    "orifice_flow",
]

ATMOSPHERIC = 101325.0


# ==============================================================================
# fluid
# ==============================================================================
@dataclass(frozen=True)
class Fluid:
    """Working fluid properties.
    
    density
        kg/m^3
    
    bulk_modulus
        Pa, of the pure liquid
    
    viscosity
        Pa s (dynamic)
    
    air_fraction
        volume fraction of entrained air at atmospheric
        pressure, 0 for degassed oil
    
    polytropic
        exponent for the entrained air, 1.0 isothermal to
        1.4 adiabatic
    
    Entrained air is the difference between a hydraulic model that
    behaves and one that does not. A few tenths of a percent of air
    collapses the effective stiffness near atmospheric pressure by an
    order of magnitude, which is why real systems are soft at low
    pressure and stiff at working pressure -- and why a model that
    ignores it rings at frequencies the machine does not have.
    """

    density: float = 870.0
    bulk_modulus: float = 1.4e9
    viscosity: float = 0.03
    air_fraction: float = 0.0
    polytropic: float = 1.4

    def effective_bulk_modulus(self, pressure):
        """Bulk modulus of the oil/air mixture at `pressure` (Pa abs).

        Reduces to `bulk_modulus` exactly when `air_fraction` is zero.
        """
        if self.air_fraction <= 0.0:
            return self.bulk_modulus
        p = np.maximum(pressure, 1e3)
        ratio = (ATMOSPHERIC / p) ** (1.0 / self.polytropic)
        gas = self.air_fraction * ratio
        return (
            self.bulk_modulus
            * (1.0 + gas)
            / (1.0 + gas * self.bulk_modulus / (self.polytropic * p))
        )

    def kinematic_viscosity(self):
        return self.viscosity / self.density


OIL = Fluid()


def cavitation_gate(pressure, p_min, band):
    """How much of a *falling* pressure rate a chamber still supports.

    1 well above `p_min`, easing linearly to 0 at `p_min`. A chamber
    cannot be pulled below its vapour pressure -- it fills with vapour
    instead -- but clamping the rate the instant it arrives makes the
    derivative discontinuous, and a chamber drained at exactly the rate
    it is fed then sits on that discontinuity and chatters until the
    solver gives up. Easing it off over a band is what actually happens
    as dissolved air comes out of solution, and it integrates.
    """
    return float(np.clip((pressure - p_min) / band, 0.0, 1.0))


def orifice_flow(dp, area, fluid=OIL, cd=0.61, p_crit=1e5):
    """Regularized turbulent orifice law, m^3/s.

    Positive `dp` gives positive flow. Smooth through zero: see the
    module docstring for why the raw square root will not do.
    """
    area = np.maximum(area, 0.0)
    gain = cd * area * np.sqrt(2.0 / fluid.density)
    return gain * dp / (dp * dp + p_crit * p_crit) ** 0.25


# ==============================================================================
# storage
# ==============================================================================
class Volume(Block):
    """An enclosed volume of oil: the pressure state of a hydraulic node.

    Inputs  : n flows in (m^3/s), then optionally the volume and its rate
    Outputs : [pressure (Pa), effective bulk modulus (Pa)]

        dp/dt = beta_eff(p) / V * (sum Q_in - dV/dt)

    `variable=True` adds two input ports for the instantaneous volume and
    `dV/dt`, which is how a chamber whose wall moves -- a cylinder end,
    a bellows -- is written. Otherwise the volume is the fixed `volume`.

    The pressure cannot be pulled below `p_min`: drained faster than it
    is fed, the volume cavitates. See `cavitation_gate` for why that is
    eased in over a band rather than clamped.
    """

    def __init__(
        self,
        volume=1e-4,
        fluid=OIL,
        p0=ATMOSPHERIC,
        n_ports=1,
        variable=False,
        p_min=1e3,
        cavitation_band=1e5,
        name=None,
    ):
        if volume <= 0.0 and not variable:
            raise ValueError(f"volume must be positive, got {volume}")
        self.volume = float(volume)
        self.fluid = fluid
        self.variable = bool(variable)
        self.n_ports = int(n_ports)
        self.p_min = float(p_min)
        self.cavitation_band = float(cavitation_band)

        inputs = [(f"Q{i}", "m^3/s") for i in range(self.n_ports)]
        if variable:
            inputs += [("V", "m^3"), ("dVdt", "m^3/s")]
        super().__init__(
            num_inputs=len(inputs),
            num_outputs=2,
            num_states=1,
            name=name,
            inputs=inputs,
            outputs=[("p", "Pa"), ("beta", "Pa")],
            states=[("p", "Pa")],
        )
        self.x0 = np.array([float(p0)])

    def _geometry(self, u):
        if self.variable:
            return max(float(u[self.n_ports]), 1e-12), float(u[self.n_ports + 1])
        return self.volume, 0.0

    def derivative(self, t, x, u):
        pressure = max(float(x[0]), self.p_min)
        volume, rate = self._geometry(u)
        net = float(np.sum(u[: self.n_ports])) - rate
        beta = self.fluid.effective_bulk_modulus(pressure)
        dp = beta / volume * net
        if dp < 0.0:
            dp *= cavitation_gate(pressure, self.p_min, self.cavitation_band)
        return np.array([dp])

    def output(self, t, x):
        pressure = max(float(x[0]), self.p_min)
        return np.array([pressure, self.fluid.effective_bulk_modulus(pressure)])


class Accumulator(Block):
    """Gas-charged accumulator: a spring made of nitrogen.

    Inputs  : [flow in, m^3/s]
    Outputs : [pressure (Pa), stored fluid volume (m^3), gas volume]

    The gas follows `p V^n = const` from its precharge, so the
    accumulator is stiff when nearly empty, soft when nearly full, and
    does nothing at all below the precharge pressure -- which is the
    behaviour it is fitted for.
    """

    def __init__(
        self,
        gas_volume=1e-3,
        precharge=5e6,
        polytropic=1.4,
        v0=0.0,
        name=None,
    ):
        if gas_volume <= 0.0 or precharge <= 0.0:
            raise ValueError("gas volume and precharge must be positive")
        self.gas_volume = float(gas_volume)
        self.precharge = float(precharge)
        self.polytropic = float(polytropic)
        super().__init__(
            num_inputs=1,
            num_outputs=3,
            num_states=1,
            name=name,
            inputs=[("Q", "m^3/s")],
            outputs=[("p", "Pa"), ("V_fluid", "m^3"), ("V_gas", "m^3")],
            states=[("V_fluid", "m^3")],
        )
        self.x0 = np.array([float(v0)])

    def pressure(self, stored):
        """Gas pressure with `stored` cubic metres of fluid in."""
        gas = np.clip(self.gas_volume - stored, 1e-9, self.gas_volume)
        return self.precharge * (self.gas_volume / gas) ** self.polytropic

    def derivative(self, t, x, u):
        stored = float(x[0])
        flow = float(u[0])
        # it cannot be emptied past its precharge nor filled past its shell
        if (stored <= 0.0 and flow < 0.0) or (stored >= self.gas_volume and flow > 0.0):
            return np.array([0.0])
        return np.array([flow])

    def output(self, t, x):
        stored = float(np.clip(x[0], 0.0, self.gas_volume))
        return np.array([self.pressure(stored), stored, self.gas_volume - stored])


# ==============================================================================
# restrictions
# ==============================================================================
class Orifice(Block):
    """A fixed or variable restriction between two pressures.

    Inputs  : [p_a, p_b] and, when `variable=True`, the flow area
    Outputs : [Q, m^3/s from a to b]
    """

    def __init__(
        self, area=1e-6, fluid=OIL, cd=0.61, p_crit=1e5, variable=False, name=None
    ):
        self.area = float(area)
        self.fluid = fluid
        self.cd = float(cd)
        self.p_crit = float(p_crit)
        self.variable = bool(variable)
        inputs = [("pa", "Pa"), ("pb", "Pa")]
        if variable:
            inputs.append(("area", "m^2"))
        super().__init__(
            num_inputs=len(inputs),
            num_outputs=1,
            name=name,
            inputs=inputs,
            outputs=[("Q", "m^3/s")],
        )

    def output(self, t, u):
        area = float(u[2]) if self.variable else self.area
        return np.array(
            [orifice_flow(u[0] - u[1], area, self.fluid, self.cd, self.p_crit)]
        )


class Line(Block):
    """A pipe: laminar resistance, and optionally the oil's inertia.

    Inputs  : [p_a, p_b]
    Outputs : [Q, m^3/s from a to b]

    Resistance is Hagen-Poiseuille, `128 mu L / (pi d^4)`. With
    `inertia=True` the line carries a flow state and
    `I dQ/dt = dp - R Q` with `I = rho L / A`, which is what produces
    water hammer and the ringing of a long line; without it the flow
    follows the pressure difference instantly.

    **This is the LAMINAR law, and it has a ceiling.** Hagen-Poiseuille
    is exactly Darcy-Weisbach with `f = 64/Re`, so it is right while the
    flow is laminar and wrong -- not approximate, wrong -- once it is
    not. Turbulent friction stops falling as `1/Re`, so the real
    pressure drop runs away from this one and the model over-predicts
    flow. Re reaches 2300 at

        dp = 32 Re_crit mu^2 L / (rho d^3)  ~=  7.4e4 mu^2 L / (rho d^3)

    which for a 2 m x 8 mm line of this oil is about 3 bar. Hydraulic
    oil is viscous enough that many real lines never leave the laminar
    regime, which is why the model is worth having; a 20 mm/s water line
    is a different story. `examples/hydraulics/ex01` measures the error
    above the ceiling -- 2.4x the pressure drop at Re 3900, 23x at Re
    77000.
    """

    def __init__(self, length=1.0, diameter=0.01, fluid=OIL, inertia=False, name=None):
        if length <= 0.0 or diameter <= 0.0:
            raise ValueError("length and diameter must be positive")
        self.length = float(length)
        self.diameter = float(diameter)
        self.fluid = fluid
        self.area = np.pi * self.diameter**2 / 4.0
        self.resistance = (
            128.0 * fluid.viscosity * self.length / (np.pi * self.diameter**4)
        )
        self.inertance = fluid.density * self.length / self.area
        self.use_inertia = bool(inertia)

        super().__init__(
            num_inputs=2,
            num_outputs=1,
            num_states=1 if inertia else 0,
            name=name,
            inputs=[("pa", "Pa"), ("pb", "Pa")],
            outputs=[("Q", "m^3/s")],
            states=[("Q", "m^3/s")] if inertia else None,
        )
        if inertia:
            self.x0 = np.zeros(1)

    def derivative(self, t, x, u):
        return np.array([(u[0] - u[1] - self.resistance * x[0]) / self.inertance])

    def output(self, t, x, u):
        if self.use_inertia:
            return np.array([x[0]])
        return np.array([(u[0] - u[1]) / self.resistance])


class ReliefValve(Block):
    """Pressure-limiting valve: shut below `cracking`, opening linearly
    to full flow at `cracking + span`.

    Inputs  : [p_in, p_out]
    Outputs : [Q, m^3/s from in to out]

    The opening fraction multiplies a regularized orifice, so the valve
    is a soft-seat model: it passes a little flow as it cracks and its
    full area beyond, rather than switching.
    """

    def __init__(
        self,
        cracking=2e7,
        span=1e6,
        area=2e-5,
        fluid=OIL,
        cd=0.61,
        p_crit=1e5,
        name=None,
    ):
        if span <= 0.0:
            raise ValueError("span must be positive; a zero-width crack is a switch")
        self.cracking = float(cracking)
        self.span = float(span)
        self.area = float(area)
        self.fluid = fluid
        self.cd = float(cd)
        self.p_crit = float(p_crit)
        super().__init__(
            num_inputs=2,
            num_outputs=2,
            name=name,
            inputs=[("p_in", "Pa"), ("p_out", "Pa")],
            outputs=[("Q", "m^3/s"), ("opening", None)],
        )

    def output(self, t, u):
        dp = float(u[0] - u[1])
        opening = float(np.clip((dp - self.cracking) / self.span, 0.0, 1.0))
        flow = orifice_flow(dp, opening * self.area, self.fluid, self.cd, self.p_crit)
        return np.array([flow, opening])


class DirectionalValve(Block):
    """A 4/3 proportional spool: P to A and B to T one way, P to B and
    A to T the other, everything shut in the middle.

    Inputs  : [spool (-1..1), p_P, p_T, p_A, p_B]
    Outputs : [Q_PA, Q_BT, Q_PB, Q_AT]

    Each metering edge is a regularized orifice whose area follows the
    spool past a dead band -- which is what an overlapped spool has, and
    what makes a real valve insensitive around centre.
    """

    def __init__(
        self,
        area=2e-5,
        deadband=0.05,
        fluid=OIL,
        cd=0.61,
        p_crit=1e5,
        name=None,
    ):
        if not 0.0 <= deadband < 1.0:
            raise ValueError(f"deadband must be in [0, 1), got {deadband}")
        self.area = float(area)
        self.deadband = float(deadband)
        self.fluid = fluid
        self.cd = float(cd)
        self.p_crit = float(p_crit)
        super().__init__(
            num_inputs=5,
            num_outputs=4,
            name=name,
            inputs=[
                ("spool", None),
                ("pP", "Pa"),
                ("pT", "Pa"),
                ("pA", "Pa"),
                ("pB", "Pa"),
            ],
            outputs=[
                ("Q_PA", "m^3/s"),
                ("Q_BT", "m^3/s"),
                ("Q_PB", "m^3/s"),
                ("Q_AT", "m^3/s"),
            ],
        )

    def opening(self, spool):
        """(positive-side, negative-side) fractional areas."""
        travel = np.clip(abs(spool), 0.0, 1.0)
        past = max(travel - self.deadband, 0.0) / (1.0 - self.deadband)
        return (past, 0.0) if spool >= 0.0 else (0.0, past)

    def output(self, t, u):
        spool, pP, pT, pA, pB = u
        forward, reverse = self.opening(float(spool))
        flow = lambda dp, frac: orifice_flow(  # noqa: E731 - reads better inline
            dp, frac * self.area, self.fluid, self.cd, self.p_crit
        )
        return np.array(
            [
                flow(pP - pA, forward),
                flow(pB - pT, forward),
                flow(pP - pB, reverse),
                flow(pA - pT, reverse),
            ]
        )


# ==============================================================================
# machines
# ==============================================================================
class Pump(Block):
    """Positive-displacement pump, fixed or variable.

    Inputs  : [shaft speed (rad/s), p_in, p_out] and, when
              `variable=True`, the displacement fraction (-1..1)
    Outputs : [Q delivered (m^3/s), shaft torque (N m), volumetric
              efficiency, mechanical efficiency]

        Q = D omega - k_leak dp
        T = D dp / eta_m + viscous friction

    `displacement` is per radian. Leakage is proportional to pressure --
    the laminar clearance-flow model -- so the volumetric efficiency
    falls with pressure and rises with speed, as a real pump's does.
    Running the same block backwards (negative speed) makes it a motor;
    `HydraulicMotor` is the same equations stated from the other side.
    """

    def __init__(
        self,
        displacement=1e-6,
        leakage=1e-12,
        mechanical_efficiency=0.92,
        friction=1e-4,
        variable=False,
        name=None,
    ):
        if displacement <= 0.0:
            raise ValueError("displacement must be positive")
        if not 0.0 < mechanical_efficiency <= 1.0:
            raise ValueError("mechanical efficiency must be in (0, 1]")
        self.displacement = float(displacement)
        self.leakage = float(leakage)
        self.eta_m = float(mechanical_efficiency)
        self.friction = float(friction)
        self.variable = bool(variable)

        inputs = [("omega", "rad/s"), ("p_in", "Pa"), ("p_out", "Pa")]
        if variable:
            inputs.append(("fraction", None))
        super().__init__(
            num_inputs=len(inputs),
            num_outputs=4,
            name=name,
            inputs=inputs,
            outputs=[
                ("Q", "m^3/s"),
                ("torque", "N*m"),
                ("eta_v", None),
                ("eta_m", None),
            ],
        )

    def output(self, t, u):
        omega, p_in, p_out = float(u[0]), float(u[1]), float(u[2])
        fraction = float(np.clip(u[3], -1.0, 1.0)) if self.variable else 1.0
        capacity = self.displacement * fraction
        dp = p_out - p_in

        ideal = capacity * omega
        flow = ideal - self.leakage * dp
        torque = capacity * dp / self.eta_m + self.friction * omega

        eta_v = flow / ideal if ideal != 0.0 else 0.0
        ideal_torque = capacity * dp
        eta_m = ideal_torque / torque if torque != 0.0 else 0.0
        return np.array([flow, torque, eta_v, eta_m])


class HydraulicMotor(Block):
    """Positive-displacement motor: a pump read from the shaft side.
    
    Inputs
        [p_in, p_out, shaft speed (rad/s)] and, when
        `variable=True`, the displacement fraction
    
    Outputs
        [Q drawn (m^3/s), shaft torque produced (N m)]
    
    ::
    
        Q = D omega + k_leak dp
        T = D dp eta_m - viscous friction
    
    The efficiencies act the other way round from the pump: leakage adds
    to the flow the motor must be fed, and mechanical losses subtract
    from the torque it delivers.
    """

    def __init__(
        self,
        displacement=1e-6,
        leakage=1e-12,
        mechanical_efficiency=0.92,
        friction=1e-4,
        variable=False,
        name=None,
    ):
        if displacement <= 0.0:
            raise ValueError("displacement must be positive")
        self.displacement = float(displacement)
        self.leakage = float(leakage)
        self.eta_m = float(mechanical_efficiency)
        self.friction = float(friction)
        self.variable = bool(variable)

        inputs = [("p_in", "Pa"), ("p_out", "Pa"), ("omega", "rad/s")]
        if variable:
            inputs.append(("fraction", None))
        super().__init__(
            num_inputs=len(inputs),
            num_outputs=2,
            name=name,
            inputs=inputs,
            outputs=[("Q", "m^3/s"), ("torque", "N*m")],
        )

    def output(self, t, u):
        p_in, p_out, omega = float(u[0]), float(u[1]), float(u[2])
        fraction = float(np.clip(u[3], -1.0, 1.0)) if self.variable else 1.0
        capacity = self.displacement * fraction
        dp = p_in - p_out
        return np.array(
            [
                capacity * omega + self.leakage * dp,
                capacity * dp * self.eta_m - self.friction * omega,
            ]
        )


# ==============================================================================
# actuator
# ==============================================================================
class Cylinder(Block):
    """Double-acting linear actuator, chambers included.

    States  : [p_A, p_B, position, velocity]
    Inputs  : [Q_A, Q_B, external force]
    Outputs : [p_A, p_B, position, velocity, piston force, V_A, V_B]

    The two chamber pressures are states because the chambers are the
    compressible volumes -- putting them inside the actuator rather than
    wiring two `Volume` blocks to it keeps the moving geometry and the
    compressibility in the same place, which is where the coupling is:

        dp_A/dt = beta/V_A (Q_A - A_A v)
        dp_B/dt = beta/V_B (Q_B + A_B v)
        m dv/dt = A_A p_A - A_B p_B - F_ext - friction - end stops

    `area_b` defaults to `area_a` minus the rod, so an asymmetric
    cylinder -- which is nearly all of them -- is the default rather than
    something to remember. End stops are a stiff spring and damper
    outside the travel, which is enough to stop the piston without an
    event. Neither chamber can be pulled below `p_min`: a chamber
    drained faster than it is fed cavitates rather than going to
    negative absolute pressure.
    """

    def __init__(
        self,
        bore=0.05,
        rod=0.025,
        stroke=0.5,
        mass=50.0,
        fluid=OIL,
        dead_volume=1e-5,
        viscous=1e3,
        coulomb=100.0,
        stop_stiffness=1e8,
        stop_damping=1e5,
        p_min=1e3,
        cavitation_band=1e5,
        p0=ATMOSPHERIC,
        x0=None,
        name=None,
    ):
        if rod >= bore:
            raise ValueError(f"rod ({rod}) must be smaller than the bore ({bore})")
        if stroke <= 0.0 or mass <= 0.0:
            raise ValueError("stroke and mass must be positive")
        self.area_a = np.pi * bore**2 / 4.0
        self.area_b = self.area_a - np.pi * rod**2 / 4.0
        self.stroke = float(stroke)
        self.mass = float(mass)
        self.fluid = fluid
        self.dead_volume = float(dead_volume)
        self.viscous = float(viscous)
        self.coulomb = float(coulomb)
        self.stop_stiffness = float(stop_stiffness)
        self.stop_damping = float(stop_damping)
        self.p_min = float(p_min)
        self.cavitation_band = float(cavitation_band)

        super().__init__(
            num_inputs=3,
            num_outputs=7,
            num_states=4,
            name=name,
            inputs=[("QA", "m^3/s"), ("QB", "m^3/s"), ("F_ext", "N")],
            outputs=[
                ("pA", "Pa"),
                ("pB", "Pa"),
                ("x", "m"),
                ("v", "m/s"),
                ("force", "N"),
                ("VA", "m^3"),
                ("VB", "m^3"),
            ],
            states=[("pA", "Pa"), ("pB", "Pa"), ("x", "m"), ("v", "m/s")],
        )
        position = 0.5 * self.stroke if x0 is None else float(x0)
        self.x0 = np.array([float(p0), float(p0), position, 0.0])

    def volumes(self, position):
        return (
            self.dead_volume + self.area_a * position,
            self.dead_volume + self.area_b * (self.stroke - position),
        )

    def end_stop_force(self, position, velocity):
        """Positive pushes the piston back into its travel."""
        if position < 0.0:
            return -self.stop_stiffness * position - self.stop_damping * min(
                velocity, 0.0
            )
        if position > self.stroke:
            return -self.stop_stiffness * (position - self.stroke) - (
                self.stop_damping * max(velocity, 0.0)
            )
        return 0.0

    def friction_force(self, velocity):
        """Opposes motion: viscous plus a regularized Coulomb term."""
        return self.viscous * velocity + self.coulomb * np.tanh(velocity / 1e-4)

    def _limited(self, pressure, rate):
        """A falling chamber pressure, eased off as it approaches vapour.

        Without this a chamber drained faster than it is fed goes to
        minus infinity, the piston sees an unbounded force, and the
        integrator gives up -- which is what a real cylinder starved of
        oil does *not* do. It cavitates. See `cavitation_gate`.
        """
        if rate >= 0.0:
            return rate
        return rate * cavitation_gate(pressure, self.p_min, self.cavitation_band)

    def piston_force(self, x):
        """What the piston develops on its rod: pressure area difference,
        less friction, plus whatever the end stops are pushing back.

        A function of the state only, deliberately. Reporting the *net*
        force -- this less the external load -- would make the block
        direct-feedthrough on its force input, and any valve metering on
        the chamber pressures would then close an algebraic loop through
        it. The chamber pressures are states; keeping the outputs free of
        `u` is what makes a hydraulic circuit causal.
        """
        _, _, position, velocity = x
        return (
            self.area_a * max(float(x[0]), self.p_min)
            - self.area_b * max(float(x[1]), self.p_min)
            - self.friction_force(velocity)
            + self.end_stop_force(position, velocity)
        )

    def net_force(self, x, external):
        """The force accelerating the piston: `piston_force` less the
        load. Used by the derivative, where `u` is legitimately in hand."""
        return self.piston_force(x) - external

    def derivative(self, t, x, u):
        p_a, p_b, position, velocity = x
        volume_a, volume_b = self.volumes(position)
        p_a = max(float(p_a), self.p_min)
        p_b = max(float(p_b), self.p_min)

        rate_a = (
            self.fluid.effective_bulk_modulus(p_a)
            / volume_a
            * (u[0] - self.area_a * velocity)
        )
        rate_b = (
            self.fluid.effective_bulk_modulus(p_b)
            / volume_b
            * (u[1] + self.area_b * velocity)
        )
        return np.array(
            [
                self._limited(p_a, rate_a),
                self._limited(p_b, rate_b),
                velocity,
                self.net_force(x, u[2]) / self.mass,
            ]
        )

    def output(self, t, x):
        volume_a, volume_b = self.volumes(x[2])
        return np.array(
            [
                max(float(x[0]), self.p_min),
                max(float(x[1]), self.p_min),
                x[2],
                x[3],
                self.piston_force(x),
                volume_a,
                volume_b,
            ]
        )
