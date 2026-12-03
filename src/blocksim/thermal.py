"""
Thermal networks and heat transfer.

Same architecture as `blocksim.hydraulics`, for the same reason:
temperatures are states and heat flows are outputs, so a thermal network
is causal by construction and needs no loop solver. A `ThermalMass` holds
a temperature; `Conduction`, `Convection`, `Radiation` and `Advection`
each read two temperatures and report the watts flowing between them.

    dT/dt = Q_net / (m c)

The three modes are deliberately separate blocks rather than one
"thermal resistance", because they are not the same kind of thing:
conduction and convection are linear in the temperature difference,
radiation goes as the difference of fourth powers, and advection carries
enthalpy with a mass flow that can reverse. Writing them as one block
with a mode flag would hide exactly the distinction that decides which
one dominates.

`HeatExchanger` is the effectiveness-NTU method rather than a
discretized wall, because that is how an exchanger is actually
specified: you know its UA and its two capacity rates, and you want the
outlet temperatures without integrating along its length.

Everything is SI: temperature in kelvin, heat in watts, conductance in
W/K, capacitance in J/K.
"""

from dataclasses import dataclass

import numpy as np

from .core import Block

__all__ = [
    "Advection",
    "Conduction",
    "Convection",
    "HeatExchanger",
    "Material",
    "Radiation",
    "ThermalMass",
    "conductance_of_slab",
    "exchanger_effectiveness",
]

#: Stefan-Boltzmann, W / (m^2 K^4)
SIGMA = 5.670374419e-8

ZERO_CELSIUS = 273.15


@dataclass(frozen=True)
class Material:
    """Bulk properties of a solid.

    density            : kg/m^3
    specific_heat      : J/(kg K)
    conductivity       : W/(m K)
    emissivity         : 0..1, for radiating surfaces
    """

    density: float = 2700.0
    specific_heat: float = 900.0
    conductivity: float = 205.0
    emissivity: float = 0.9

    def capacitance(self, volume):
        """Thermal capacitance of `volume` cubic metres, J/K."""
        return self.density * self.specific_heat * volume

    def diffusivity(self):
        """m^2/s -- how fast a temperature front moves through it."""
        return self.conductivity / (self.density * self.specific_heat)


ALUMINIUM = Material()
STEEL = Material(density=7850.0, specific_heat=490.0, conductivity=45.0)
WATER = Material(density=997.0, specific_heat=4182.0, conductivity=0.6)


def conductance_of_slab(area, thickness, material=ALUMINIUM):
    """kA/L, W/K -- the conductance of a slab conducting through its
    thickness."""
    if thickness <= 0.0 or area <= 0.0:
        raise ValueError("area and thickness must be positive")
    return material.conductivity * area / thickness


# ==============================================================================
# capacitance
# ==============================================================================
class ThermalMass(Block):
    """A lump of material at one temperature: the state of a thermal node.

    Inputs  : n heat flows in (W)
    Outputs : [temperature (K), temperature (degC)]

        dT/dt = sum(Q_in) / C

    Lumping is only honest when the piece is small compared with the
    thermal wave it sees -- Biot number well below 1, or the diffusion
    length over the timescale of interest larger than the piece. Past
    that, chain several masses through `Conduction` instead, which is the
    thermal equivalent of a finite-difference mesh.
    """

    def __init__(self, capacitance=1000.0, T0=293.15, n_ports=1, name=None):
        if capacitance <= 0.0:
            raise ValueError(f"capacitance must be positive, got {capacitance}")
        self.capacitance = float(capacitance)
        self.n_ports = int(n_ports)
        super().__init__(
            num_inputs=self.n_ports,
            num_outputs=2,
            num_states=1,
            name=name,
            inputs=[(f"Q{i}", "W") for i in range(self.n_ports)],
            outputs=[("T", "K"), ("T_C", "degC")],
            states=[("T", "K")],
        )
        self.x0 = np.array([float(T0)])

    @classmethod
    def of(cls, volume, material=ALUMINIUM, **kw):
        """A mass sized from a geometry and a material rather than from a
        capacitance in joules per kelvin."""
        return cls(capacitance=material.capacitance(volume), **kw)

    def derivative(self, t, x, u):
        return np.array([float(np.sum(u)) / self.capacitance])

    def output(self, t, x):
        return np.array([x[0], x[0] - ZERO_CELSIUS])


# ==============================================================================
# the three modes
# ==============================================================================
class Conduction(Block):
    """Fourier conduction through a fixed conductance.

    Inputs  : [T_a, T_b] (K)
    Outputs : [Q, W flowing a to b]

        Q = G (T_a - T_b),  G = k A / L
    """

    def __init__(self, conductance=1.0, name=None):
        if conductance <= 0.0:
            raise ValueError("conductance must be positive")
        self.conductance = float(conductance)
        super().__init__(
            num_inputs=2,
            num_outputs=1,
            name=name,
            inputs=[("Ta", "K"), ("Tb", "K")],
            outputs=[("Q", "W")],
        )

    @classmethod
    def slab(cls, area, thickness, material=ALUMINIUM, **kw):
        return cls(conductance=conductance_of_slab(area, thickness, material), **kw)

    def output(self, t, u):
        return np.array([self.conductance * (u[0] - u[1])])


class Convection(Block):
    """Newton cooling from a surface to a fluid.
    
    Inputs
        [T_surface, T_fluid] and, when `variable=True`, the film
        coefficient h in W/(m^2 K)
    
    Outputs
        [Q, W leaving the surface]
    
    ::
    
        Q = h A (T_s - T_f)
    
    `variable=True` is how a correlation is wired in: compute h from the
    flow somewhere else -- a `LookupTable2D` on Reynolds and Prandtl, or
    an expression -- and feed it here, rather than burying one
    correlation in this block.
    """

    def __init__(self, h=10.0, area=1.0, variable=False, name=None):
        if area <= 0.0:
            raise ValueError("area must be positive")
        self.h = float(h)
        self.area = float(area)
        self.variable = bool(variable)
        inputs = [("Ts", "K"), ("Tf", "K")]
        if variable:
            inputs.append(("h", "W/(m^2*K)"))
        super().__init__(
            num_inputs=len(inputs),
            num_outputs=1,
            name=name,
            inputs=inputs,
            outputs=[("Q", "W")],
        )

    def output(self, t, u):
        h = float(u[2]) if self.variable else self.h
        return np.array([h * self.area * (u[0] - u[1])])


class Radiation(Block):
    """Grey-body exchange between two surfaces.
    
    Inputs
        [T_a, T_b] (K, absolute -- this is the one place where
        using celsius is not merely unconventional but wrong)
    
    Outputs
        [Q, W flowing a to b]
    
    ::
    
        Q = sigma eps A F (T_a^4 - T_b^4)
    
    `view_factor` is the fraction of a's radiation that reaches b; 1.0 is
    a surface fully enclosed by the other, which is the usual case for a
    body radiating to space or to a large room.
    """

    def __init__(self, area=1.0, emissivity=0.9, view_factor=1.0, name=None):
        if not 0.0 < emissivity <= 1.0:
            raise ValueError("emissivity must be in (0, 1]")
        if not 0.0 <= view_factor <= 1.0:
            raise ValueError("view factor must be in [0, 1]")
        self.area = float(area)
        self.emissivity = float(emissivity)
        self.view_factor = float(view_factor)
        self.coefficient = SIGMA * self.emissivity * self.area * self.view_factor
        super().__init__(
            num_inputs=2,
            num_outputs=1,
            name=name,
            inputs=[("Ta", "K"), ("Tb", "K")],
            outputs=[("Q", "W")],
        )

    def linearized_conductance(self, T):
        """The 4 sigma eps A F T^3 that a small swing about `T` behaves
        like -- useful for sizing, and for deciding whether radiation
        matters at all next to the convection beside it."""
        return 4.0 * self.coefficient * T**3

    def output(self, t, u):
        return np.array([self.coefficient * (u[0] ** 4 - u[1] ** 4)])


class Advection(Block):
    """Enthalpy carried by a mass flow: `Q = m_dot cp (T_in - T_ref)`.

    Inputs  : [mass flow (kg/s), T_upstream, T_downstream]
    Outputs : [Q into the downstream node (W), outlet temperature (K)]

    The flow may reverse. When it does the upstream temperature is the
    *downstream* node's, which is what upwinding means and what keeps a
    reversing loop from importing energy from nowhere.
    """

    def __init__(self, specific_heat=1005.0, name=None):
        if specific_heat <= 0.0:
            raise ValueError("specific heat must be positive")
        self.specific_heat = float(specific_heat)
        super().__init__(
            num_inputs=3,
            num_outputs=2,
            name=name,
            inputs=[("mdot", "kg/s"), ("T_up", "K"), ("T_down", "K")],
            outputs=[("Q", "W"), ("T_out", "K")],
        )

    def output(self, t, u):
        mdot, t_up, t_down = float(u[0]), float(u[1]), float(u[2])
        source = t_up if mdot >= 0.0 else t_down  # upwind
        return np.array([mdot * self.specific_heat * (source - t_down), source])


# ==============================================================================
# exchanger
# ==============================================================================
def exchanger_effectiveness(ntu, ratio, arrangement="counter"):
    """Effectiveness of an exchanger with `ntu = UA / C_min` and capacity
    ratio `C_min / C_max`.

    The three standard closed forms. `ratio = 0` -- one side condensing
    or evaporating, so its temperature does not move -- gives
    `1 - exp(-NTU)` for every arrangement, which is the limit all three
    of these collapse to.
    """
    ntu = max(float(ntu), 0.0)
    ratio = float(np.clip(ratio, 0.0, 1.0))

    if ratio < 1e-12:
        return 1.0 - np.exp(-ntu)

    if arrangement == "counter":
        if abs(ratio - 1.0) < 1e-9:
            return ntu / (1.0 + ntu)
        exponent = np.exp(-ntu * (1.0 - ratio))
        return (1.0 - exponent) / (1.0 - ratio * exponent)

    if arrangement == "parallel":
        return (1.0 - np.exp(-ntu * (1.0 + ratio))) / (1.0 + ratio)

    if arrangement == "crossflow":  # both fluids unmixed, the usual series
        return 1.0 - np.exp(ntu**0.22 / ratio * (np.exp(-ratio * ntu**0.78) - 1.0))

    raise ValueError(
        f"unknown arrangement {arrangement!r}; use counter, parallel or crossflow"
    )


class HeatExchanger(Block):
    """Two streams exchanging heat, by effectiveness-NTU.

    Inputs  : [mdot_hot, T_hot_in, mdot_cold, T_cold_in]
    Outputs : [Q (W), T_hot_out, T_cold_out, effectiveness, NTU]

    No states: an exchanger is fast compared with everything it connects,
    so it is written as the algebraic map it is. Put its metal mass in a
    `ThermalMass` beside it if the warm-up transient matters.
    """

    def __init__(
        self,
        UA=1000.0,
        cp_hot=4182.0,
        cp_cold=4182.0,
        arrangement="counter",
        name=None,
    ):
        if UA <= 0.0:
            raise ValueError("UA must be positive")
        self.UA = float(UA)
        self.cp_hot = float(cp_hot)
        self.cp_cold = float(cp_cold)
        self.arrangement = arrangement
        super().__init__(
            num_inputs=4,
            num_outputs=5,
            name=name,
            inputs=[
                ("mdot_h", "kg/s"),
                ("Th_in", "K"),
                ("mdot_c", "kg/s"),
                ("Tc_in", "K"),
            ],
            outputs=[
                ("Q", "W"),
                ("Th_out", "K"),
                ("Tc_out", "K"),
                ("effectiveness", None),
                ("NTU", None),
            ],
        )

    def output_pattern(self):
        """Effectiveness and NTU come from the capacity rates, which is
        to say from the two mass flows -- the temperatures set how much
        heat that effectiveness moves, not the effectiveness itself."""
        return (
            np.zeros((5, 0), dtype=bool),
            np.array(
                [
                    [True, True, True, True],  # Q
                    [True, True, True, True],  # T hot out
                    [True, True, True, True],  # T cold out
                    [True, False, True, False],  # effectiveness
                    [True, False, True, False],  # NTU
                ]
            ),
        )

    def output(self, t, u):
        mdot_h, t_h, mdot_c, t_c = (float(v) for v in u)
        c_hot = abs(mdot_h) * self.cp_hot
        c_cold = abs(mdot_c) * self.cp_cold

        if c_hot <= 0.0 or c_cold <= 0.0:
            return np.array([0.0, t_h, t_c, 0.0, 0.0])

        c_min, c_max = min(c_hot, c_cold), max(c_hot, c_cold)
        ntu = self.UA / c_min
        eff = exchanger_effectiveness(ntu, c_min / c_max, self.arrangement)

        heat = eff * c_min * (t_h - t_c)
        return np.array([heat, t_h - heat / c_hot, t_c + heat / c_cold, eff, ntu])
