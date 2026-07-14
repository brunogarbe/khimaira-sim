import numpy as np
from .core import Block

__all__ = ["CSTR", "ControlValve"]


class CSTR(Block):
    """
    Continuous Stirred-Tank Reactor (CSTR) block.
    Models first-order exothermic reaction A -> B.
    States:
      [0]: Ca (concentration of A in reactor, mol/L)
      [1]: T (reactor temperature, K)
    Inputs:
      [0]: Ca_in (inlet concentration of A, mol/L)
      [1]: T_in (inlet temperature, K)
      [2]: T_c (coolant temperature, K)
      [3]: F (inlet/outlet volumetric flow rate, L/min)
    Outputs:
      [0]: Ca (concentration of A, mol/L)
      [1]: T (reactor temperature, K)
    """

    def __init__(
        self,
        V=100.0,
        k0=7.2e10,
        E_over_R=8750.0,
        dH=-50000.0,
        rho=1.0,
        Cp=239.0,
        UA=50000.0,
        Ca0=0.5,
        T0=350.0,
        name=None,
    ):
        self.V = float(V)
        self.k0 = float(k0)
        self.E_over_R = float(E_over_R)
        self.dH = float(dH)
        self.rho = float(rho)
        self.Cp = float(Cp)
        self.UA = float(UA)

        super().__init__(
            num_inputs=4,
            num_outputs=2,
            num_states=2,
            name=name,
            inputs=[("Ca_in", "mol/L"), ("T_in", "K"), ("T_c", "K"), ("F", "L/min")],
            outputs=[("Ca", "mol/L"), ("T", "K")],
            states=[("Ca", "mol/L"), ("T", "K")],
        )
        self.x0 = np.array([Ca0, T0], dtype=float)

    def derivative(self, t, x, u):
        Ca, T = x[0], x[1]
        Ca_in, T_in, T_c, F = u[0], u[1], u[2], u[3]

        # Arrhenius reaction rate
        k = self.k0 * np.exp(-self.E_over_R / T)
        r = k * Ca

        # Ca balance: dCa/dt = (F/V)*(Ca_in - Ca) - r
        dCa = (F / self.V) * (Ca_in - Ca) - r

        # Temp balance: dT/dt = (F/V)*(T_in - T) + (-dH/(rho*Cp))*r - (UA/(rho*V*Cp))*(T - Tc)
        dT = (
            (F / self.V) * (T_in - T)
            + (-self.dH / (self.rho * self.Cp)) * r
            - (self.UA / (self.rho * self.V * self.Cp)) * (T - T_c)
        )

        return np.array([dCa, dT])

    def output(self, t, x):
        return x


class ControlValve(Block):
    """
    Control Valve flow calculator block.
    Computes volumetric flow rate through the valve based on opening fraction and pressure drop.
    Inputs:
      [0]: x (fractional opening, 0.0 to 1.0)
      [1]: dP (pressure drop across valve, Pa)
    Outputs:
      [0]: q (volumetric flow rate, m^3/s)
    """

    def __init__(self, Cv=1e-4, characteristic="linear", SG=1.0, name=None):
        self.Cv = float(Cv)
        self.characteristic = characteristic.lower()
        self.SG = float(SG)

        super().__init__(
            num_inputs=2,
            num_outputs=1,
            name=name,
            inputs=[("x", None), ("dP", "Pa")],
            outputs=[("q", "m^3/s")],
        )

    def output(self, u):
        x = np.clip(float(u[0]), 0.0, 1.0)
        dP = max(float(u[1]), 0.0)

        # Valve characteristic function f(x)
        if self.characteristic == "linear":
            fx = x
        elif self.characteristic == "equal_percentage":
            R = 30.0  # Rangeability parameter
            fx = (R ** (x - 1.0)) if x > 0.0 else 0.0
        elif self.characteristic == "quick_opening":
            fx = np.sqrt(x)
        else:
            raise ValueError(f"Unknown valve characteristic: {self.characteristic}")

        # q = Cv * f(x) * sqrt(dP / SG)
        q = self.Cv * fx * np.sqrt(dP / self.SG)
        return np.array([q])
