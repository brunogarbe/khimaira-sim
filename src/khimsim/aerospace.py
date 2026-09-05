import numpy as np
from .atmosphere import standard_atmosphere
from .core import Block
from .rotation import (
    body_to_inertial,
    inertia_and_inverse,
    quaternion_rate,
)

__all__ = ["RigidBody6DOF", "StandardAtmosphere"]


class StandardAtmosphere(Block):
    """The 1976 standard atmosphere as a block.

    Inputs  : [altitude above sea level, m]
    Outputs : [temperature K, pressure Pa, density kg/m^3, speed of
              sound m/s]

    The column itself is `khimsim.atmosphere.standard_atmosphere`, which
    carries every ISA layer to 51 km. This block used to fit two layers
    and stop at 20 km, and disagreed with the library's other atmosphere
    by 9% in density at 15 km -- the kind of difference that gets blamed
    on the aerodynamics.

    `dT` offsets the temperature for a hot or cold day, leaving the
    pressure column standard.
    """

    def __init__(self, dT=0.0, name=None):
        self.dT = float(dT)
        super().__init__(
            num_inputs=1,
            num_outputs=4,
            name=name,
            inputs=[("h", "m")],
            outputs=[("T", "K"), ("P", "Pa"), ("rho", "kg/m^3"), ("a", "m/s")],
        )

    def output(self, u):
        return np.array(standard_atmosphere(float(u[0]), dT=self.dT))


class RigidBody6DOF(Block):
    """
    Rigid Body 6 Degrees of Freedom equations of motion block.
    States (13 elements):
      [0:3]  - Position p_xyz (m) in Inertial Frame
      [3:6]  - Velocity v_body (m/s) in Body Frame [u, v, w]
      [6:10] - Attitude Quaternion q_wxyz [q0, q1, q2, q3]
      [10:13]- Angular Rates omega_body (rad/s) in Body Frame [p, q, r]
    Inputs:
      [0:3]  - External forces F_body [Fx, Fy, Fz] (N)
      [3:6]  - External moments M_body [Mx, My, Mz] (Nm)
    Outputs:
      [0:3]  - Position p_xyz (m)
      [3:6]  - Body velocity v_body (m/s)
      [6:10] - Quaternion q_wxyz
      [10:13]- Angular rates omega_body (rad/s)
    """

    def __init__(self, mass=1.0, inertia=None, x0=None, name=None):
        self.mass = float(mass)
        self.I, self.I_inv = inertia_and_inverse(
            np.eye(3) if inertia is None else inertia
        )

        super().__init__(
            num_inputs=6,
            num_outputs=13,
            num_states=13,
            name=name,
            inputs=[
                ("Fx", "N"),
                ("Fy", "N"),
                ("Fz", "N"),
                ("Mx", "Nm"),
                ("My", "Nm"),
                ("Mz", "Nm"),
            ],
            outputs=[
                ("px", "m"),
                ("py", "m"),
                ("pz", "m"),
                ("u", "m/s"),
                ("v", "m/s"),
                ("w", "m/s"),
                ("q0", None),
                ("q1", None),
                ("q2", None),
                ("q3", None),
                ("p", "rad/s"),
                ("q", "rad/s"),
                ("r", "rad/s"),
            ],
            states=[
                ("px", "m"),
                ("py", "m"),
                ("pz", "m"),
                ("u", "m/s"),
                ("v", "m/s"),
                ("w", "m/s"),
                ("q0", None),
                ("q1", None),
                ("q2", None),
                ("q3", None),
                ("p", "rad/s"),
                ("q", "rad/s"),
                ("r", "rad/s"),
            ],
        )

        # Default state: [0,0,0,  0,0,0,  1,0,0,0,  0,0,0]
        self.x0 = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=float)
        if x0 is not None:
            self.x0 = np.asarray(x0, dtype=float).copy()

    def derivative(self, t, x, u):
        v_body = x[3:6]
        q = x[6:10]
        omega = x[10:13]
        F_body, M_body = u[0:3], u[3:6]

        # The quaternion is NOT renormalized here. It used to be, and
        # that quietly projects the state the integrator is holding, so
        # its error estimate stops describing the trajectory it is on.
        # `output()` normalizes instead, and reports the norm.
        return np.concatenate(
            [
                body_to_inertial(q) @ v_body,
                F_body / self.mass - np.cross(omega, v_body),
                quaternion_rate(q, omega),
                self.I_inv @ (M_body - np.cross(omega, self.I @ omega)),
            ]
        )

    def output(self, t, x):
        # Normalize quaternion output
        out = x.copy()
        out[6:10] = out[6:10] / np.linalg.norm(out[6:10])
        return out
