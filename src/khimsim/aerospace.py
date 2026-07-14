import numpy as np
from .core import Block

__all__ = ["RigidBody6DOF", "StandardAtmosphere"]


class StandardAtmosphere(Block):
    """
    U.S. Standard Atmosphere (ISA) calculator block.
    Computes atmospheric properties as a function of altitude.
    Inputs:
      [0]: altitude h (m)
    Outputs:
      [0]: Temperature T (K)
      [1]: Pressure P (Pa)
      [2]: Density rho (kg/m^3)
      [3]: Speed of sound a (m/s)
    """

    def __init__(self, name=None):
        super().__init__(
            num_inputs=1,
            num_outputs=4,
            name=name,
            inputs=[("h", "m")],
            outputs=[("T", "K"), ("P", "Pa"), ("rho", "kg/m^3"), ("a", "m/s")],
        )

    def output(self, u):
        h = float(u[0])
        # Constant values at sea level
        T0 = 288.15
        P0 = 101325.0
        g = 9.80665
        R = 287.05
        gamma = 1.4
        L = 0.0065  # Lapse rate (K/m)

        # Simple Troposphere model (h < 11000m)
        if h < 11000.0:
            T = T0 - L * h
            P = P0 * (1.0 - L * h / T0) ** (g / (L * R))
        else:
            # Stratosphere model (11000m <= h < 20000m)
            T11 = T0 - L * 11000.0
            P11 = P0 * (1.0 - L * 11000.0 / T0) ** (g / (L * R))
            T = T11
            P = P11 * np.exp(-g * (h - 11000.0) / (R * T11))

        rho = P / (R * T)
        a = np.sqrt(gamma * R * T)
        return np.array([T, P, rho, a])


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
        if inertia is None:
            self.I = np.eye(3)
        else:
            self.I = np.asarray(inertia, dtype=float)
        self.I_inv = np.linalg.inv(self.I)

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
        # Unpack state
        _pos = x[0:3]
        v_body = x[3:6]
        q = x[6:10]
        omega = x[10:13]

        # Normalize quaternion to prevent numerical drift
        q = q / np.linalg.norm(q)
        q0, q1, q2, q3 = q

        # Unpack inputs
        F_body = u[0:3]
        M_body = u[3:6]

        # 1. Position derivative (Transform body velocity to inertial)
        R = np.array(
            [
                [
                    q0**2 + q1**2 - q2**2 - q3**2,
                    2.0 * (q1 * q2 - q0 * q3),
                    2.0 * (q1 * q3 + q0 * q2),
                ],
                [
                    2.0 * (q1 * q2 + q0 * q3),
                    q0**2 - q1**2 + q2**2 - q3**2,
                    2.0 * (q2 * q3 - q0 * q1),
                ],
                [
                    2.0 * (q1 * q3 - q0 * q2),
                    2.0 * (q2 * q3 + q0 * q1),
                    q0**2 - q1**2 - q2**2 + q3**2,
                ],
            ]
        )
        dpos = R @ v_body

        # 2. Velocity derivative (Translational dynamics)
        # dv = F/m - omega x v
        dv_body = F_body / self.mass - np.cross(omega, v_body)

        # 3. Quaternion derivative (Rotational kinematics)
        p, q_rate, r = omega
        dq0 = 0.5 * (-q1 * p - q2 * q_rate - q3 * r)
        dq1 = 0.5 * (q0 * p + q2 * r - q3 * q_rate)
        dq2 = 0.5 * (q0 * q_rate - q1 * r + q3 * p)
        dq3 = 0.5 * (q0 * r + q1 * q_rate - q2 * p)
        dq = np.array([dq0, dq1, dq2, dq3])

        # 4. Angular rates derivative (Rotational dynamics)
        # domega = I^-1 (M - omega x (I * omega))
        domega = self.I_inv @ (M_body - np.cross(omega, self.I @ omega))

        return np.concatenate([dpos, dv_body, dq, domega])

    def output(self, t, x):
        # Normalize quaternion output
        out = x.copy()
        out[6:10] = out[6:10] / np.linalg.norm(out[6:10])
        return out
