import numpy as np
from .core import Block

class StateSpace(Block):
    """
    Continuous-time State-Space system block.
    Implements:
      dx/dt = A * x + B * u
      y     = C * x + D * u
    """
    def __init__(self, A, B, C, D=None, x0=None, name=None):
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.C = np.asarray(C, dtype=float)
        
        n_states = self.A.shape[0]
        n_inputs = self.B.shape[1]
        n_outputs = self.C.shape[0]
        
        if D is None:
            self.D = np.zeros((n_outputs, n_inputs), dtype=float)
        else:
            self.D = np.asarray(D, dtype=float)
            
        assert self.A.shape == (n_states, n_states), f"A must be square matrix of shape ({n_states}, {n_states})"
        assert self.B.shape == (n_states, n_inputs), f"B must be matrix of shape ({n_states}, {n_inputs})"
        assert self.C.shape == (n_outputs, n_states), f"C must be matrix of shape ({n_outputs}, {n_states})"
        assert self.D.shape == (n_outputs, n_inputs), f"D must be matrix of shape ({n_outputs}, {n_inputs})"
        
        super().__init__(
            num_inputs=n_inputs,
            num_outputs=n_outputs,
            num_states=n_states,
            name=name,
            inputs=[(f"u{i}", None) for i in range(n_inputs)],
            outputs=[(f"y{i}", None) for i in range(n_outputs)],
            states=[(f"x{i}", None) for i in range(n_states)]
        )
        self.x0 = np.zeros(n_states, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()

    @property
    def has_direct_feedthrough(self) -> bool:
        # StateSpace only has direct feedthrough if D is not all zeros
        return bool(np.any(self.D != 0.0))

    def derivative(self, t, x, u):
        return self.A @ x + self.B @ u

    def output(self, t, x, u):
        if self.has_direct_feedthrough:
            return self.C @ x + self.D @ u
        return self.C @ x


class SaturationDynamic(Block):
    """
    Limits the input signal between dynamically changing minimum and maximum limits.
    Inputs:
      [0]: u (input signal)
      [1]: limit_min
      [2]: limit_max
    """
    def __init__(self, name=None):
        super().__init__(
            num_inputs=3,
            num_outputs=1,
            name=name,
            inputs=[("u", None), ("limit_min", None), ("limit_max", None)],
            outputs=[("y", None)]
        )

    def output(self, u):
        return np.clip(u[0], u[1], u[2])


class KalmanFilter(Block):
    """
    Discrete-time Kalman Filter block.
    Estimates the state of a linear system:
      x[k+1] = A * x[k] + B * u[k] + w[k]
      y[k]   = C * x[k] + v[k]
    Inputs:
      [0:n_inputs]: control inputs u
      [n_inputs:]: measurement inputs y
    Outputs:
      estimated state x_hat
    """
    def __init__(self, A, B, C, Q, R, clock, x0=None, P0=None, name=None):
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.C = np.asarray(C, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.clock = clock
        
        self.n_states = self.A.shape[0]
        self.n_inputs = self.B.shape[1]
        self.n_measurements = self.C.shape[0]
        
        self.initial_x = np.zeros(self.n_states, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
        self.initial_P = np.eye(self.n_states, dtype=float) if P0 is None else np.asarray(P0, dtype=float).copy()
        
        super().__init__(
            num_inputs=self.n_inputs + self.n_measurements,
            num_outputs=self.n_states,
            num_discrete=self.n_states,
            clock=clock,
            name=name,
            inputs=[(f"u{i}", None) for i in range(self.n_inputs)] + [(f"y_meas{i}", None) for i in range(self.n_measurements)],
            outputs=[(f"x_est{i}", None) for i in range(self.n_states)],
            discrete=[(f"xd_est{i}", None) for i in range(self.n_states)]
        )
        self.xd0 = self.initial_x.copy()

    def initialize(self):
        super().initialize()
        self.P = self.initial_P.copy()

    def update(self, t, xd, u):
        uk = u[:self.n_inputs]
        yk = u[self.n_inputs:]
        
        # 1. Predict step
        x_pred = self.A @ xd + self.B @ uk
        P_pred = self.A @ self.P @ self.A.T + self.Q
        
        # 2. Correct/Update step
        S = self.C @ P_pred @ self.C.T + self.R
        K = P_pred @ self.C.T @ np.linalg.inv(S)
        
        x_est = x_pred + K @ (yk - self.C @ x_pred)
        self.P = (np.eye(self.n_states) - K @ self.C) @ P_pred
        
        return x_est

    def output(self, xd):
        return xd
