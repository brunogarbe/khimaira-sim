import numpy as np
from .core import Block

__all__ = ["MultipathChannel", "QAMDemodulator", "QAMModulator"]


class QAMModulator(Block):
    """
    Discrete-time Square QAM Modulator block.
    Maps an integer symbol [0, M-1] to a complex coordinate [I, Q].
    Inputs:
      [0]: symbol (integer)
    Outputs:
      [0]: I (in-phase component)
      [1]: Q (quadrature component)
    """

    def __init__(self, M=16, name=None):
        self.M = int(M)
        self.L = int(np.sqrt(self.M))
        assert self.L * self.L == self.M, (
            "Constellation size M must be a square integer (e.g. 4, 16, 64)"
        )

        super().__init__(
            num_inputs=1,
            num_outputs=2,
            name=name,
            inputs=[("symbol", None)],
            outputs=[("I", None), ("Q", None)],
        )

    def output(self, u):
        symbol = int(np.clip(u[0], 0, self.M - 1))

        # Grid index mapping
        row = symbol % self.L
        col = symbol // self.L

        # Map to symmetric constellation coordinates (spacing of 2)
        in_phase = 2.0 * row - (self.L - 1)
        quadrature = 2.0 * col - (self.L - 1)
        return np.array([in_phase, quadrature])


class QAMDemodulator(Block):
    """
    Discrete-time Square QAM Demodulator block.
    Maps complex coordinates [I, Q] to the nearest integer symbol [0, M-1].
    Inputs:
      [0]: I (in-phase component)
      [1]: Q (quadrature component)
    Outputs:
      [0]: symbol (integer)
    """

    def __init__(self, M=16, name=None):
        self.M = int(M)
        self.L = int(np.sqrt(self.M))
        assert self.L * self.L == self.M, (
            "Constellation size M must be a square integer (e.g. 4, 16, 64)"
        )

        super().__init__(
            num_inputs=2,
            num_outputs=1,
            name=name,
            inputs=[("I", None), ("Q", None)],
            outputs=[("symbol", None)],
        )

    def output(self, u):
        in_phase, quadrature = u[0], u[1]

        # Inverse mapping: row/col index
        row = np.round((in_phase + (self.L - 1)) / 2.0)
        col = np.round((quadrature + (self.L - 1)) / 2.0)

        row = int(np.clip(row, 0, self.L - 1))
        col = int(np.clip(col, 0, self.L - 1))

        symbol = col * self.L + row
        return np.array([symbol], dtype=float)


class MultipathChannel(Block):
    """
    Fading and noise communication channel block.
    Applies flat Rayleigh/Rician fading and additive white Gaussian noise (AWGN) to [I, Q] inputs.
    If bound to a clock, the fading gain and noise are updated on every clock tick.
    If stateless, they are updated on every output evaluation.
    Inputs:
      [0]: I_in (in-phase signal)
      [1]: Q_in (quadrature signal)
    Outputs:
      [0]: I_out (faded & noisy in-phase signal)
      [1]: Q_out (faded & noisy quadrature signal)
    """

    def __init__(
        self, fading="rayleigh", noise_std=0.0, seed=None, clock=None, name=None
    ):
        self.fading = fading.lower()
        self.noise_std = float(noise_std)
        self.rng = np.random.default_rng(seed)
        self.clock = clock

        num_discrete = 2 if clock else 0
        super().__init__(
            num_inputs=2,
            num_outputs=2,
            num_discrete=num_discrete,
            clock=clock,
            name=name,
            inputs=[("I_in", None), ("Q_in", None)],
            outputs=[("I_out", None), ("Q_out", None)],
            discrete=[("I_hold", None), ("Q_hold", None)] if clock else None,
        )
        if clock:
            self.xd0 = np.zeros(2, dtype=float)

    def update(self, t, xd, u):
        I_in, Q_in = u[0], u[1]

        # 1. Fading gain
        if self.fading == "rayleigh":
            h_I = self.rng.normal(0.0, 1.0 / np.sqrt(2.0))
            h_Q = self.rng.normal(0.0, 1.0 / np.sqrt(2.0))
        elif self.fading == "rician":
            # K-factor = 1.0 for simplicity (direct path + diffuse path)
            h_I = self.rng.normal(0.5, 0.5)
            h_Q = self.rng.normal(0.5, 0.5)
        else:
            h_I, h_Q = 1.0, 0.0

        # 2. Additive White Gaussian Noise
        n_I = self.rng.normal(0.0, self.noise_std)
        n_Q = self.rng.normal(0.0, self.noise_std)

        # Complex multiplication: (I_in + j*Q_in) * (h_I + j*h_Q) + (n_I + j*n_Q)
        I_out = I_in * h_I - Q_in * h_Q + n_I
        Q_out = I_in * h_Q + Q_in * h_I + n_Q
        return np.array([I_out, Q_out])

    def output(self, t, x, xd, u):
        if self.clock:
            return xd

        # Stateless case: compute dynamically
        I_in, Q_in = u[0], u[1]
        if self.fading == "rayleigh":
            h_I = self.rng.normal(0.0, 1.0 / np.sqrt(2.0))
            h_Q = self.rng.normal(0.0, 1.0 / np.sqrt(2.0))
        elif self.fading == "rician":
            h_I = self.rng.normal(0.5, 0.5)
            h_Q = self.rng.normal(0.5, 0.5)
        else:
            h_I, h_Q = 1.0, 0.0

        n_I = self.rng.normal(0.0, self.noise_std)
        n_Q = self.rng.normal(0.0, self.noise_std)

        I_out = I_in * h_I - Q_in * h_Q + n_I
        Q_out = I_in * h_Q + Q_in * h_I + n_Q
        return np.array([I_out, Q_out])
