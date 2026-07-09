import numpy as np
from .core import Block

__all__ = ['FIRFilter', 'WhiteNoise']

class FIRFilter(Block):
    """
    Discrete-time Finite Impulse Response (FIR) filter block.
    Implements:
      y[k] = b[0]*u[k] + b[1]*u[k-1] + ... + b[N]*u[k-N]
    Inputs:
      [0]: u (input signal)
    Outputs:
      [0]: y (filtered output signal)
    """
    def __init__(self, b, clock, name=None):
        self.b = np.asarray(b, dtype=float)
        self.clock = clock
        self.N = len(self.b)
        
        # We store the last (N - 1) inputs as discrete states
        # discrete state xd = [u[k-1], u[k-2], ..., u[k-N+1]]
        num_discrete = self.N - 1
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            num_discrete=num_discrete,
            clock=clock,
            name=name,
            inputs=[("u", None)],
            outputs=[("y", None)],
            discrete=[(f"u_delay_{i}", None) for i in range(num_discrete)]
        )
        self.xd0 = np.zeros(num_discrete, dtype=float)

    def update(self, t, xd, u):
        # Shift delay line and insert current input u[k] at front
        if self.N > 1:
            new_xd = np.zeros_like(xd)
            new_xd[0] = u[0]
            if self.N > 2:
                new_xd[1:] = xd[:-1]
            return new_xd
        return xd

    def output(self, t, xd, u):
        # y[k] = b[0]*u[k] + b[1]*xd[0] + b[2]*xd[1] + ...
        val = self.b[0] * u[0]
        if self.N > 1:
            val += np.sum(self.b[1:] * xd)
        return np.array([val])


class WhiteNoise(Block):
    """
    Gaussian White Noise generator block.
    If bound to a clock, it updates the random value only on clock ticks (sample & hold).
    If stateless (no clock), it generates a new random value on every output evaluation.
    Inputs: None
    Outputs:
      [0]: noise value
    """
    def __init__(self, mean=0.0, std=1.0, seed=None, clock=None, name=None):
        self.mean = float(mean)
        self.std = float(std)
        self.rng = np.random.default_rng(seed)
        self.clock = clock
        
        num_discrete = 1 if clock else 0
        super().__init__(
            num_inputs=0,
            num_outputs=1,
            num_discrete=num_discrete,
            clock=clock,
            name=name,
            outputs=[("noise", None)],
            discrete=[("noise_hold", None)] if clock else None
        )
        if clock:
            self.xd0 = np.array([self.mean])

    def update(self, t, xd):
        return np.array([self.rng.normal(self.mean, self.std)])

    def output(self, t, x, xd, u):
        if self.clock:
            return xd
        return np.array([self.rng.normal(self.mean, self.std)])
