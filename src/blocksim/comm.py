"""
Digital communications: modulation, a channel, and demodulation.

`QAMModulator` maps bits to complex symbols, `MultipathChannel` applies
flat Rayleigh or Rician fading and additive Gaussian noise, and
`QAMDemodulator` decides which symbol was sent. Wired in a line they are
the textbook link, and the reason to build one in a simulator rather than
in a loop is that the channel can then be driven by the rest of a diagram
-- a moving platform, an antenna whose pointing is a state.

The channel redraws its fading gain and noise on every clock tick when
bound to a clock, and on every evaluation when it is not. Bind it: an
unbound channel is re-randomised at whatever times the integrator happens
to probe, which is not a sample rate.

Baseband and symbol-rate
------------------------
These blocks work at complex baseband: there is no carrier, and time is
measured in symbols rather than in cycles. That is what makes the model
runnable at all -- see `blocksim.radar` for what happens when a carrier is
represented literally.

What is not modelled
--------------------
No pulse shaping, no timing or carrier recovery, no coding, no
equalisation.

The fading is FLAT despite the block's name: one complex gain applied to
the whole signal, with no delay spread. That means no frequency
selectivity and therefore no inter-symbol interference, which is why no
equaliser is needed here and also why this channel cannot show you why
one would be. It has no Doppler spectrum either -- successive draws are
independent rather than correlated in time, so it is not a Jakes or
Clarke model and a fade lasts exactly one sample.

For anything where those matter -- BER curves against theory, coded
performance, realistic fading -- the specialist libraries do it properly:
`scikit-commpy` and `sdr` both have the modulation, channel and coding
chain, and `sionna` if the answer needs to be differentiable.
"""

import numpy as np
from .core import Block

__all__ = ["MultipathChannel", "QAMDemodulator", "QAMModulator"]


class QAMModulator(Block):
    """Discrete-time Square QAM Modulator block.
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
    """Discrete-time Square QAM Demodulator block.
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
    """Flat fading and additive Gaussian noise on a complex baseband pair.

    Inputs  : [I_in, Q_in]        Outputs : [I_out, Q_out]

        (I_out + j Q_out) = h (I_in + j Q_in) + n

    `fading="rayleigh"` draws `h` from a circularly symmetric complex
    Gaussian of unit average power, `"rician"` adds a deterministic
    component, and anything else (`"none"`) leaves `h = 1` for a pure
    AWGN channel. `noise_std` is the standard deviation PER DIMENSION,
    so the complex noise has variance `2 noise_std^2`.

    Clocked or not, and why it matters
    ----------------------------------
    Pass `clock=` and the gain and noise are drawn once per tick and
    held -- one draw per symbol, which is what a channel means. Leave it
    out and they are redrawn on *every evaluation*, at whatever times the
    integrator happens to probe; that is not a sample rate. Bind it.

    A clocked block owns its held value on `self`, and `output()` returns
    that, so it has no direct feedthrough and breaks algebraic loops --
    see `Block`'s docstring for the contract. This block used to get it
    wrong in both possible ways at once: it never called `clock.bind()`,
    so `update()` was never reached, and it read the held value from an
    `xd` argument that the engine always passes as `None`. A clocked
    channel emitted NaN. Nothing caught it because nothing had clocked
    one.

    The fading is FLAT: one complex gain across the whole signal, no
    delay spread, so no frequency selectivity and no inter-symbol
    interference. Successive draws are independent rather than correlated
    in time, so this is not a Jakes or Clarke model and a fade lasts
    exactly one sample. And nothing here estimates `h` -- the demodulator
    sees the rotated, scaled constellation as it arrives. The module
    docstring says what to reach for when those matter.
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
            # declaring a clock records it; binding is what makes the tick
            # actually reach update()
            self.clock.bind(self)
            self.xd0 = np.zeros(2, dtype=float)
            self.xd = np.copy(self.xd0)

    @property
    def has_direct_feedthrough(self):
        """A held sample cannot depend on the input in the present
        instant, so a clocked channel breaks algebraic loops. Unclocked,
        the output is computed from `u` and it does not."""
        return self.clock is None

    def initialize(self):
        super().initialize()
        if self.clock:
            self.xd = np.copy(self.xd0)

    def _propagate(self, u):
        """One draw of the channel, applied to the current input."""
        in_phase, quadrature = float(u[0]), float(u[1])

        if self.fading == "rayleigh":
            gain_i = self.rng.normal(0.0, 1.0 / np.sqrt(2.0))
            gain_q = self.rng.normal(0.0, 1.0 / np.sqrt(2.0))
        elif self.fading == "rician":
            # K-factor of 1: equal deterministic and diffuse power
            gain_i = self.rng.normal(0.5, 0.5)
            gain_q = self.rng.normal(0.5, 0.5)
        else:
            gain_i, gain_q = 1.0, 0.0

        noise_i = self.rng.normal(0.0, self.noise_std)
        noise_q = self.rng.normal(0.0, self.noise_std)

        return np.array(
            [
                in_phase * gain_i - quadrature * gain_q + noise_i,
                in_phase * gain_q + quadrature * gain_i + noise_q,
            ]
        )

    def update(self, t, u):
        # the engine DISCARDS what update() returns, so the held value has
        # to be assigned on self -- the same pattern as DiscreteSpaceState
        self.xd = self._propagate(u)

    def output(self, t, u):
        return np.copy(self.xd) if self.clock else self._propagate(u)
