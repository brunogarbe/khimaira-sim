"""
Radar: a waveform source and the link budget it flies through.

`ChirpGenerator` produces a pulsed linear-FM waveform and `FreeSpaceLoss`
attenuates it, one-way (Friis) or two-way (the radar range equation).
Between them they are a link budget written as a diagram, which is what
they are for -- power at the receiver against range, aperture and cross
section.

What this is not
----------------
It is not a signal-processing chain. The chirp is generated at the
INSTANTANEOUS carrier frequency, so representing a 1 GHz carrier honestly
means the solver resolving 1 GHz, and a run of any useful length is
impossible. That is a real limit, not a tuning problem: pulsed radar is
normally simulated at complex baseband, with the carrier removed
analytically, and nothing here does that.

Use these blocks with a low nominal `fc` to study timing, duty cycle and
the range equation, which is where a time-domain diagram earns its place.
For detection, matched filtering, ambiguity functions or tracking, the
signal belongs in a dedicated package -- `scikit-dsp-comm` or `sdr` for
the waveform side, and Dstl's `stonesoup` for tracking, which consumes
detections and is the natural downstream of a blocksim sensor model.

The two-way form of `FreeSpaceLoss` folds gain, wavelength and radar
cross section into the standard `Pr = Pt G^2 lambda^2 sigma /
((4 pi)^3 R^4)`; the one-way form is Friis. Both are free space only --
no atmospheric absorption, no multipath, no ground clutter.
"""

import numpy as np
from .core import Block

__all__ = ["ChirpGenerator", "FreeSpaceLoss"]


class ChirpGenerator(Block):
    """Stateless Linear Frequency Modulated (LFM) pulsed radar waveform source block.
    Outputs:
    
      [0]: chirp (instantaneous signal value)
    """

    def __init__(self, fc=1e6, B=1e5, tau=1e-3, pri=1e-2, amplitude=1.0, name=None):
        self.fc = float(fc)
        self.B = float(B)
        self.tau = float(tau)
        self.pri = float(pri)
        self.amplitude = float(amplitude)

        super().__init__(
            num_inputs=0, num_outputs=1, name=name, outputs=[("chirp", None)]
        )

    def output(self, t):
        # Determine time within current pulse repetition interval (PRI)
        t_pri = t % self.pri

        # Inside pulse width (tau), generate chirp; otherwise return 0.0
        if t_pri < self.tau:
            val = self.amplitude * np.cos(
                2.0 * np.pi * self.fc * t_pri + np.pi * (self.B / self.tau) * (t_pri**2)
            )
            return np.array([val])
        return np.array([0.0])


class FreeSpaceLoss(Block):
    """Free space path loss attenuation block.
    Supports both one-way Friis transmission loss and two-way radar equation loss.
    Inputs:
    
      [0]: Pt (transmitted power, W)
      [1]: d (distance to target, m)
    
    Outputs:
    
      [0]: Pr (received power, W)
    """

    def __init__(self, G=1.0, lambda_val=0.3, rcs=1.0, two_way=True, name=None):
        self.G = float(G)
        self.lambda_val = float(lambda_val)
        self.rcs = float(rcs)
        self.two_way = bool(two_way)

        super().__init__(
            num_inputs=2,
            num_outputs=1,
            name=name,
            inputs=[("Pt", "W"), ("d", "m")],
            outputs=[("Pr", "W")],
        )

    def output(self, u):
        Pt = max(float(u[0]), 0.0)
        d = max(float(u[1]), 1e-9)  # Avoid division by zero

        if self.two_way:
            # Two-way radar equation path loss: Pr = Pt * (G^2 * lambda^2 * rcs) / ((4 * pi)^3 * d^4)
            val = (
                Pt
                * (self.G**2 * self.lambda_val**2 * self.rcs)
                / (((4.0 * np.pi) ** 3) * (d**4))
            )
        else:
            # One-way Friis transmission loss: Pr = Pt * G^2 * lambda^2 / (4 * pi * d)^2
            val = Pt * (self.G**2 * self.lambda_val**2) / ((4.0 * np.pi * d) ** 2)

        return np.array([val])
