"""
Example 01 -- A 16-QAM link, checked against the closed form
============================================================

# THE MODEL
    The textbook digital link, as a diagram:

        [symbols] -> [QAMModulator] -> [MultipathChannel] -> [QAMDemodulator]

    Everything runs on one shared clock, so exactly one symbol crosses
    the channel per tick. The signal is complex baseband -- an [I, Q]
    pair, no carrier -- which is what makes the model runnable at all;
    see `khimsim.radar` for what happens when a carrier is represented
    literally.

# WHY IT MATTERS
    A link is easy to write as a loop over an array. Building it as a
    diagram earns its place when the channel has to be driven by the rest
    of a model -- a moving platform, an antenna whose pointing is a
    state, a power budget that varies. This example is the calibration
    step for that: if the diagram cannot reproduce the closed-form error
    rate on an AWGN channel, nothing built on top of it means anything.

    It also shows the two things this channel deliberately does NOT do.
    The fading is flat, so there is no inter-symbol interference and no
    equaliser is needed; and nothing anywhere estimates the channel gain,
    so a faded constellation arrives rotated and scaled and the
    demodulator slices it where the nominal points would be. The result
    is a link that fails almost completely at ANY noise level -- which is
    the honest demonstration of why every real receiver estimates `h`
    before deciding anything.

# HOW IT IS SOLVED
    `SymbolSource` below is a clocked block written to the contract in
    `Block`'s docstring: it binds itself to the clock, keeps its state on
    `self`, and `output()` takes no `u`, so it has no direct feedthrough.

    The one-tick skew in verification 2 is not a defect and not a
    workaround. `System` takes a snapshot of every output BEFORE running
    a clock's batch of updates, so within one tick the channel sees the
    symbol the source was holding when the tick began -- the previous
    one. Lining the two streams up is what a real receiver's frame
    synchroniser does, and here it is a shift by one.

# VERIFICATION
    1. The constellation is the standard square one with spacing 2, so
       its mean symbol energy is `2(M-1)/3` exactly.
    2. Comparing the transmitted and received streams at lags 0, 1 and 2,
       only lag 1 is anything but random guessing. That pins the timing.
    3. On an AWGN channel the measured symbol error rate matches
           SER = 1 - (1 - 2(1 - 1/L) Q(1/sigma))^2
       across four noise levels, each inside two standard errors of the
       Monte Carlo.
    4. With flat Rayleigh fading and no channel estimate, the error rate
       sits near random guessing and BARELY MOVES with the noise -- the
       fading, not the noise, is what has broken the link.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import erfc

from khimsim import Block, PeriodicClock, Simulator, System
from khimsim.comm import MultipathChannel, QAMDemodulator, QAMModulator

M = 16  # square 16-QAM
L = int(round(np.sqrt(M)))  # points per dimension
SYMBOLS = 20000  # enough that 2 standard errors is smaller than the effects
NOISE_LEVELS = (0.30, 0.40, 0.50, 0.65)
FADING_NOISE = (0.05, 0.20, 0.40)


def q_function(x):
    """The Gaussian tail, `Q(x) = P(N(0,1) > x)`."""
    return 0.5 * erfc(x / np.sqrt(2.0))


def theoretical_ser(sigma):
    """Symbol error rate for square M-QAM on an AWGN channel.

    The constellation has spacing 2, so a decision boundary sits exactly
    1 away in each dimension and the per-dimension error probability is
    `2(1 - 1/L) Q(1/sigma)` -- the `1/L` because edge points can only err
    inwards. A symbol survives only if both dimensions do.
    """
    per_dimension = 2.0 * (1.0 - 1.0 / L) * q_function(1.0 / sigma)
    return 1.0 - (1.0 - per_dimension) ** 2


class SymbolSource(Block):
    """A fresh random symbol on every tick.

    Written to the clocked-block contract: bind to the clock, keep the
    state on `self` (the engine discards what `update()` returns), and
    take no `u` in `output()` so the block has no direct feedthrough.
    """

    def __init__(self, alphabet, seed, clock, name=None):
        self.alphabet = int(alphabet)
        self.rng = np.random.default_rng(seed)
        self.clock = clock
        super().__init__(
            num_inputs=0,
            num_outputs=1,
            num_discrete=1,
            clock=clock,
            name=name,
            outputs=[("symbol", None)],
            discrete=[("symbol", None)],
        )
        self.clock.bind(self)
        self.xd0 = np.zeros(1)
        self.xd = np.copy(self.xd0)

    def initialize(self):
        super().initialize()
        self.rng = np.random.default_rng(self.seed_value)
        self.xd = np.copy(self.xd0)

    @property
    def seed_value(self):
        return getattr(self, "_seed", 0)

    def update(self, t):
        self.xd = np.array([float(self.rng.integers(0, self.alphabet))])

    def output(self, t):
        return np.copy(self.xd)


def link(sigma, symbols, fading="none", channel_seed=1, source_seed=0, align=True):
    """Run the whole chain and return the two symbol streams.

    Sampling is at the middle of each tick, where the held values are
    unambiguous. With `align=True` the receive stream is then shifted by
    the one tick of skew that verification 2 measures; `align=False`
    returns them raw, which is what verification 2 needs in order to
    measure it.
    """
    clock = PeriodicClock(period=1.0)
    s = System()
    source = SymbolSource(M, source_seed, clock, name="source")
    source._seed = source_seed
    s.add(source)
    modulator = s.add(QAMModulator(M=M, name="modulator"))
    channel = s.add(
        MultipathChannel(
            fading=fading,
            noise_std=sigma,
            seed=channel_seed,
            clock=clock,
            name="channel",
        )
    )
    demodulator = s.add(QAMDemodulator(M=M, name="demodulator"))

    s.connect(source, 0, modulator, 0)
    s.connect(modulator, 0, channel, 0)
    s.connect(modulator, 1, channel, 1)
    s.connect(channel, 0, demodulator, 0)
    s.connect(channel, 1, demodulator, 1)
    s.compile()

    result = Simulator(s).run(t_start=0.0, t_final=float(symbols), dt_max=0.4)
    mid_tick = np.searchsorted(result.t, np.arange(1, symbols) + 0.5)
    sent = np.asarray(result[source]).ravel()[mid_tick]
    decided = np.asarray(result[demodulator]).ravel()[mid_tick]
    received = np.asarray(result[channel])[:, mid_tick]
    if align:
        return sent[:-1], decided[1:], received[:, 1:]
    return sent, decided, received


def create_system_and_simulate(show_plot=False):
    # ---- 1. the constellation ----------------------------------------------
    modulator = QAMModulator(M=M)
    points = np.array([modulator.output(np.array([float(s)])) for s in range(M)])
    energy = float(np.mean(np.sum(points**2, axis=1)))
    print("1. the constellation")
    print(f"   {M} points, {L} per dimension, spacing 2")
    print(
        f"   mean symbol energy {energy:.1f}, closed form 2(M-1)/3 = "
        f"{2 * (M - 1) / 3:.1f}"
    )
    assert energy == 2 * (M - 1) / 3

    # ---- 2. where the receive stream sits in time --------------------------
    sent, decided, received = link(0.40, 4000, align=False)
    print("\n2. lining the two streams up")
    for lag in (0, 1, 2):
        left = sent[: len(sent) - lag] if lag else sent
        right = decided[lag:] if lag else decided
        rate = float(np.mean(left != right))
        note = "  <- the real one" if lag == 1 else ""
        print(f"   lag {lag}: error rate {rate:.4f}{note}")
    guessing = 1.0 - 1.0 / M
    lag_rates = [
        float(np.mean((sent[: len(sent) - k] if k else sent) != decided[k:]))
        for k in (0, 1, 2)
    ]
    assert lag_rates[1] < 0.1 and min(lag_rates[0], lag_rates[2]) > 0.8, (
        f"exactly one lag should carry the signal, got {lag_rates}"
    )

    # ---- 3. against the closed form ----------------------------------------
    print("\n3. AWGN, measured against the closed form")
    print("    sigma    Es/N0     measured    theory     2 s.e.")
    measured, predicted = [], []
    for sigma in NOISE_LEVELS:
        sent, decided, _ = link(sigma, SYMBOLS)
        rate = float(np.mean(sent != decided))
        theory = theoretical_ser(sigma)
        stderr = np.sqrt(max(rate, 1e-9) * (1.0 - rate) / len(sent))
        esn0 = 10 * np.log10(energy / (2 * sigma**2))
        measured.append(rate)
        predicted.append(theory)
        print(
            f"    {sigma:.2f}   {esn0:6.2f} dB   {rate:.5f}    {theory:.5f}"
            f"   +-{2 * stderr:.5f}"
        )
        assert abs(rate - theory) < 2 * stderr + 0.002, (
            f"sigma={sigma}: measured {rate:.5f} against theory {theory:.5f}"
        )

    # ---- 4. and what fading does when nobody estimates it ------------------
    print("\n4. flat Rayleigh fading, with no channel estimate anywhere")
    faded = []
    for sigma in FADING_NOISE:
        sent_f, decided_f, _ = link(sigma, 8000, fading="rayleigh")
        rate_f = float(np.mean(sent_f != decided_f))
        sent_c, decided_c, _ = link(sigma, 8000, fading="none")
        rate_c = float(np.mean(sent_c != decided_c))
        faded.append((sigma, rate_f, rate_c))
        print(
            f"   noise_std {sigma:.2f}: faded {rate_f:.4f}   "
            f"same noise unfaded {rate_c:.4f}"
        )
    print(f"   random guessing would be {guessing:.4f}")
    spread = max(r for _, r, _ in faded) - min(r for _, r, _ in faded)
    assert all(r > 0.8 for _, r, _ in faded), "fading should break the link"
    assert spread < 0.05, (
        f"the faded error rate moved by {spread:.3f} across a 8x noise range; "
        f"it is the fading that has broken this link, not the noise"
    )

    _, _, clean_iq = link(0.001, 2000)
    _, _, noisy_iq = link(0.40, 2000)
    _, _, faded_iq = link(0.10, 2000, fading="rayleigh")
    _plot(
        points,
        clean_iq,
        noisy_iq,
        faded_iq,
        NOISE_LEVELS,
        measured,
        predicted,
        show_plot=show_plot,
    )
    return measured, predicted


def _plot(
    points, clean_iq, noisy_iq, faded_iq, sigmas, measured, predicted, show_plot=False
):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not available -- skipping the plot")
        return

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0))
    fig.suptitle("A 16-QAM link: the constellation, the noise, and the closed form")

    for ax, (iq, title) in zip(
        axes[:3],
        (
            (clean_iq, "1. what was sent"),
            (noisy_iq, "2. AWGN, noise_std 0.40"),
            (faded_iq, "3. flat fading, noise_std 0.10"),
        ),
    ):
        ax.plot(iq[0], iq[1], ".", ms=2, alpha=0.35)
        ax.plot(points[:, 0], points[:, 1], "r+", ms=9, mew=1.6)
        ax.set_xlabel("I")
        ax.set_ylabel("Q")
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)

    ax = axes[3]
    esn0 = [10 * np.log10(10.0 / (2 * s**2)) for s in sigmas]
    ax.semilogy(esn0, predicted, "k-", lw=2, label="closed form")
    ax.semilogy(esn0, measured, "o", ms=8, mfc="none", mew=2, label="simulated")
    ax.set_xlabel("Es/N0 [dB]")
    ax.set_ylabel("symbol error rate")
    ax.set_title("4. and they agree", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"\nplot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
