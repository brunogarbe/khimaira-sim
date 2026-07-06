"""
Example 10 -- Digital low-pass filtering of a noisy signal
==========================================================

THE MODEL
    A slow sine is corrupted by zero-mean Gaussian noise that changes at
    every sampling instant, then cleaned by a first-order digital IIR
    low-pass filter running on the same clock:

        e_k = sin(w t_k) + n_k                (sampled, Ts = 0.1 s)
        H(z) = (1 - a) / (z - a),  a = 0.8
        =>  y_k = a y_{k-1} + (1 - a) e_{k-1}     (difference equation)

WHY IT MATTERS
    This is the bread-and-butter operation of every embedded system:
    smooth a noisy ADC reading before using it. The exponential smoother
    H(z) costs one multiply-accumulate per sample and attenuates white
    noise VARIANCE by the analytic factor (1-a)/(1+a) (= 1/9 here, a 3x
    reduction in standard deviation), at the price of group delay on the
    signal. It also demonstrates SAMPLED-DATA semantics: all discrete
    blocks share ONE PeriodicClock, so the noise source and the filter
    update as a single simultaneous batch -- the filter samples its input
    with the values that were valid just before the tick.

HOW IT IS SOLVED
    Random and DiscreteFilter are clocked blocks: the Scheduler splits the
    timeline into regions at the shared clock's ticks, and both blocks'
    update() run at each region start (reading pre-update outputs, so
    intra-batch order does not matter). Between ticks all outputs hold.
    There are no continuous states, so the engine samples on a grid.

VERIFICATION (analytic)
    The difference equation has the exact closed-form (convolution) solution

        y_n = (1 - a) * sum_{j=0}^{n-1} a^(n-1-j) e_j,

    which we evaluate from the reproducible noise sequence (seeded rng)
    and assert sample-by-sample to 1e-9. The noise-attenuation benefit is
    asserted by comparing RMS errors of raw vs filtered signal.
"""
import os
import numpy as np
from khimsim import (System, Simulator, Sine, Random, Sum,
                     DiscreteFilter, PeriodicClock)


def out_idx(sys, blk, port=0):
    return sys.blocks_spec[blk].output_index[port]


def main():
    Ts, a = 0.1, 0.8
    f_sig = 0.05                     # signal at 0.05 Hz -- well inside passband
    w = 2 * np.pi * f_sig
    std, seed = 0.4, 12345
    T_end = 20.0
    n_ticks = int(round(T_end / Ts))

    clk = PeriodicClock(period=Ts, name="sample_clock")   # ONE shared clock

    sys = System()
    sig = sys.add(Sine(amplitude=1.0, frequency=w, name="signal"))
    noise = sys.add(Random(mean=0.0, std=std, clock=clk, seed=seed, name="noise"))
    mix = sys.add(Sum(signs="++", name="mix"))
    filt = sys.add(DiscreteFilter(num=[1.0 - a], den=[1.0, -a], clock=clk,
                                  name="lpf"))
    sys.connect(sig, 0, mix, 0)
    sys.connect(noise, 0, mix, 1)
    sys.connect(mix, 0, filt, 0)

    t, y = Simulator(sys).run(0.0, T_end, dt_max=Ts / 4)

    # ---- reconstruct the exact sampled sequences the filter saw -----------
    # Random draws once at construction (value active until the first tick's
    # update) and once per tick thereafter; updates read PRE-update outputs,
    # so at tick k the filter input is  e_k = sin(w t_k) + draw_k.
    rng = np.random.default_rng(seed)
    draws = rng.normal(0.0, std, n_ticks + 1)
    tk = Ts * np.arange(n_ticks)
    e = np.sin(w * tk) + draws[:n_ticks]

    # closed-form solution of  y_k = a y_{k-1} + (1-a) e_{k-1},  y_0 = 0
    y_exact = np.zeros(n_ticks)
    for n in range(1, n_ticks):
        y_exact[n] = (1 - a) * np.sum(a ** (n - 1 - np.arange(n)) * e[:n])

    # sample the held filter output midway through each tick interval
    idx = np.searchsorted(t, tk + Ts / 2)
    y_filt = y[out_idx(sys, filt), :][idx]

    err = np.max(np.abs(y_filt - y_exact))
    print(f"max |sim - closed-form difference equation| = {err:.3e}")
    assert err < 1e-9, "filter output must equal the analytic convolution sum"

    # ---- does it actually clean the signal? -------------------------------
    clean = np.sin(w * tk)
    rms_raw = np.sqrt(np.mean((e - clean) ** 2))
    rms_filt = np.sqrt(np.mean((y_filt - clean) ** 2))
    reduction_theory = np.sqrt((1 - a) / (1 + a))      # white-noise std gain: 1/3
    print(f"RMS error: raw {rms_raw:.3f} -> filtered {rms_filt:.3f} "
          f"(pure-noise theory factor {reduction_theory:.3f})")
    assert rms_filt < 0.6 * rms_raw, "filter failed to attenuate the noise"

    _plot(t, y, sys, sig, mix, filt, tk, y_exact)
    print("ex10 OK -- all assertions passed")


def _plot(t, y, sys, sig, mix, filt, tk, y_exact):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure(figsize=(9, 4))
    plt.plot(t, y[out_idx(sys, mix), :], color="0.7", lw=0.8, label="noisy input")
    plt.plot(t, y[out_idx(sys, sig), :], "k--", lw=1, label="clean signal")
    plt.step(t, y[out_idx(sys, filt), :], where="post", label="digital LPF output")
    plt.xlabel("t [s]"); plt.legend(); plt.title("Digital low-pass filtering (Ts=0.1, a=0.8)")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex10_digital_lowpass_noise.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
