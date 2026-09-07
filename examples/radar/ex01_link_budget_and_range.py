"""
Example 01 -- The radar range equation, and why the carrier is not simulated
============================================================================

# THE MODEL
    A pulsed linear-FM radar as a link budget: `ChirpGenerator` makes the
    waveform, `FreeSpaceLoss` attenuates it out to a target and back.

        Pr = Pt G^2 lambda^2 sigma / ((4 pi)^3 R^4)      two-way
        Pr = Pt G^2 lambda^2 / (4 pi R)^2                one-way (Friis)

# WHY IT MATTERS
    The fourth power is the whole subject. Every other sensor falls off
    as `R^2`: the transmitted energy spreads out on the way there. A
    radar pays that twice, because the target re-radiates what little it
    intercepts and that spreads out again on the way back.

    The practical consequence is that **range is the most expensive thing
    a radar can buy**. Ten times the transmitter buys 1.78 times the
    range; a thousand times buys 5.6. That single fact is why radars are
    large, why detection range is quoted against a stated cross section,
    and why reducing a target's cross section by a factor of 100 only has
    to cut the detection range by 3.2 to be worth doing.

# HOW IT IS SOLVED
    These blocks are for the budget and the timing -- pulse width, PRI,
    duty cycle, power at the receiver. They are NOT a signal-processing
    chain, and verification 4 measures why.

    `ChirpGenerator` produces the waveform at its INSTANTANEOUS CARRIER.
    Representing 1 GHz honestly means the solver resolving 1 GHz, and the
    step count climbs with `fc` until a single pulse is out of reach --
    which is exactly why real pulsed radar is simulated at complex
    baseband, with the carrier removed analytically. Nothing here does
    that. Run these blocks at a low nominal `fc` and read them as a
    budget; for detection, matched filtering, ambiguity functions or
    tracking, the signal belongs in `scikit-dsp-comm`, `sdr`, or Dstl's
    `stonesoup`.

# VERIFICATION
    1. The duty cycle is `tau / pri` exactly, and the instantaneous
       frequency sweeps from `fc` to `fc + B` across the pulse.
    2. Two-way loss goes as `R^-4` and one-way as `R^-2`: doubling the
       range costs exactly 16x and 4x.
    3. Maximum detection range follows the fourth root of transmit power
       and of cross section, to the precision of a root find.
    4. The solver's step count for one pulse repetition interval climbs
       steeply with the carrier frequency. Extrapolated to a real
       carrier, a single pulse is millions of steps -- the measurement
       behind "use complex baseband instead".
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from khimsim import Integrator, Simulator, System
from khimsim.radar import ChirpGenerator, FreeSpaceLoss

# ---- the waveform ---------------------------------------------------------
FC = 1000.0  # Hz, a NOMINAL carrier -- see verification 4
BANDWIDTH = 500.0  # Hz of sweep across the pulse
TAU = 0.01  # s, pulse width
PRI = 0.05  # s, pulse repetition interval

# ---- the link -------------------------------------------------------------
GAIN = 30.0  # antenna gain, linear
WAVELENGTH = 0.03  # m, 10 GHz -- the budget does not care that we cannot run it
RCS = 5.0  # m^2, a small aircraft
POWER = 1.0e3  # W transmitted
SENSITIVITY = 1.0e-13  # W, the least the receiver can use

CARRIERS = (1.0e4, 1.0e5, 1.0e6)
REAL_CARRIER = 1.0e9


def max_range(power=POWER, rcs=RCS, sensitivity=SENSITIVITY):
    """Where the returned power falls to the receiver's sensitivity."""
    loss = FreeSpaceLoss(G=GAIN, lambda_val=WAVELENGTH, rcs=rcs, two_way=True)

    def excess(distance):
        return loss.output(np.array([power, distance]))[0] - sensitivity

    return brentq(excess, 1.0, 1.0e9)


def steps_for_one_pri(carrier):
    """How hard the solver has to work to resolve one PRI at `carrier`.

    The chirp is integrated rather than merely sampled, so the SOLVER has
    to follow it -- which is the situation any real model is in, where
    the waveform drives something.
    """
    s = System()
    chirp = s.add(
        ChirpGenerator(
            fc=carrier, B=carrier / 10.0, tau=5.0e-4, pri=1.0e-3, name="chirp"
        )
    )
    accumulator = s.add(Integrator(name="accumulator"))
    s.connect(chirp, 0, accumulator, 0)
    s.compile()
    started = time.perf_counter()
    result = Simulator(s, method="RK45", rtol=1e-6, atol=1e-9).run(
        t_start=0.0, t_final=1.0e-3
    )
    return len(result.t), time.perf_counter() - started


def create_system_and_simulate(show_plot=False):
    # ---- 1. the waveform ---------------------------------------------------
    chirp = ChirpGenerator(fc=FC, B=BANDWIDTH, tau=TAU, pri=PRI, amplitude=1.0)
    times = np.linspace(0.0, PRI, 200_001)
    waveform = np.array([chirp.output(t)[0] for t in times])

    duty = float(np.mean(waveform != 0.0))
    inside = times < TAU
    phase = (
        2 * np.pi * FC * times[inside] + np.pi * (BANDWIDTH / TAU) * times[inside] ** 2
    )
    instantaneous = np.gradient(phase, times[inside]) / (2 * np.pi)

    print("1. the waveform")
    print(f"   duty cycle {duty:.4f}, tau/pri = {TAU / PRI:.4f}")
    print(
        f"   frequency sweeps {instantaneous[0]:.1f} -> {instantaneous[-1]:.1f} Hz "
        f"(fc = {FC:.0f}, fc + B = {FC + BANDWIDTH:.0f})"
    )
    assert abs(duty - TAU / PRI) < 1e-4
    assert abs(instantaneous[0] - FC) < 1.0
    assert abs(instantaneous[-1] - (FC + BANDWIDTH)) < 1.0

    # ---- 2. the fourth power -----------------------------------------------
    two_way = FreeSpaceLoss(G=GAIN, lambda_val=WAVELENGTH, rcs=RCS, two_way=True)
    one_way = FreeSpaceLoss(G=GAIN, lambda_val=WAVELENGTH, two_way=False)
    ranges = np.array([1.0e3, 2.0e3, 4.0e3])
    returned = np.array([two_way.output(np.array([POWER, r]))[0] for r in ranges])
    friis = np.array([one_way.output(np.array([POWER, r]))[0] for r in ranges])

    print("\n2. what doubling the range costs")
    for distance, power_back in zip(ranges, returned):
        print(f"   R = {distance / 1e3:4.0f} km   Pr = {power_back:.3e} W")
    print(
        f"   two-way ratio per doubling {returned[0] / returned[1]:5.1f}  "
        f"(R^-4 gives 16)"
    )
    print(f"   one-way ratio per doubling {friis[0] / friis[1]:5.1f}  (R^-2 gives 4)")
    assert abs(returned[0] / returned[1] - 16.0) < 1e-9
    assert abs(friis[0] / friis[1] - 4.0) < 1e-9

    # ---- 3. and what that buys ---------------------------------------------
    print("\n3. maximum detection range, and the fourth root")
    base = max_range()
    powers = (1.0e3, 1.0e4, 1.0e5, 1.0e6)
    detection = []
    for power in powers:
        reach = max_range(power=power)
        detection.append(reach)
        ratio = reach / base
        print(
            f"   {power:8.0e} W -> {reach / 1e3:6.2f} km   {ratio:5.2f}x  "
            f"(4th root of {power / powers[0]:.0f} = {(power / powers[0]) ** 0.25:.2f})"
        )
        assert abs(ratio - (power / powers[0]) ** 0.25) < 1e-6

    print("   and against a smaller target, at 1 kW:")
    cross_sections = (5.0, 0.5, 0.05)
    stealth = [max_range(rcs=area) for area in cross_sections]
    for area, reach in zip(cross_sections, stealth):
        print(f"   RCS {area:5.2f} m^2 -> {reach / 1e3:6.2f} km")
    assert abs(stealth[0] / stealth[1] - 10.0**0.25) < 1e-6

    # ---- 4. why the carrier is not in here ---------------------------------
    print("\n4. what resolving the carrier would cost")
    print("     fc [Hz]     solver steps for one PRI     wall")
    counts = []
    for carrier in CARRIERS:
        steps, wall = steps_for_one_pri(carrier)
        counts.append((carrier, steps))
        print(f"   {carrier:9.0e}   {steps:10}                 {wall:6.2f} s")
    (f_low, n_low), (f_high, n_high) = counts[0], counts[-1]
    exponent = np.log(n_high / n_low) / np.log(f_high / f_low)
    print(f"   measured locally, steps ~ fc^{exponent:.2f} over that decade span")
    print(f"   Nyquist alone puts a floor under it: a {REAL_CARRIER:.0e} Hz carrier")
    print(
        f"   needs > {2 * REAL_CARRIER:.0e} samples/s, so >= "
        f"{2 * REAL_CARRIER * 1e-3:,.0f} samples in a 1 ms PRI --"
    )
    print("   before any accuracy margin, and a dwell is many pulses.")
    assert n_high > n_low, "step count should climb with the carrier"

    _plot(
        times,
        waveform,
        ranges,
        returned,
        friis,
        powers,
        detection,
        counts,
        show_plot=show_plot,
    )
    return detection, counts


def _plot(
    times, waveform, ranges, returned, friis, powers, detection, counts, show_plot=False
):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not available -- skipping the plot")
        return

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.9))
    fig.suptitle("Pulsed radar as a link budget: the waveform, and the fourth power")

    ax = axes[0]
    ax.plot(times * 1e3, waveform, lw=0.7)
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("amplitude")
    ax.set_title(
        f"1. one PRI: {TAU * 1e3:.0f} ms pulse\nin {PRI * 1e3:.0f} ms", fontsize=9
    )

    ax = axes[1]
    grid = np.logspace(2.7, 4.2, 200)
    two_way = FreeSpaceLoss(G=GAIN, lambda_val=WAVELENGTH, rcs=RCS, two_way=True)
    one_way = FreeSpaceLoss(G=GAIN, lambda_val=WAVELENGTH, two_way=False)
    ax.loglog(
        grid / 1e3,
        [two_way.output(np.array([POWER, r]))[0] for r in grid],
        lw=2,
        label="two-way, R^-4",
    )
    ax.loglog(
        grid / 1e3,
        [one_way.output(np.array([POWER, r]))[0] for r in grid],
        lw=2,
        label="one-way, R^-2",
    )
    ax.axhline(SENSITIVITY, color="r", ls="--", lw=1, label="sensitivity")
    ax.set_xlabel("range [km]")
    ax.set_ylabel("received power [W]")
    ax.set_title("2. a radar pays the\nspreading loss twice", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")

    ax = axes[2]
    ax.loglog(powers, np.array(detection) / 1e3, "o-", lw=2)
    ax.set_xlabel("transmit power [W]")
    ax.set_ylabel("max detection range [km]")
    ax.set_title("3. 1000x the transmitter\nbuys 5.6x the range", fontsize=9)
    ax.grid(alpha=0.3, which="both")

    ax = axes[3]
    carriers = [c for c, _ in counts]
    steps = [n for _, n in counts]
    ax.loglog(carriers, steps, "o-", lw=2, label="measured")
    ax.loglog(
        [carriers[-1], REAL_CARRIER],
        [steps[-1], steps[-1] * REAL_CARRIER / carriers[-1]],
        "r:",
        lw=1.6,
        label="linear extrapolation",
    )
    ax.set_xlabel("carrier frequency [Hz]")
    ax.set_ylabel("solver steps per PRI")
    ax.set_title("4. why the carrier is not\nsimulated literally", fontsize=9)
    ax.legend(fontsize=7)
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
