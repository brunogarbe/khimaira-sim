"""
Example 01 -- ARINC 429: what the bus costs a control loop
==========================================================

# THE MODEL
    An air data computer measures a first-order plant and publishes the
    measurement on an ARINC 429 line; a flight control computer listens
    and closes a proportional loop back onto the plant.

        plant:  x' = -x + u          (u is the commanded input)
        ADC:    label 0o203 at RATE_HZ, BNR, full scale FULL_SCALE
        FCC:    u = K (r - y_bus)

    The bus sits between the sensor and the controller, so the loop closes
    around a signal that is SAMPLED at the label rate, DELAYED by one word
    time, and QUANTISED to 18 bits of the label's full scale.

# WHY IT MATTERS
    A control loop designed against the continuous measurement and then
    flown over a data bus is a different loop. The interesting failure is
    not that it gets slower -- a stale measurement understates the plant
    output, so the controller drives HARDER at first and the response
    actually rises sooner. What it loses is phase margin, and that shows
    up as ringing. Here the same gain K = 4 is well damped at a 50 Hz
    label, still fine at 5 Hz, and rings at half the sample rate at 2 Hz.
    The label rate is a control design parameter, and this is the kind of
    simulation that prices it.

# HOW IT IS SOLVED
    `Arinc429Transmitter` interleaves its labels onto one wire, one word
    at a time, holding the line for 32 bit times plus a gap.
    `Arinc429Receiver` is bound to the transmitter's completion clock, so
    it decodes a word only once the last bit is on the wire -- the
    transport delay falls out of the timing rather than being bolted on
    as a separate delay block.

# VERIFICATION
    1. The words actually transmitted equal the configured rates, and the
       measured line utilisation matches the arithmetic.
    2. Once settled, the decoded value differs from the plant only by BNR
       quantisation -- a few LSBs of the label's full scale.
    3. At 50 Hz the bus loop is indistinguishable from the ideal one;
       overshoot grows monotonically as the label rate falls, and at 2 Hz
       the loop rings at half the sample rate.
    4. A low-speed line asked to carry more than it can reports the
       shortfall instead of silently inventing bandwidth.
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import (
    Arinc429Label,
    Arinc429Receiver,
    Arinc429Transmitter,
    Block,
    Gain,
    Simulator,
    Step,
    Sum,
    System,
    wire_arinc429,
)

K = 4.0  # proportional gain
FULL_SCALE = 4.0  # BNR full scale of the label
LABEL = 0o203
RATE_FAST, RATE_MID, RATE_SLOW = 50.0, 5.0, 2.0  # label refresh rates [Hz]
T_STEP, T_FINAL = 0.5, 6.0


class Plant(Block):
    """x' = -x + u, y = x."""

    def __init__(self, name="plant"):
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            num_states=1,
            name=name,
            states=[("x", None)],
        )

    def derivative(self, t, x, u):
        return -x + u

    def output(self, t, x):
        return x


def build_loop(rate_hz=RATE_FAST, speed="high", over_the_bus=True):
    """The same loop, closed either on the raw signal or over the bus."""
    sys = System()
    plant = Plant()
    reference = Step(step_time=T_STEP, initial_value=0.0, step_value=1.0, name="ref")
    error = Sum(signs="+-", name="error")
    gain = Gain(K=K, name="fcc")

    for blk in (plant, reference, error, gain):
        sys.add(blk)
    sys.connect(reference, 0, error, 0)
    sys.connect(error, 0, gain, 0)
    sys.connect(gain, 0, plant, 0)

    if not over_the_bus:
        sys.connect(plant, 0, error, 1)
        return sys, plant, None, None

    label = Arinc429Label(LABEL, rate_hz=rate_hz, max_value=FULL_SCALE, name="alpha")
    tx = Arinc429Transmitter([label], speed=speed, name="adc")
    rx = Arinc429Receiver([label], name="fcc_rx")
    sys.add(tx)
    sys.add(rx)
    sys.connect(plant, 0, tx, 0)  # the plant output goes on the wire
    wire_arinc429(sys, tx, rx)
    sys.connect(rx, 0, error, 1)  # and the decoded value closes the loop
    return sys, plant, tx, rx


def _run(**kwargs):
    sys, plant, tx, rx = build_loop(**kwargs)
    res = Simulator(sys).run(0.0, T_FINAL, dt_max=1e-3)
    return res, plant, tx, rx


def _overshoot(res, plant):
    """Peak excursion above the commanded steady state, in percent."""
    y = np.asarray(res[plant]).ravel()
    steady = K / (1.0 + K)
    return max(0.0, 100.0 * (y.max() - steady) / steady)


def create_system_and_simulate(show_plot=False):
    res_ideal, plant_i, _, _ = _run(over_the_bus=False)
    res_fast, plant_f, tx_f, rx_f = _run(rate_hz=RATE_FAST)
    res_mid, plant_m, tx_m, rx_m = _run(rate_hz=RATE_MID)
    res_slow, plant_s, tx_s, rx_s = _run(rate_hz=RATE_SLOW)

    # ---- 1. the line carries exactly what was asked of it ------------------
    expected_words = int(RATE_FAST * T_FINAL)
    print(f"words sent = {tx_f.words_sent} (expected {expected_words})")
    assert abs(tx_f.words_sent - expected_words) <= 1
    assert rx_f.parity_errors == 0

    util = tx_f.measured_utilisation(T_FINAL)
    print(
        f"line utilisation = {100 * util:.2f}% measured, "
        f"{100 * tx_f.scheduled_utilisation:.2f}% scheduled (gap included)"
    )
    assert np.isclose(util, tx_f.words_sent * tx_f.word_time / T_FINAL)

    # ---- 2. settled, the wire costs only quantisation ----------------------
    quantum = FULL_SCALE / 2**18
    settled = res_fast.t > T_FINAL - 1.0
    truth = np.asarray(res_fast[plant_f]).ravel()[settled]
    decoded = np.asarray(res_fast[rx_f])[0][settled]
    hold_error = float(np.max(np.abs(decoded - truth)))
    print(
        f"settled error off the wire = {hold_error:.2e} "
        f"({hold_error / quantum:.1f} BNR quanta of {quantum:.2e})"
    )
    assert hold_error < 5 * quantum, "settled, only quantisation should remain"

    # ---- 3. phase margin is what the label rate buys -----------------------
    overshoots = {
        "ideal": _overshoot(res_ideal, plant_i),
        f"{RATE_FAST:.0f} Hz": _overshoot(res_fast, plant_f),
        f"{RATE_MID:.0f} Hz": _overshoot(res_mid, plant_m),
        f"{RATE_SLOW:.0f} Hz": _overshoot(res_slow, plant_s),
    }
    for tag, value in overshoots.items():
        print(f"overshoot, {tag:>6} = {value:6.2f}%")

    values = list(overshoots.values())
    assert all(a <= b + 1e-3 for a, b in zip(values, values[1:])), (
        "overshoot must grow monotonically as the label rate falls"
    )
    assert overshoots[f"{RATE_FAST:.0f} Hz"] < 0.5, "50 Hz should be as good as ideal"
    assert overshoots[f"{RATE_SLOW:.0f} Hz"] > 5.0, "2 Hz should ring visibly"

    ideal_vs_fast = np.max(
        np.abs(
            np.asarray(res_fast[plant_f]).ravel()
            - np.interp(res_fast.t, res_ideal.t, np.asarray(res_ideal[plant_i]).ravel())
        )
    )
    print(f"50 Hz bus vs ideal: max difference = {ideal_vs_fast:.3e}")
    assert ideal_vs_fast < 0.02

    # the ringing at 2 Hz sits at half the sample rate
    period = _ring_period(res_slow.t, np.asarray(res_slow[plant_s]).ravel())
    print(f"2 Hz loop rings with period {period:.3f} s (2 sample periods = 1.0 s)")
    assert np.isclose(period, 2.0 / RATE_SLOW, atol=0.1)

    # ---- 4. an oversubscribed line reports the shortfall -------------------
    crowded = [
        Arinc429Label(0o200 + i, rate_hz=100.0, max_value=1.0, name=f"l{i}")
        for i in range(20)
    ]
    crowded_tx = Arinc429Transmitter(crowded, speed="low", name="crowded")
    print(
        f"20 labels at 100 Hz on a low-speed line would need "
        f"{100 * crowded_tx.scheduled_utilisation:.0f}% of the wire"
    )
    assert crowded_tx.scheduled_utilisation > 1.0, "this cannot fit and must say so"

    _plot(
        (res_ideal, plant_i),
        (res_fast, plant_f),
        (res_mid, plant_m, rx_m),
        (res_slow, plant_s),
        show_plot,
    )
    print("-- all assertions passed --")


def _ring_period(t, y):
    """Mean spacing of the upward zero crossings about the steady state."""
    steady = K / (1.0 + K)
    after = t > 1.0
    t, centred = t[after], y[after] - steady
    crossings = t[:-1][(centred[:-1] < 0) & (centred[1:] >= 0)]
    return float(np.mean(np.diff(crossings))) if crossings.size > 1 else np.nan


def _plot(ideal, fast, mid, slow, show_plot=False):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping the plot")
        return

    res_ideal, plant_i = ideal
    res_fast, plant_f = fast
    res_mid, plant_m, rx_m = mid
    res_slow, plant_s = slow

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    fig.suptitle("ARINC 429 in the loop: sampling, transport delay and quantisation")

    ax1.axhline(K / (1 + K), color="0.75", lw=0.8, ls=":")
    ax1.plot(
        res_ideal.t,
        np.asarray(res_ideal[plant_i]).ravel(),
        "k--",
        lw=1.2,
        label="no bus (ideal)",
    )
    for res, plant, rate in (
        (res_fast, plant_f, RATE_FAST),
        (res_mid, plant_m, RATE_MID),
        (res_slow, plant_s, RATE_SLOW),
    ):
        ax1.plot(
            res.t,
            np.asarray(res[plant]).ravel(),
            lw=1.6,
            label=f"over the bus, {rate:.0f} Hz label",
        )
    ax1.set_xlabel("t [s]")
    ax1.set_ylabel("plant output")
    ax1.set_title(f"closed-loop step response, same gain K = {K}")
    ax1.legend(fontsize=8)

    window = (res_mid.t > T_STEP) & (res_mid.t < T_STEP + 2.0)
    ax2.plot(
        res_mid.t[window],
        np.asarray(res_mid[plant_m]).ravel()[window],
        lw=1.6,
        label="plant (continuous)",
    )
    ax2.step(
        res_mid.t[window],
        np.asarray(res_mid[rx_m])[0][window],
        where="post",
        lw=1.6,
        label="decoded off the wire",
    )
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("value")
    ax2.set_title(f"what the FCC actually sees ({RATE_MID:.0f} Hz label)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
