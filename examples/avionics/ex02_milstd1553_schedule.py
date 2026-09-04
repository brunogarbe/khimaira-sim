"""
Example 02 -- MIL-STD-1553B: does the frame schedule fit?
=========================================================

# THE MODEL
    A bus controller and three remote terminals on a 1 Mbit/s bus, with a
    50 Hz minor frame:

        BC  -> RT5   SA1, 8 words, 50 Hz    (control commands)
        RT5 -> BC    SA2, 4 words, 25 Hz    (sensor feedback)
        RT5 -> RT9   SA2 -> SA3, 4 words, 10 Hz  (cross-feed, no BC hop)
        BC  -> RT12  SA1, 2 words, 10 Hz    (annunciations)

    Messages are placed in a minor/major frame structure from their rates:
    a 10 Hz message runs every fifth minor frame, and messages sharing a
    period are spread over different frames rather than piled into frame 0.

# WHY IT MATTERS
    A 1553 schedule is a hard real-time budget. Every message costs a
    known number of 20 us word times plus the RT's response time and the
    inter-message gap, and the sum has to fit inside the minor frame --
    for EVERY frame of the major frame, not on average. Get it wrong and
    the last messages of a frame are simply not sent. The point of
    simulating the bus is to find the cliff before the hardware does, and
    the margin is smaller than intuition suggests: an RT2RT transfer costs
    two command words and two response times, nearly double a BC2RT of the
    same length.

# HOW IT IS SOLVED
    A `DynamicClock` walks the schedule: its handler puts the next message
    on the bus, computes the real duration, and schedules both the
    completion and the next message start. When the frame boundary arrives
    with messages still queued, the controller counts an overrun and drops
    what did not fit -- which is what a strict cyclic executive does.

# VERIFICATION
    1. Message durations match the standard's word counts and response
       times, computed by hand.
    2. Every message runs at its configured rate over a major frame, and
       the two 10 Hz messages land in different minor frames.
    3. All three transfer directions deliver, RT2RT included.
    4. Data staleness follows the message rate: the 10 Hz cross-feed ages
       to ~100 ms, the 50 Hz command to ~20 ms.
    5. Loading the bus past 100% of the minor frame produces overruns and
       dropped messages, and not before.
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import (
    Constant,
    MilStd1553Bus,
    MilStd1553BusController,
    MilStd1553Message,
    MilStd1553RemoteTerminal,
    Simulator,
    System,
    wire_1553,
)

MINOR_FRAME_HZ = 50.0
T_FINAL = 1.0


def build_bus():
    """The nominal schedule described in the docstring."""
    bus = MilStd1553Bus(response_time=8e-6, gap=4e-6)
    messages = [
        MilStd1553Message(
            "BC2RT", rt=5, subaddress=1, word_count=8, rate_hz=50.0, name="cmd_to_rt5"
        ),
        MilStd1553Message(
            "RT2BC",
            rt=5,
            subaddress=2,
            word_count=4,
            rate_hz=25.0,
            name="feedback_from_rt5",
        ),
        MilStd1553Message(
            "RT2RT",
            rt=5,
            subaddress=2,
            word_count=4,
            rate_hz=10.0,
            rt_dest=9,
            subaddress_dest=3,
            name="crossfeed_5_to_9",
        ),
        MilStd1553Message(
            "BC2RT",
            rt=12,
            subaddress=1,
            word_count=2,
            rate_hz=10.0,
            name="annunciations",
        ),
    ]
    bc = MilStd1553BusController(
        bus, messages, minor_frame_hz=MINOR_FRAME_HZ, name="bc"
    )
    rt5 = MilStd1553RemoteTerminal(
        bus, 5, tx_subaddresses={2: 4}, rx_subaddresses={1: 8}, name="RT5_actuator"
    )
    rt9 = MilStd1553RemoteTerminal(bus, 9, rx_subaddresses={3: 4}, name="RT9_display")
    rt12 = MilStd1553RemoteTerminal(bus, 12, rx_subaddresses={1: 2}, name="RT12_cas")

    sys = System()
    # the BC sources 8 + 2 words (its two BC2RT messages, in schedule order)
    commands = [Constant(value=float(i + 1), name=f"cmd{i}") for i in range(10)]
    # RT5 sources 4 words of sensor data
    sensors = [Constant(value=100.0 + i, name=f"sens{i}") for i in range(4)]
    for blk in commands + sensors + [bc, rt5, rt9, rt12]:
        sys.add(blk)
    for i, blk in enumerate(commands):
        sys.connect(blk, 0, bc, i)
    for i, blk in enumerate(sensors):
        sys.connect(blk, 0, rt5, i)
    wire_1553(sys, bc, rt5, rt9, rt12)
    return sys, bus, bc, (rt5, rt9, rt12), messages


def create_system_and_simulate(show_plot=False):
    sys, bus, bc, (rt5, rt9, rt12), messages = build_bus()

    # ---- 1. message costs, by hand -----------------------------------------
    print(
        f"word time = {bus.word_time * 1e6:.0f} us, "
        f"response = {bus.response_time * 1e6:.0f} us, "
        f"gap = {bus.gap * 1e6:.0f} us"
    )
    for msg in messages:
        micros = msg.duration(bus.word_time, bus.response_time) * 1e6
        print(
            f"  {msg.name:<20} {msg.direction} {msg.word_count:>2}w "
            f"@{msg.rate_hz:>5.1f} Hz -> {micros:6.1f} us"
        )

    cmd, feedback, crossfeed, annun = messages
    assert cmd.duration(bus.word_time, bus.response_time) == (1 + 8 + 1) * 20e-6 + 8e-6
    assert feedback.duration(bus.word_time, bus.response_time) == (
        (1 + 1 + 4) * 20e-6 + 8e-6
    )
    # an RT2RT costs two commands and two response times
    assert crossfeed.duration(bus.word_time, bus.response_time) == (
        (2 + 1 + 4 + 1) * 20e-6 + 2 * 8e-6
    )
    assert crossfeed.duration(bus.word_time, bus.response_time) > 1.8 * annun.duration(
        bus.word_time, bus.response_time
    ), "the cross-feed is the expensive one"

    # ---- 2. the frame structure --------------------------------------------
    print(
        f"\nmajor frame = {bc.major_frame_frames} minor frames "
        f"({bc.major_frame_frames / MINOR_FRAME_HZ * 1000:.0f} ms)"
    )
    assert bc.major_frame_frames == 10, "lcm(1, 2, 5, 5)"
    assert crossfeed.phase != annun.phase, "same rate -> different minor frames"

    counts = {m.name: 0 for m in messages}
    for frame in range(bc.major_frame_frames):
        for m in bc.messages_in_frame(frame):
            counts[m.name] += 1
    for msg in messages:
        expected = int(msg.rate_hz / MINOR_FRAME_HZ * bc.major_frame_frames)
        assert counts[msg.name] == expected, msg.name

    utilisation = [
        bc.frame_duration(k) / bc.frame_time for k in range(bc.major_frame_frames)
    ]
    print(
        f"per-frame utilisation = {', '.join(f'{100 * u:.1f}%' for u in utilisation)}"
    )
    print(f"worst frame = {100 * bc.worst_frame_utilisation:.1f}% of the minor frame")
    assert bc.worst_frame_utilisation < 1.0

    # ---- 3. all three directions deliver ------------------------------------
    res = Simulator(sys).run(0.0, T_FINAL, dt_max=5e-4)

    print(
        f"\nmessages sent = {bc.messages_sent}, frames = {bc.frame_index}, "
        f"overruns = {bc.overruns}"
    )
    assert bc.overruns == 0
    assert np.allclose(rt5.received, np.arange(1.0, 9.0)), "BC2RT"
    assert np.allclose(bc.received, np.arange(100.0, 104.0)), "RT2BC"
    assert np.allclose(rt9.received, np.arange(100.0, 104.0)), "RT2RT"
    assert np.allclose(rt12.received, [9.0, 10.0]), "BC2RT to RT12"

    # ---- 4. staleness follows the message rate ------------------------------
    age9 = np.asarray(res[rt9])[-1]
    age5 = np.asarray(res[rt5])[-1]
    print(
        f"peak staleness: RT9 (10 Hz cross-feed) = {1000 * age9.max():.1f} ms, "
        f"RT5 (50 Hz command) = {1000 * age5.max():.1f} ms"
    )
    assert np.isclose(age9.max(), 1.0 / 10.0, atol=0.02)
    assert np.isclose(age5.max(), 1.0 / 50.0, atol=0.01)

    # ---- 5. find the overrun cliff ------------------------------------------
    sweep = _load_sweep()
    print("\nloading the 50 Hz frame with 32-word BC2RT messages:")
    for n, util, overruns, dropped in sweep:
        flag = "  <-- overruns" if overruns else ""
        print(
            f"  {n:>2} messages: {100 * util:5.1f}% of the frame, "
            f"{overruns:>3} overruns, {dropped:>4} dropped{flag}"
        )

    under = [row for row in sweep if row[1] <= 1.0]
    over = [row for row in sweep if row[1] > 1.0]
    assert all(row[2] == 0 for row in under), "no overruns while the schedule fits"
    assert all(row[2] > 0 for row in over), "and overruns once it does not"
    assert all(row[3] > 0 for row in over)

    _plot(utilisation, sweep, show_plot)
    print("-- all assertions passed --")


def _load_sweep(counts=(10, 20, 30, 40, 50, 60)):
    """Pack N identical 32-word messages into the frame and run each case."""
    rows = []
    for n in counts:
        bus = MilStd1553Bus()
        messages = [
            MilStd1553Message(
                "BC2RT",
                rt=1 + (i % 30),
                subaddress=1 + (i // 30),
                word_count=32,
                rate_hz=MINOR_FRAME_HZ,
                name=f"m{i}",
            )
            for i in range(n)
        ]
        bc = MilStd1553BusController(
            bus, messages, minor_frame_hz=MINOR_FRAME_HZ, name=f"bc{n}"
        )
        sys = System()
        src = Constant(value=1.0, name="src")
        sys.add(src)
        sys.add(bc)
        for i in range(bc.num_inputs):
            sys.connect(src, 0, bc, i)
        terminals = {}
        for msg in messages:
            terminals.setdefault(msg.rt, {})[msg.subaddress] = msg.word_count
        blocks = [
            MilStd1553RemoteTerminal(bus, rt, rx_subaddresses=subs, name=f"rt{rt}_{n}")
            for rt, subs in terminals.items()
        ]
        for blk in blocks:
            sys.add(blk)
        wire_1553(sys, bc, *blocks)

        Simulator(sys).run(0.0, 0.1, dt_max=1e-3)
        rows.append((n, bc.worst_frame_utilisation, bc.overruns, bc.dropped_messages))
    return rows


def _plot(utilisation, sweep, show_plot=False):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping the plot")
        return

    # a dedicated fine-grained run: the messages of frame 0 are a few
    # hundred microseconds long and need a step finer than that to resolve
    sys, bus, bc, _, _ = build_bus()
    fine = Simulator(sys).run(0.0, 1e-3, dt_max=2e-6)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.2))
    fig.suptitle("MIL-STD-1553B: the minor frame is a hard real-time budget")

    ax1.fill_between(
        fine.t * 1e6,
        np.asarray(fine[bc])[bc.BUSY],
        step="post",
        alpha=0.6,
        color="tab:blue",
    )
    ax1.set_xlabel("t [us]")
    ax1.set_ylabel("bus busy")
    ax1.set_ylim(-0.05, 1.35)
    ax1.set_title(
        f"the {len(bc.messages_in_frame(0))} messages of minor frame 0\n"
        f"(the frame itself is {1e3 / MINOR_FRAME_HZ:.0f} ms wide)",
        fontsize=9,
    )

    ax2.bar(range(len(utilisation)), [100 * u for u in utilisation], color="tab:blue")
    ax2.set_xlabel("minor frame in the major frame")
    ax2.set_ylabel("utilisation [%]")
    ax2.set_ylim(0, 1.25 * 100 * max(utilisation))
    ax2.set_title(
        f"per-frame load of the nominal schedule\n"
        f"(budget is 100%; worst frame uses "
        f"{100 * max(utilisation):.1f}%)",
        fontsize=9,
    )

    n = [row[0] for row in sweep]
    util = [100 * row[1] for row in sweep]
    overran = [row[2] > 0 for row in sweep]
    ax3.plot(n, util, "o-", lw=1.5, color="0.4")
    ax3.plot(
        [x for x, o in zip(n, overran) if o],
        [u for u, o in zip(util, overran) if o],
        "o",
        color="tab:red",
        label="overruns observed",
    )
    ax3.axhline(100, color="r", lw=1.0, ls="--", label="frame budget")
    ax3.set_xlabel("32-word messages per frame")
    ax3.set_ylabel("worst-frame utilisation [%]")
    ax3.set_title("the overrun cliff")
    ax3.legend(fontsize=8)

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
