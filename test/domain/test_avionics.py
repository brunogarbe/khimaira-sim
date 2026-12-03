"""Tests for the avionics data buses (blocksim.avionics): ARINC 429 word
coding, transmit scheduling and receiver hold/staleness; MIL-STD-1553B
message timing, frame construction, BC2RT / RT2BC / RT2RT transfers and
frame-overrun detection."""

import numpy as np
import pytest

from blocksim import Constant, Ramp, Simulator, Sine, System
from blocksim.avionics import (
    ARINC429_HIGH_SPEED,
    ARINC429_LOW_SPEED,
    Arinc429Label,
    Arinc429Receiver,
    Arinc429Transmitter,
    MilStd1553Bus,
    MilStd1553BusController,
    MilStd1553Message,
    MilStd1553RemoteTerminal,
    decode_arinc429,
    encode_arinc429_bcd,
    encode_arinc429_bnr,
    wire_1553,
    wire_arinc429,
)


# ==============================================================================
# ARINC 429 word coding
# ==============================================================================
def test_bnr_field_layout_and_parity():
    word = encode_arinc429_bnr(0o203, 0.0, max_value=1.0, sdi=2, ssm=3)

    assert (word >> 8) & 0x3 == 2, "SDI must sit in bits 9-10"
    assert (word >> 29) & 0x3 == 3, "SSM must sit in bits 30-31"
    assert bin(word).count("1") % 2 == 1, "ARINC 429 parity is odd"
    assert word.bit_length() <= 32


def test_label_is_transmitted_bit_reversed():
    """The label byte goes MSB-first while the rest of the word is
    LSB-first, so it appears reversed on the wire."""
    word = encode_arinc429_bnr(0o001, 0.0, max_value=1.0)
    assert word & 0xFF == 0b1000_0000, "0o001 = 0b00000001 reverses to 0b10000000"

    assert decode_arinc429(word).label == 0o001
    assert decode_arinc429(word).label_octal == "001"

    plain = encode_arinc429_bnr(0o001, 0.0, max_value=1.0, label_reversed=False)
    assert plain & 0xFF == 0o001


def test_bnr_round_trip_and_resolution():
    max_value = 131072.0  # a typical altitude full scale, ft
    for value in (0.0, 1000.0, -2500.0, 131071.0):
        word = encode_arinc429_bnr(0o203, value, max_value)
        decoded = decode_arinc429(word)
        assert decoded.label == 0o203
        assert decoded.parity_ok
        # one LSB is max_value / 2**18
        assert decoded.bnr_value(max_value) == pytest.approx(
            value, abs=max_value / 2**19
        )


def test_bnr_saturates_instead_of_wrapping():
    max_value = 1024.0
    word = encode_arinc429_bnr(0o206, 5000.0, max_value)
    recovered = decode_arinc429(word).bnr_value(max_value)
    assert recovered < max_value
    assert recovered == pytest.approx(max_value, rel=1e-4), "should peg at full scale"


def test_ssm_reports_abnormal_source():
    normal = decode_arinc429(encode_arinc429_bnr(0o203, 1.0, 10.0, ssm=3))
    failed = decode_arinc429(encode_arinc429_bnr(0o203, 1.0, 10.0, ssm=0))
    assert normal.is_normal_operation
    assert not failed.is_normal_operation


def test_bcd_round_trip_with_sign():
    for value in (0.0, 1234.0, -5678.0, 79999.0):
        word = encode_arinc429_bcd(0o012, value)
        decoded = decode_arinc429(word)
        assert decoded.label == 0o012
        assert decoded.parity_ok
        assert decoded.bcd_value() == pytest.approx(value)


def test_corrupted_word_fails_parity():
    word = encode_arinc429_bnr(0o203, 1000.0, 131072.0)
    assert decode_arinc429(word).parity_ok
    assert not decode_arinc429(word ^ 0b100_0000_0000).parity_ok


# ==============================================================================
# ARINC 429 bus
# ==============================================================================
def _arinc_system(labels, source_values, speed="high", subscribe=None, **rx_kw):
    """One transmitter, one receiver, constant sources. Returns the pieces."""
    tx = Arinc429Transmitter(labels, speed=speed, name="adc")
    rx = Arinc429Receiver(subscribe if subscribe is not None else labels, **rx_kw)
    sys = System()
    for i, value in enumerate(source_values):
        src = Constant(value=value, name=f"src{i}")
        sys.add(src)
        sys.add(tx) if i == 0 else None
        sys.connect(src, 0, tx, i)
    sys.add(rx)
    wire_arinc429(sys, tx, rx)
    return sys, tx, rx


def test_transmitter_meets_the_requested_rates():
    labels = [
        Arinc429Label(0o203, rate_hz=20.0, max_value=131072.0, name="alt"),
        Arinc429Label(0o206, rate_hz=10.0, max_value=1024.0, name="ias"),
    ]
    sys, tx, rx = _arinc_system(labels, [10000.0, 250.0])
    Simulator(sys).run(0.0, 1.0, dt_max=0.005)

    assert tx.words_sent == 30, "20 Hz + 10 Hz over one second"
    assert rx.words_accepted == 30
    assert rx.parity_errors == 0


def test_received_values_decode_to_the_source():
    labels = [
        Arinc429Label(0o203, rate_hz=20.0, max_value=131072.0, name="alt"),
        Arinc429Label(0o206, rate_hz=10.0, max_value=1024.0, name="ias"),
    ]
    sys, tx, rx = _arinc_system(labels, [10000.0, 250.0])
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.005)

    values = np.asarray(res[rx])[:2, -1]
    assert values[0] == pytest.approx(10000.0, abs=0.5)
    assert values[1] == pytest.approx(250.0, abs=0.01)


def test_word_time_is_the_transport_delay():
    """A word latched at its start only reaches the receiver 32 bit times
    later -- the value is held at the PREVIOUS sample until then."""
    label = Arinc429Label(0o203, rate_hz=10.0, max_value=1.0, name="ramp")
    tx = Arinc429Transmitter([label], speed="low", name="tx")  # 2.56 ms/word
    rx = Arinc429Receiver([label], name="rx")
    ramp = Ramp(slope=1.0, start_time=0.0)

    sys = System()
    sys.add(ramp)
    sys.add(tx)
    sys.add(rx)
    sys.connect(ramp, 0, tx, 0)
    wire_arinc429(sys, tx, rx)
    res = Simulator(sys).run(0.0, 0.5, dt_max=1e-4)

    word_time = 32 / ARINC429_LOW_SPEED
    assert tx.word_time == pytest.approx(word_time)

    t, value = res.t, np.asarray(res[rx])[0]

    def at(time):
        return value[np.searchsorted(t, time) - 1]

    # the word starting at t=0.1 carries 0.1 and lands at 0.1 + word_time
    assert at(0.1 + 0.5 * word_time) == pytest.approx(0.0, abs=1e-5)
    assert at(0.1 + 1.5 * word_time) == pytest.approx(0.1, abs=1e-5)
    # and is then held until the next word lands
    assert at(0.19) == pytest.approx(0.1, abs=1e-5)


def test_receiver_holds_and_ages_between_refreshes():
    label = Arinc429Label(0o203, rate_hz=10.0, max_value=1.0, name="v")
    sys, tx, rx = _arinc_system([label], [0.5])
    res = Simulator(sys).run(0.0, 1.0, dt_max=1e-3)

    age = np.asarray(res[rx])[1]
    period = 1.0 / label.rate_hz
    assert age.max() <= period + tx.word_time + 1e-3, "age must reset every period"
    assert age.max() > 0.5 * period, "and must actually grow between words"


def test_receiver_ignores_labels_it_does_not_subscribe_to():
    labels = [
        Arinc429Label(0o203, rate_hz=20.0, max_value=1.0, name="a"),
        Arinc429Label(0o206, rate_hz=20.0, max_value=1.0, name="b"),
    ]
    sys, tx, rx = _arinc_system(labels, [0.25, 0.75], subscribe=[labels[0]])
    Simulator(sys).run(0.0, 1.0, dt_max=0.01)

    assert tx.words_sent == 40
    assert rx.words_accepted == 20, "only the subscribed label is taken"


def test_receiver_discards_words_whose_source_flags_a_failure():
    """SSM != normal must leave the held value alone and go stale."""
    label = Arinc429Label(0o203, rate_hz=20.0, max_value=1.0, ssm=0, name="v")
    subscribe = [Arinc429Label(0o203, rate_hz=20.0, max_value=1.0, name="v")]
    sys, tx, rx = _arinc_system(
        [label], [0.5], subscribe=subscribe, initial_values=[-1.0]
    )
    res = Simulator(sys).run(0.0, 0.5, dt_max=0.01)

    assert tx.words_sent == 10
    assert rx.words_accepted == 0
    assert rx.rejected_ssm == 10
    assert np.asarray(res[rx])[0, -1] == pytest.approx(-1.0), "held, not corrupted"


def test_oversubscribed_line_transmits_late():
    """The wire, not the requested rate, sets the ceiling."""
    labels = [
        Arinc429Label(0o200 + i, rate_hz=100.0, max_value=1.0, name=f"l{i}")
        for i in range(40)
    ]
    sys, tx, rx = _arinc_system(labels, [0.5] * 40, speed="low")

    assert tx.scheduled_utilisation > 1.0, "this set cannot fit on a low-speed line"
    Simulator(sys).run(0.0, 1.0, dt_max=0.01)

    assert tx.words_sent < 40 * 100, "the line cannot carry the requested rates"
    assert tx.max_lateness > 0.0
    assert tx.measured_utilisation(1.0) == pytest.approx(
        tx.words_sent * tx.word_time, abs=1e-9
    )


def test_bus_composes_with_continuous_dynamics():
    """A continuous signal through the bus comes out sampled and delayed."""
    label = Arinc429Label(0o203, rate_hz=20.0, max_value=2.0, name="s")
    tx = Arinc429Transmitter([label], speed="high", name="tx")
    rx = Arinc429Receiver([label], name="rx")
    sine = Sine(amplitude=1.0, frequency=2 * np.pi)  # Sine takes rad/s -> 1 Hz

    sys = System()
    sys.add(sine)
    sys.add(tx)
    sys.add(rx)
    sys.connect(sine, 0, tx, 0)
    wire_arinc429(sys, tx, rx)
    res = Simulator(sys).run(0.0, 2.0, dt_max=1e-3)

    got = np.asarray(res[rx])[0]
    exact = np.sin(2 * np.pi * res.t)
    # a 20 Hz sample-and-hold of a 1 Hz sine: bounded, non-zero error
    assert np.max(np.abs(got - exact)) < 0.4
    assert np.max(np.abs(got - exact)) > 0.01, "sampling must actually show up"
    assert len(np.unique(got)) <= 2 * 20 + 2, "output is a staircase, not continuous"


# ==============================================================================
# MIL-STD-1553B message timing
# ==============================================================================
def test_message_durations_match_the_standard():
    bus = MilStd1553Bus(response_time=8e-6, gap=4e-6)
    assert bus.word_time == pytest.approx(20e-6), "20 bits at 1 Mbit/s"

    # BC2RT: command + N data, then the RT's status word
    bc2rt = MilStd1553Message("BC2RT", rt=5, subaddress=1, word_count=4, rate_hz=50)
    assert bc2rt.duration(bus.word_time, bus.response_time) == pytest.approx(
        (1 + 4 + 1) * 20e-6 + 8e-6
    )

    # RT2BC: command, then the RT's status + N data
    rt2bc = MilStd1553Message("RT2BC", rt=5, subaddress=2, word_count=2, rate_hz=25)
    assert rt2bc.duration(bus.word_time, bus.response_time) == pytest.approx(
        (1 + 1 + 2) * 20e-6 + 8e-6
    )

    # RT2RT: two commands, source status + N data, then sink status
    rt2rt = MilStd1553Message(
        "RT2RT", rt=5, subaddress=2, word_count=2, rate_hz=10, rt_dest=9
    )
    assert rt2rt.duration(bus.word_time, bus.response_time) == pytest.approx(
        (2 + 1 + 2 + 1) * 20e-6 + 2 * 8e-6
    )


def test_frame_schedule_spreads_the_load():
    bus = MilStd1553Bus()
    messages = [
        MilStd1553Message("BC2RT", rt=1, subaddress=1, word_count=1, rate_hz=50),
        MilStd1553Message("BC2RT", rt=2, subaddress=1, word_count=1, rate_hz=10),
        MilStd1553Message("BC2RT", rt=3, subaddress=1, word_count=1, rate_hz=10),
        MilStd1553Message("BC2RT", rt=4, subaddress=1, word_count=1, rate_hz=25),
    ]
    bc = MilStd1553BusController(bus, messages, minor_frame_hz=50.0)

    assert [m.period_frames for m in messages] == [1, 5, 5, 2]
    # the two 10 Hz messages must land in different minor frames
    assert messages[1].phase != messages[2].phase
    assert bc.major_frame_frames == 10, "lcm(1, 5, 5, 2)"

    # every message runs at its rate over one major frame
    counts = {m.name: 0 for m in messages}
    for frame in range(bc.major_frame_frames):
        for m in bc.messages_in_frame(frame):
            counts[m.name] += 1
    assert counts[messages[0].name] == 10  # 50 Hz
    assert counts[messages[1].name] == 2  # 10 Hz
    assert counts[messages[3].name] == 5  # 25 Hz


def test_rate_faster_than_the_minor_frame_is_rejected():
    bus = MilStd1553Bus()
    fast = MilStd1553Message("BC2RT", rt=1, subaddress=1, word_count=1, rate_hz=100)
    with pytest.raises(ValueError, match="minor frame"):
        MilStd1553BusController(bus, [fast], minor_frame_hz=50.0)


def test_bus_rejects_timings_outside_the_standard():
    with pytest.raises(ValueError, match="response time"):
        MilStd1553Bus(response_time=20e-6)
    with pytest.raises(ValueError, match="gap"):
        MilStd1553Bus(gap=1e-6)


def test_message_validation():
    with pytest.raises(ValueError, match="direction"):
        MilStd1553Message("BC2BC", rt=1, subaddress=1, word_count=1, rate_hz=10)
    with pytest.raises(ValueError, match="word_count"):
        MilStd1553Message("BC2RT", rt=1, subaddress=1, word_count=33, rate_hz=10)
    with pytest.raises(ValueError, match="5-bit"):
        MilStd1553Message("BC2RT", rt=32, subaddress=1, word_count=1, rate_hz=10)
    with pytest.raises(ValueError, match="rt_dest"):
        MilStd1553Message("RT2RT", rt=1, subaddress=1, word_count=1, rate_hz=10)


# ==============================================================================
# MIL-STD-1553B transfers
# ==============================================================================
def _build_1553(minor_frame_hz=50.0, word_count=4):
    bus = MilStd1553Bus()
    messages = [
        MilStd1553Message(
            "BC2RT", rt=5, subaddress=1, word_count=word_count, rate_hz=50
        ),
        MilStd1553Message("RT2BC", rt=5, subaddress=2, word_count=2, rate_hz=25),
        MilStd1553Message(
            "RT2RT",
            rt=5,
            subaddress=2,
            word_count=2,
            rate_hz=10,
            rt_dest=9,
            subaddress_dest=3,
        ),
    ]
    bc = MilStd1553BusController(
        bus, messages, minor_frame_hz=minor_frame_hz, name="bc"
    )
    rt5 = MilStd1553RemoteTerminal(
        bus, 5, tx_subaddresses={2: 2}, rx_subaddresses={1: word_count}
    )
    rt9 = MilStd1553RemoteTerminal(bus, 9, rx_subaddresses={3: 2})

    sys = System()
    commands = [Constant(value=float(i + 1), name=f"cmd{i}") for i in range(word_count)]
    sensors = [Constant(value=100.0 + i, name=f"sens{i}") for i in range(2)]
    for blk in commands + sensors + [bc, rt5, rt9]:
        sys.add(blk)
    for i, blk in enumerate(commands):
        sys.connect(blk, 0, bc, i)
    for i, blk in enumerate(sensors):
        sys.connect(blk, 0, rt5, i)
    wire_1553(sys, bc, rt5, rt9)
    return sys, bus, bc, rt5, rt9, messages


def test_all_three_transfer_directions_deliver():
    sys, bus, bc, rt5, rt9, messages = _build_1553()
    Simulator(sys).run(0.0, 1.0, dt_max=1e-3)

    assert rt5.received == pytest.approx([1.0, 2.0, 3.0, 4.0]), "BC2RT"
    assert bc.received == pytest.approx([100.0, 101.0]), "RT2BC"
    assert rt9.received == pytest.approx([100.0, 101.0]), "RT2RT"


def test_message_counts_follow_the_configured_rates():
    sys, bus, bc, rt5, rt9, messages = _build_1553()
    Simulator(sys).run(0.0, 1.0, dt_max=1e-3)

    assert bc.messages_sent == 50 + 25 + 10
    assert bc.overruns == 0
    assert bc.frame_index >= 49


def test_utilisation_matches_the_hand_computed_frame():
    sys, bus, bc, rt5, rt9, messages = _build_1553()

    busiest = sum(
        m.duration(bus.word_time, bus.response_time) + bus.gap for m in messages
    )
    assert bc.frame_duration(0) == pytest.approx(busiest)
    assert bc.worst_frame_utilisation == pytest.approx(busiest * 50.0)
    assert bc.worst_frame_utilisation < 1.0


def test_terminal_age_reports_staleness():
    sys, bus, bc, rt5, rt9, messages = _build_1553()
    res = Simulator(sys).run(0.0, 1.0, dt_max=1e-3)

    # RT9 is refreshed at 10 Hz, so its age must sawtooth up to ~0.1 s
    age9 = np.asarray(res[rt9])[-1]
    assert age9.max() == pytest.approx(0.1, abs=0.02)
    # RT5 is refreshed at 50 Hz, so it is fresher
    age5 = np.asarray(res[rt5])[-1]
    assert age5.max() < age9.max()


def test_overrun_is_detected_and_reported():
    """Ask for more bus time than a minor frame has and it must say so."""
    bus = MilStd1553Bus()
    messages = [
        MilStd1553Message("BC2RT", rt=rt, subaddress=1, word_count=32, rate_hz=1000.0)
        for rt in range(1, 25)
    ]
    bc = MilStd1553BusController(bus, messages, minor_frame_hz=1000.0, name="bc")
    assert bc.worst_frame_utilisation > 1.0, "the schedule cannot fit"

    sys = System()
    src = Constant(value=1.0, name="src")
    sys.add(src)
    sys.add(bc)
    for i in range(bc.num_inputs):
        sys.connect(src, 0, bc, i)
    terminals = [
        MilStd1553RemoteTerminal(bus, rt, rx_subaddresses={1: 32})
        for rt in range(1, 25)
    ]
    for terminal in terminals:
        sys.add(terminal)
    wire_1553(sys, bc, *terminals)

    res = Simulator(sys).run(0.0, 0.05, dt_max=1e-4)

    assert bc.overruns > 0
    assert bc.dropped_messages > 0
    assert np.asarray(res[bc])[bc.OVERRUNS, -1] == float(bc.overruns)


def test_busy_and_frame_outputs_are_published():
    sys, bus, bc, rt5, rt9, messages = _build_1553()
    res = Simulator(sys).run(0.0, 0.2, dt_max=1e-4)

    busy = np.asarray(res[bc])[bc.BUSY]
    frame = np.asarray(res[bc])[bc.FRAME]
    assert set(np.unique(busy)) <= {0.0, 1.0}
    assert busy.mean() > 0.0, "the bus must be busy some of the time"
    assert busy.mean() < 0.5, "and idle most of it at this load"
    assert np.all(np.diff(frame) >= 0), "the frame index only ever advances"
    assert frame[-1] == pytest.approx(9.0, abs=1.0), "10 frames in 0.2 s at 50 Hz"


def test_duplicate_terminal_address_is_rejected():
    bus = MilStd1553Bus()
    msg = MilStd1553Message("BC2RT", rt=5, subaddress=1, word_count=1, rate_hz=50)
    bc = MilStd1553BusController(bus, [msg])
    bc.attach(MilStd1553RemoteTerminal(bus, 5, rx_subaddresses={1: 1}))
    with pytest.raises(ValueError, match="already taken"):
        bc.attach(MilStd1553RemoteTerminal(bus, 5, rx_subaddresses={1: 1}))


def test_terminal_validation():
    bus = MilStd1553Bus()
    with pytest.raises(ValueError, match="5 bits"):
        MilStd1553RemoteTerminal(bus, 32, rx_subaddresses={1: 1})
    with pytest.raises(ValueError, match="neither sources nor sinks"):
        MilStd1553RemoteTerminal(bus, 5)


# ==============================================================================
# ARINC 429 configuration validation
# ==============================================================================
def test_arinc_configuration_validation():
    with pytest.raises(ValueError, match="at least one label"):
        Arinc429Transmitter([])
    with pytest.raises(ValueError, match="speed"):
        Arinc429Transmitter([Arinc429Label(0o203, 10.0)], speed="turbo")
    with pytest.raises(ValueError, match="bit times"):
        Arinc429Transmitter([Arinc429Label(0o203, 10.0)], gap_bits=1)
    with pytest.raises(ValueError, match="encoding"):
        Arinc429Label(0o203, 10.0, encoding="gray")
    with pytest.raises(ValueError, match="rate_hz"):
        Arinc429Label(0o203, 0.0)
    with pytest.raises(ValueError, match="initial_values"):
        Arinc429Receiver([Arinc429Label(0o203, 10.0)], initial_values=[1.0, 2.0])


def test_speed_constants():
    high = Arinc429Transmitter([Arinc429Label(0o203, 10.0)], speed="high")
    low = Arinc429Transmitter([Arinc429Label(0o203, 10.0)], speed="low")
    assert high.bitrate_bps == ARINC429_HIGH_SPEED
    assert low.bitrate_bps == ARINC429_LOW_SPEED
    assert high.word_time == pytest.approx(320e-6)
    assert low.word_time == pytest.approx(2.56e-3)


def test_repeated_runs_reset_bus_state():
    """A System can be simulated more than once; counters must not carry."""
    label = Arinc429Label(0o203, rate_hz=20.0, max_value=1.0, name="v")
    sys, tx, rx = _arinc_system([label], [0.5])

    Simulator(sys).run(0.0, 1.0, dt_max=0.01)
    first = tx.words_sent
    Simulator(sys).run(0.0, 1.0, dt_max=0.01)
    assert tx.words_sent == first, "the second run must not accumulate"
