"""
Avionics data buses: ARINC 429 and MIL-STD-1553B.

Both protocols are deterministic and time-triggered, which is exactly the
shape khimsim's `DynamicClock` was built for: a clock whose handler picks
its own next tick, with the Scheduler re-reading the region boundary after
the handler runs. A bus schedule is then just a clock that walks itself.

WHAT IS MODELLED
    The WORD/MESSAGE level with true timing: word and message durations
    derived from the bit rate, response and inter-message gaps, transmit
    schedules, transport latency, data staleness, bus utilisation and
    frame overrun. Encoding is bit-accurate -- an ARINC 429 word is a real
    32-bit word with label, SDI, data, SSM and odd parity.

WHAT IS NOT
    The physical layer. There are no Manchester or bipolar-RZ waveforms:
    resolving 1 Mbit/s edges as continuous signals would pin the
    integrator to sub-microsecond steps for no modelling gain. If you want
    line coding and noise, that is signal-level work -- see `khimsim.comm`.

WHY THE TWO BUSES ARE WIRED DIFFERENTLY
    ARINC 429 is physically point-to-point: ONE transmitter drives a
    twisted pair that up to 20 receivers listen to. So the word travels
    down a real khimsim connection, visible in `System.info()` and in the
    generated diagram.

    MIL-STD-1553 is a shared multi-drop bus with a bus controller and up
    to 31 remote terminals, and any terminal may source data for any
    other. Wiring that as point-to-point connections would need a
    connection per (source, sink) pair and would misrepresent the medium.
    Instead the terminals share a `MilStd1553Bus` object -- the medium
    itself -- and khimsim connections carry only each terminal's own
    engineering signals. The TIMING is simulated either way; what differs
    is where the values travel.

TYPICAL USE
    Put a real plant on one side and a controller on the other, and the
    bus in between measures what it costs you: transport delay, sample
    staleness, and what happens to the loop when the schedule is too full.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .core import Block, DynamicClock
from ._logging import get_logger

__all__ = [
    "ARINC429_HIGH_SPEED",
    "ARINC429_LOW_SPEED",
    "Arinc429Label",
    "Arinc429Receiver",
    "Arinc429Transmitter",
    "Arinc429Word",
    "MilStd1553Bus",
    "MilStd1553BusController",
    "MilStd1553Message",
    "MilStd1553RemoteTerminal",
    "decode_arinc429",
    "encode_arinc429_bcd",
    "encode_arinc429_bnr",
    "wire_arinc429",
    "wire_1553",
]

log = get_logger("avionics")

ARINC429_HIGH_SPEED = 100_000.0  # bit/s
ARINC429_LOW_SPEED = 12_500.0  # bit/s

ARINC429_WORD_BITS = 32
ARINC429_MIN_GAP_BITS = 4

_BNR_MAGNITUDE_BITS = 18


# ==========================================================================
# ARINC 429 word coding
#
# Bit numbering follows the standard, 1..32, so bit N is Python bit N-1:
#
#   1-8    label (octal), transmitted MSB-first while the rest of the word
#          is LSB-first -- which is why the label byte appears REVERSED in
#          a captured word. `label_reversed` controls that quirk.
#   9-10   SDI, source/destination identifier
#   11-28  BNR magnitude (18 bits)   |  BCD: five digits over bits 11-29
#   29     BNR sign (0 = +, 1 = -)   |
#   30-31  SSM, sign/status matrix (3 = normal operation for BNR)
#   32     parity, ODD over the whole word
# ==========================================================================
def _reverse8(value: int) -> int:
    return int(f"{value & 0xFF:08b}"[::-1], 2)


def _label_field(label: int, label_reversed: bool) -> int:
    return _reverse8(label) if label_reversed else (label & 0xFF)


def _apply_odd_parity(word: int) -> int:
    """Set bit 32 so the whole 32-bit word carries an odd number of ones."""
    word &= 0x7FFF_FFFF
    if bin(word).count("1") % 2 == 0:
        word |= 1 << 31
    return word


def encode_arinc429_bnr(
    label: int,
    value: float,
    max_value: float,
    sdi: int = 0,
    ssm: int = 3,
    label_reversed: bool = True,
) -> int:
    """Encode `value` as a BNR (binary) ARINC 429 word.

    The 18-bit magnitude spans ``[0, max_value)``, so one LSB is
    ``max_value / 2**18``. Values beyond full scale SATURATE, as the wire
    format requires -- they cannot wrap.
    """
    if max_value <= 0:
        raise ValueError("max_value must be positive")
    full_scale = 1 << _BNR_MAGNITUDE_BITS
    magnitude = int(round(abs(value) * full_scale / max_value))
    magnitude = min(magnitude, full_scale - 1)

    word = _label_field(label, label_reversed)
    word |= (sdi & 0x3) << 8
    word |= magnitude << 10
    word |= (1 if value < 0 else 0) << 28
    word |= (ssm & 0x3) << 29
    return _apply_odd_parity(word)


def encode_arinc429_bcd(
    label: int,
    value: float,
    sdi: int = 0,
    label_reversed: bool = True,
) -> int:
    """Encode `value` as a BCD ARINC 429 word (five digits, bits 11-29).

    The most significant digit is only 3 bits wide (0-7), as in the
    standard. The sign goes into the SSM: 0 for plus, 3 for minus.
    """
    magnitude = min(int(round(abs(value))), 79999)
    digits = [(magnitude // 10**i) % 10 for i in range(5)]

    word = _label_field(label, label_reversed)
    word |= (sdi & 0x3) << 8
    for i, shift in enumerate((10, 14, 18, 22)):  # four 4-bit digits
        word |= digits[i] << shift
    word |= (digits[4] & 0x7) << 26  # MSD, 3 bits
    word |= (3 if value < 0 else 0) << 29
    return _apply_odd_parity(word)


@dataclass
class Arinc429Word:
    """A decoded ARINC 429 word. See :func:`decode_arinc429`."""

    raw: int
    label: int
    sdi: int
    ssm: int
    parity_ok: bool

    @property
    def label_octal(self) -> str:
        return f"{self.label:03o}"

    def bnr_value(self, max_value: float) -> float:
        """The BNR engineering value, given the label's full scale."""
        magnitude = (self.raw >> 10) & 0x3_FFFF
        sign = -1.0 if (self.raw >> 28) & 0x1 else 1.0
        return sign * magnitude * max_value / (1 << _BNR_MAGNITUDE_BITS)

    def bcd_value(self) -> float:
        """The BCD engineering value; the SSM carries the sign."""
        digits = [(self.raw >> shift) & 0xF for shift in (10, 14, 18, 22)]
        digits.append((self.raw >> 26) & 0x7)
        magnitude = sum(d * 10**i for i, d in enumerate(digits))
        return -float(magnitude) if self.ssm == 3 else float(magnitude)

    @property
    def is_normal_operation(self) -> bool:
        """BNR SSM = 3 means the source vouches for the data."""
        return self.ssm == 3


def decode_arinc429(raw: int, label_reversed: bool = True) -> Arinc429Word:
    """Split a raw 32-bit word into its fields and check the odd parity."""
    raw = int(raw) & 0xFFFF_FFFF
    label = raw & 0xFF
    return Arinc429Word(
        raw=raw,
        label=_reverse8(label) if label_reversed else label,
        sdi=(raw >> 8) & 0x3,
        ssm=(raw >> 29) & 0x3,
        parity_ok=bin(raw).count("1") % 2 == 1,
    )


# ==========================================================================
# ARINC 429 blocks
# ==========================================================================
@dataclass
class Arinc429Label:
    """One label a transmitter puts on the wire, and how often.

    `rate_hz` is the nominal refresh rate. The transmitter serialises all
    of its labels onto the single wire, so the achievable rate is bounded
    by the bit rate; :attr:`Arinc429Transmitter.utilisation` reports how
    close to that bound the configured set actually is.
    """

    label: int
    rate_hz: float
    encoding: str = "bnr"  # "bnr" or "bcd"
    max_value: float = 1.0  # BNR full scale (ignored for BCD)
    sdi: int = 0
    ssm: int = 3
    name: Optional[str] = None

    def __post_init__(self):
        if self.encoding not in ("bnr", "bcd"):
            raise ValueError(f"unknown encoding {self.encoding!r}; use bnr or bcd")
        if self.rate_hz <= 0:
            raise ValueError(f"label {self.label:03o}: rate_hz must be positive")
        if self.name is None:
            self.name = f"L{self.label:03o}"

    def encode(self, value: float) -> int:
        if self.encoding == "bnr":
            return encode_arinc429_bnr(
                self.label, value, self.max_value, self.sdi, self.ssm
            )
        return encode_arinc429_bcd(self.label, value, self.sdi)


class Arinc429Transmitter(Block):
    """An ARINC 429 line driver: one input per label, one wire out.

    Labels are interleaved onto the single wire in rate order, one word at
    a time. A word occupies 32 bit times and is followed by a gap of at
    least 4 bit times, so at 100 kbit/s a word costs 320 us + 40 us and no
    more than ~2777 words/s fit on the line, whatever the requested rates.

    Two clocks drive it, which is what gives the model real transport
    latency: `start_clock` latches the input and begins the word, and
    `done_clock` fires 32 bit times later, when the last bit is on the
    wire and a receiver could actually have it. Receivers bind to
    `done_clock` -- see :func:`wire_arinc429`.

    Inputs
        one engineering value per label, in the order given.
    Outputs
        0  ``word``  the 32-bit word currently on the wire (as a float;
           32 bits is exact in double precision)
        1  ``label`` the label of that word, in decimal
        2  ``busy``  1 while a word is being clocked out, 0 in the gap
    """

    WORD, LABEL, BUSY = 0, 1, 2

    def __init__(
        self,
        labels,
        speed: str = "high",
        bitrate_bps: Optional[float] = None,
        gap_bits: int = ARINC429_MIN_GAP_BITS,
        name: Optional[str] = None,
    ):
        self.labels = list(labels)
        if not self.labels:
            raise ValueError("a transmitter needs at least one label")
        if bitrate_bps is None:
            if speed not in ("high", "low"):
                raise ValueError(f"speed must be 'high' or 'low', got {speed!r}")
            bitrate_bps = ARINC429_HIGH_SPEED if speed == "high" else ARINC429_LOW_SPEED
        self.bitrate_bps = float(bitrate_bps)
        if gap_bits < ARINC429_MIN_GAP_BITS:
            raise ValueError(
                f"the standard requires at least {ARINC429_MIN_GAP_BITS} bit "
                f"times between words, got {gap_bits}"
            )
        self.word_time = ARINC429_WORD_BITS / self.bitrate_bps
        self.gap_time = gap_bits / self.bitrate_bps
        self.slot_time = self.word_time + self.gap_time

        super().__init__(
            num_inputs=len(self.labels),
            num_outputs=3,
            name=name,
            inputs=[(lab.name, None) for lab in self.labels],
            outputs=[("word", None), ("label", None), ("busy", None)],
        )

        # a word starts here, and finishes one word time later
        self.start_clock = DynamicClock(
            first_tick=0.0, handler=self._begin_word, name=f"{self.name}_tx"
        )
        self.done_clock = DynamicClock(name=f"{self.name}_rx")
        self.start_clock.bind(self)
        # so System.add() registers the transmit clock on its own; the
        # completion clock is added by wire_arinc429()
        self.clock = self.start_clock

        self._reset()

    # ---- runtime state -----------------------------------------------------
    def _reset(self):
        self.current_word = 0
        self.current_label = 0
        self.words_sent = 0
        self.busy_time = 0.0
        self.max_lateness = 0.0  # worst delay past a label's due time
        self._next_due = np.zeros(len(self.labels))
        self._pending = np.zeros(len(self.labels))
        self._word_end = -np.inf

    def initialize(self):
        super().initialize()
        self._reset()
        self.start_clock.schedule(0.0)

    # ---- transmit scheduling ----------------------------------------------
    def update(self, t, u):
        """Latch the value of whichever label is due; called at word start."""
        self._pending = np.asarray(u, dtype=float).copy()

    def _begin_word(self, t):
        """Pick the most overdue label, put its word on the wire, and
        schedule both the end of this word and the next word start."""
        index = self._select_label(t)
        if index is None:  # nothing due yet: idle until the earliest one is
            self.start_clock.schedule(float(np.min(self._next_due)))
            return

        spec = self.labels[index]
        self.max_lateness = max(self.max_lateness, t - self._next_due[index])
        self.current_word = spec.encode(float(self._pending[index]))
        self.current_label = spec.label
        self.words_sent += 1
        self.busy_time += self.word_time
        self._word_end = t + self.word_time

        period = 1.0 / spec.rate_hz
        # keep the nominal cadence rather than drifting off the last
        # transmission; a label that could not be served on time is late,
        # not re-phased
        self._next_due[index] = max(self._next_due[index] + period, t + self.word_time)

        self.done_clock.schedule(self._word_end)
        self.start_clock.schedule(t + self.slot_time)
        log.debug(
            "%s: label %03o at t=%.6f (word 0x%08X)",
            self.name,
            spec.label,
            t,
            self.current_word,
        )

    def _select_label(self, t):
        """The label furthest past its due time; None if none is due."""
        index = int(np.argmin(self._next_due))
        return index if self._next_due[index] - t <= 1e-12 else None

    def output(self, t):
        busy = 1.0 if t < self._word_end else 0.0
        return np.array([float(self.current_word), float(self.current_label), busy])

    # ---- reporting ---------------------------------------------------------
    @property
    def scheduled_utilisation(self) -> float:
        """Fraction of the line the configured labels ask for.

        Above 1.0 the set cannot fit and labels will be transmitted late,
        whatever the requested rates -- worth checking before a run.
        """
        return sum(lab.rate_hz for lab in self.labels) * self.slot_time

    def measured_utilisation(self, t_final: float) -> float:
        """Fraction of ``[0, t_final]`` actually spent clocking out words."""
        return self.busy_time / t_final if t_final > 0 else 0.0


class Arinc429Receiver(Block):
    """An ARINC 429 line receiver: decodes the labels it subscribes to.

    It samples the wire when the transmitter finishes a word (it is bound
    to the transmitter's `done_clock`), decodes it, and holds the value
    until that label is refreshed -- so the output is a genuine
    zero-order hold at the label's refresh rate, with the word's
    transmission time as transport delay.

    Words whose parity fails, or whose SSM is not "normal operation" when
    `require_normal_ssm` is set, are counted and DISCARDED: the held value
    goes stale rather than being corrupted, which is what a real receiver
    does.

    Outputs
        ``value_<label>`` per subscribed label (held), then
        ``age_<label>``   seconds since that label was last refreshed.
    """

    def __init__(
        self,
        labels,
        initial_values=None,
        require_normal_ssm: bool = True,
        label_reversed: bool = True,
        name: Optional[str] = None,
    ):
        self.subscriptions = [
            lab if isinstance(lab, Arinc429Label) else Arinc429Label(lab, rate_hz=1.0)
            for lab in labels
        ]
        if not self.subscriptions:
            raise ValueError("a receiver needs at least one label")
        self.require_normal_ssm = bool(require_normal_ssm)
        self.label_reversed = bool(label_reversed)
        self._index_of = {spec.label: i for i, spec in enumerate(self.subscriptions)}

        n = len(self.subscriptions)
        super().__init__(
            num_inputs=1,
            num_outputs=2 * n,
            name=name,
            inputs=[("word", None)],
            outputs=(
                [(f"value_{s.name}", None) for s in self.subscriptions]
                + [(f"age_{s.name}", "s") for s in self.subscriptions]
            ),
        )
        self.initial_values = (
            np.zeros(n)
            if initial_values is None
            else np.atleast_1d(np.asarray(initial_values, dtype=float))
        )
        if self.initial_values.size != n:
            raise ValueError(
                f"initial_values has {self.initial_values.size} entries, "
                f"but {n} labels are subscribed"
            )
        self._reset()

    def _reset(self):
        self.values = self.initial_values.copy()
        self.last_rx = np.zeros(len(self.subscriptions))
        self.words_accepted = 0
        self.parity_errors = 0
        self.rejected_ssm = 0
        self._last_raw = None

    def initialize(self):
        super().initialize()
        self._reset()

    def update(self, t, u):
        """Called when the transmitter finishes clocking out a word."""
        raw = int(round(float(u[0])))
        if raw == 0:
            return  # idle line
        word = decode_arinc429(raw, self.label_reversed)
        index = self._index_of.get(word.label)
        if index is None:
            return  # not a label this receiver listens to
        if not word.parity_ok:
            self.parity_errors += 1
            return
        if self.require_normal_ssm and not word.is_normal_operation:
            self.rejected_ssm += 1
            return

        spec = self.subscriptions[index]
        self.values[index] = (
            word.bnr_value(spec.max_value)
            if spec.encoding == "bnr"
            else word.bcd_value()
        )
        self.last_rx[index] = t
        self.words_accepted += 1

    def output(self, t):
        # age before the first reception is simply the elapsed time
        return np.concatenate([self.values, t - self.last_rx])


def wire_arinc429(system, transmitter: Arinc429Transmitter, *receivers):
    """Put `receivers` on `transmitter`'s wire, with the right timing.

    Two things are needed and it is easy to do only one of them: the
    connection carrying the word, and the binding that makes a receiver
    sample when the word FINISHES rather than when it starts.
    """
    system.add_clock(transmitter.start_clock)
    system.add_clock(transmitter.done_clock)
    for rx in receivers:
        system.connect(transmitter, Arinc429Transmitter.WORD, rx, 0)
        transmitter.done_clock.bind(rx)
    return transmitter


# ==========================================================================
# MIL-STD-1553B
# ==========================================================================
MILSTD1553_BITRATE = 1_000_000.0  # bit/s
MILSTD1553_WORD_BITS = 20  # 3 sync + 16 data + 1 parity


@dataclass
class MilStd1553Message:
    """One transfer in the bus controller's schedule.

    direction
        ``"BC2RT"``, ``"RT2BC"`` or ``"RT2RT"``.
    rt, subaddress, word_count
        The addressed terminal, its subaddress, and how many 16-bit data
        words move (1..32).
    rate_hz
        How often the message runs. The bus controller turns this into a
        slot in the minor/major frame structure.
    rt_dest, subaddress_dest
        The receiving terminal for ``RT2RT``.
    """

    direction: str
    rt: int
    subaddress: int
    word_count: int
    rate_hz: float
    rt_dest: Optional[int] = None
    subaddress_dest: Optional[int] = None
    name: Optional[str] = None
    # filled in by the bus controller when it builds the frame
    period_frames: int = field(default=1, init=False)
    phase: int = field(default=0, init=False)

    def __post_init__(self):
        if self.direction not in ("BC2RT", "RT2BC", "RT2RT"):
            raise ValueError(
                f"direction must be BC2RT, RT2BC or RT2RT, got {self.direction!r}"
            )
        if not 1 <= self.word_count <= 32:
            raise ValueError("word_count must be between 1 and 32")
        if not 0 <= self.rt <= 31:
            raise ValueError("rt must be a 5-bit terminal address (0..31)")
        if self.direction == "RT2RT" and self.rt_dest is None:
            raise ValueError("an RT2RT message needs rt_dest")
        if self.subaddress_dest is None:
            self.subaddress_dest = self.subaddress
        if self.name is None:
            self.name = f"{self.direction}_RT{self.rt}SA{self.subaddress}"

    def duration(self, word_time: float, response_time: float) -> float:
        """Time the message occupies the bus, gap excluded.

        BC2RT  command + N data, the RT responds with its status word.
        RT2BC  command, the RT responds with status + N data.
        RT2RT  receive command + transmit command, the source RT answers
               with status + N data, then the sink RT answers with status.
        """
        if self.direction == "BC2RT":
            words = 1 + self.word_count + 1
            responses = 1
        elif self.direction == "RT2BC":
            words = 1 + 1 + self.word_count
            responses = 1
        else:  # RT2RT
            words = 2 + 1 + self.word_count + 1
            responses = 2
        return words * word_time + responses * response_time


class MilStd1553Bus:
    """The shared medium: timing constants and the data words in flight.

    1553 is multi-drop, so values are exchanged THROUGH this object rather
    than over point-to-point khimsim connections -- see the module
    docstring. Terminals read and write buffers keyed by
    ``(rt, subaddress)``.
    """

    def __init__(
        self,
        bitrate_bps: float = MILSTD1553_BITRATE,
        response_time: float = 8e-6,
        gap: float = 4e-6,
    ):
        if not 4e-6 <= response_time <= 12e-6:
            raise ValueError(
                "the standard allows an RT response time of 4..12 us, "
                f"got {response_time * 1e6:.1f} us"
            )
        if gap < 4e-6:
            raise ValueError("the inter-message gap must be at least 4 us")
        self.bitrate_bps = float(bitrate_bps)
        self.word_time = MILSTD1553_WORD_BITS / self.bitrate_bps
        self.response_time = float(response_time)
        self.gap = float(gap)
        self.buffers = {}

    def put(self, rt, subaddress, values):
        self.buffers[(rt, subaddress)] = np.asarray(values, dtype=float).copy()

    def get(self, rt, subaddress, word_count):
        buf = self.buffers.get((rt, subaddress))
        if buf is None:
            return np.zeros(word_count)
        return buf[:word_count]

    def clear(self):
        self.buffers.clear()


class MilStd1553BusController(Block):
    """The bus controller: it owns the schedule and drives the bus.

    Messages are placed in a minor/major frame structure built from their
    rates: a message at `rate_hz` runs every ``minor_frame_hz / rate_hz``
    minor frames, and messages sharing a period are spread across
    different frames so the load is balanced rather than piled into
    frame 0.

    Each minor frame the controller walks its message list, occupying the
    bus for each message's real duration and leaving the inter-message
    gap. If the list does not fit in the frame, the overshoot is counted
    in :attr:`overruns` and reported -- which is the question a schedule
    simulation is usually asked to answer.

    Inputs
        the data words the CONTROLLER sources, i.e. the concatenated
        `word_count` of every BC2RT message, in schedule order.
    Outputs
        0  ``busy``         1 while a message is on the bus
        1  ``frame``        minor frame index
        2  ``utilisation``  busy fraction of the last completed frame
        3  ``overruns``     running count of frames that did not fit
        then the data words the controller RECEIVES, i.e. the concatenated
        `word_count` of every RT2BC message, in schedule order.
    """

    BUSY, FRAME, UTILISATION, OVERRUNS = 0, 1, 2, 3
    _N_STATUS = 4

    def __init__(
        self,
        bus: MilStd1553Bus,
        messages,
        minor_frame_hz: float = 50.0,
        name: Optional[str] = None,
    ):
        self.bus = bus
        self.messages = list(messages)
        if not self.messages:
            raise ValueError("a bus controller needs at least one message")
        self.minor_frame_hz = float(minor_frame_hz)
        self.frame_time = 1.0 / self.minor_frame_hz
        self._build_frame_schedule()

        self._tx = [m for m in self.messages if m.direction == "BC2RT"]
        self._rx = [m for m in self.messages if m.direction == "RT2BC"]
        self._tx_slice, n_in = _port_slices(self._tx)
        self._rx_slice, n_out = _port_slices(self._rx)

        super().__init__(
            num_inputs=n_in,
            num_outputs=self._N_STATUS + n_out,
            name=name,
            inputs=_port_names(self._tx),
            outputs=(
                [
                    ("busy", None),
                    ("frame", None),
                    ("utilisation", None),
                    ("overruns", None),
                ]
                + _port_names(self._rx)
            ),
        )

        self.start_clock = DynamicClock(
            first_tick=0.0, handler=self._begin_message, name=f"{self.name}_bc"
        )
        self.done_clock = DynamicClock(
            handler=self._end_message, name=f"{self.name}_done"
        )
        self.start_clock.bind(self)
        self.done_clock.bind(self)
        self.clock = self.start_clock
        self.terminals = {}  # address -> MilStd1553RemoteTerminal
        self._reset()

    # ---- frame construction ------------------------------------------------
    def _build_frame_schedule(self):
        """Assign each message a period in minor frames and a phase."""
        used_by_period = {}
        for msg in self.messages:
            if msg.rate_hz > self.minor_frame_hz + 1e-9:
                raise ValueError(
                    f"{msg.name} asks for {msg.rate_hz} Hz but the minor frame "
                    f"runs at {self.minor_frame_hz} Hz -- raise minor_frame_hz"
                )
            period = max(1, int(round(self.minor_frame_hz / msg.rate_hz)))
            msg.period_frames = period
            # spread same-period messages over distinct frames
            msg.phase = used_by_period.get(period, 0) % period
            used_by_period[period] = used_by_period.get(period, 0) + 1
        self.major_frame_frames = int(
            np.lcm.reduce([m.period_frames for m in self.messages])
        )

    def messages_in_frame(self, frame_index: int):
        return [
            m
            for m in self.messages
            if frame_index % m.period_frames == m.phase % m.period_frames
        ]

    def frame_duration(self, frame_index: int) -> float:
        """Bus time the given minor frame needs, gaps included."""
        return sum(
            m.duration(self.bus.word_time, self.bus.response_time) + self.bus.gap
            for m in self.messages_in_frame(frame_index)
        )

    @property
    def worst_frame_utilisation(self) -> float:
        """Utilisation of the fullest minor frame in the major frame.

        Above 1.0 the schedule cannot be met -- check this before running.
        """
        return max(
            self.frame_duration(k) / self.frame_time
            for k in range(self.major_frame_frames)
        )

    # ---- runtime -----------------------------------------------------------
    #
    # All bus transfers happen in the two clock HANDLERS, never in update().
    # The simulator runs update() on every block bound to a clock BEFORE it
    # calls that clock's handlers, so update() is where each terminal takes
    # a snapshot of its live inputs, and the handlers -- which run once the
    # snapshots are fresh -- are where data actually moves.
    def _reset(self):
        self.frame_index = 0
        self.overruns = 0
        self.dropped_messages = 0
        self.messages_sent = 0
        self.bus.clear()
        self.active = None
        self._busy_this_frame = 0.0
        self.last_utilisation = 0.0
        self._message_end = -np.inf
        self._frame_start = 0.0
        self._queue = list(self.messages_in_frame(0))
        self.snapshot = np.zeros(self.num_inputs)
        self.received = np.zeros(self.num_outputs - self._N_STATUS)

    def initialize(self):
        super().initialize()
        self._reset()
        self.start_clock.schedule(0.0)

    def attach(self, terminal):
        """Register a remote terminal and put it on the bus timing."""
        if terminal.address in self.terminals:
            raise ValueError(f"RT address {terminal.address} is already taken")
        self.terminals[terminal.address] = terminal
        self.start_clock.bind(terminal)
        self.done_clock.bind(terminal)
        terminal.controller = self
        return terminal

    def update(self, t, u):
        """Snapshot the words this controller sources. No bus access here."""
        self.snapshot = np.asarray(u, dtype=float).copy()

    def _begin_message(self, t):
        """Put the next message on the bus, or wait for the frame boundary."""
        if t >= self._frame_start + self.frame_time - 1e-12:
            if self._queue:  # the frame ran out of time before its list did
                self.overruns += 1
                self.dropped_messages += len(self._queue)
                log.debug(
                    "%s: frame %d overran, %d message(s) dropped",
                    self.name,
                    self.frame_index,
                    len(self._queue),
                )
            self._close_frame()
            self._open_frame()

        if not self._queue:  # an empty frame: idle until the next one
            self.start_clock.schedule(self._frame_start + self.frame_time)
            return

        msg = self._queue.pop(0)
        self._source(msg)

        duration = msg.duration(self.bus.word_time, self.bus.response_time)
        self.active = msg
        self.messages_sent += 1
        self._busy_this_frame += duration
        self._message_end = t + duration

        self.done_clock.schedule(self._message_end)
        self.start_clock.schedule(self._message_end + self.bus.gap)
        log.debug("%s: %s at t=%.6f (%.1f us)", self.name, msg.name, t, duration * 1e6)

    def _end_message(self, t):
        """The message is off the bus: hand the words to whoever receives."""
        msg = self.active
        if msg is None:
            return
        if msg.direction == "RT2BC":
            lo, hi = self._rx_slice[msg.name]
            self.received[lo:hi] = self.bus.get(msg.rt, msg.subaddress, msg.word_count)
        else:
            sink = self.terminals.get(
                msg.rt_dest if msg.direction == "RT2RT" else msg.rt
            )
            if sink is not None:
                sink.receive(t, msg)

    def _source(self, msg):
        """Copy the message's data words from their source onto the bus."""
        if msg.direction == "BC2RT":
            lo, hi = self._tx_slice[msg.name]
            self.bus.put(msg.rt, msg.subaddress, self.snapshot[lo:hi])
            return
        source = self.terminals.get(msg.rt)
        if source is not None:
            source.transmit(msg)

    def _close_frame(self):
        self.last_utilisation = self._busy_this_frame / self.frame_time
        self.frame_index += 1

    def _open_frame(self):
        self._busy_this_frame = 0.0
        self._frame_start = self.frame_index * self.frame_time
        self._queue = list(self.messages_in_frame(self.frame_index))

    def output(self, t):
        busy = 1.0 if t < self._message_end else 0.0
        status = np.array(
            [
                busy,
                float(self.frame_index),
                float(self.last_utilisation),
                float(self.overruns),
            ]
        )
        return np.concatenate([status, self.received])


class MilStd1553RemoteTerminal(Block):
    """A remote terminal: sources some subaddresses, sinks others.

    It is bound to the controller's clocks by
    :meth:`MilStd1553BusController.attach`, so at a message START it puts
    its live input values on the bus if it is the source, and at the
    message END it latches from the bus if it is the sink.

    Inputs
        the data words this terminal TRANSMITS, i.e. the concatenated
        counts of `tx_subaddresses`, in the order given.
    Outputs
        the data words this terminal RECEIVES (`rx_subaddresses`, held),
        then ``age`` -- seconds since this terminal was last written to,
        which is the staleness a consumer should be watching.
    """

    def __init__(
        self,
        bus: MilStd1553Bus,
        address: int,
        tx_subaddresses=None,
        rx_subaddresses=None,
        name: Optional[str] = None,
    ):
        if not 0 <= address <= 31:
            raise ValueError("a terminal address is 5 bits (0..31)")
        self.bus = bus
        self.address = int(address)
        self.tx_subaddresses = dict(tx_subaddresses or {})
        self.rx_subaddresses = dict(rx_subaddresses or {})
        if not self.tx_subaddresses and not self.rx_subaddresses:
            raise ValueError(f"RT{address} neither sources nor sinks anything")
        self.controller = None

        self._tx_slice, n_in = _slices_from_dict(self.tx_subaddresses)
        self._rx_slice, n_out = _slices_from_dict(self.rx_subaddresses)

        super().__init__(
            num_inputs=n_in,
            num_outputs=n_out + 1,
            name=name or f"RT{address}",
            inputs=_names_from_dict(self.tx_subaddresses, "tx"),
            outputs=_names_from_dict(self.rx_subaddresses, "rx") + [("age", "s")],
        )
        self._reset()

    def _reset(self):
        self.received = np.zeros(self.num_outputs - 1)
        self.snapshot = np.zeros(self.num_inputs)
        self.last_rx = 0.0
        self.words_received = 0
        self.words_transmitted = 0

    def initialize(self):
        super().initialize()
        self._reset()

    def update(self, t, u):
        """Snapshot this terminal's live inputs; the controller's handlers
        do the actual bus access once every snapshot is fresh."""
        self.snapshot = np.asarray(u, dtype=float).copy()

    def transmit(self, msg):
        """Put this terminal's data on the bus. Called by the controller."""
        lo, hi = self._tx_slice.get(msg.subaddress, (None, None))
        if lo is None:
            log.debug(
                "%s: asked for SA%d, which it does not publish",
                self.name,
                msg.subaddress,
            )
            return
        self.bus.put(msg.rt, msg.subaddress, self.snapshot[lo:hi])
        self.words_transmitted += msg.word_count

    def receive(self, t, msg):
        """Latch data addressed to this terminal. Called by the controller."""
        subaddress = msg.subaddress_dest if msg.direction == "RT2RT" else msg.subaddress
        lo, hi = self._rx_slice.get(subaddress, (None, None))
        if lo is None:
            log.debug("%s: SA%d addressed but not subscribed", self.name, subaddress)
            return
        self.received[lo:hi] = self.bus.get(msg.rt, msg.subaddress, msg.word_count)
        self.last_rx = t
        self.words_received += msg.word_count

    def output(self, t):
        return np.concatenate([self.received, [t - self.last_rx]])


def wire_1553(system, controller: MilStd1553BusController, *terminals):
    """Register the controller's clocks and put `terminals` on the bus.

    1553 data rides the shared `MilStd1553Bus`, not khimsim connections,
    so this is the whole wiring step -- connect each terminal's own
    engineering signals to the rest of the diagram as usual.
    """
    system.add_clock(controller.start_clock)
    system.add_clock(controller.done_clock)
    for terminal in terminals:
        controller.attach(terminal)
    return controller


# ---- small helpers for laying data words out on ports ---------------------
def _port_slices(messages):
    slices, offset = {}, 0
    for msg in messages:
        slices[msg.name] = (offset, offset + msg.word_count)
        offset += msg.word_count
    return slices, offset


def _port_names(messages):
    return [
        (f"{msg.name}_w{i}", None) for msg in messages for i in range(msg.word_count)
    ]


def _slices_from_dict(subaddresses):
    slices, offset = {}, 0
    for subaddress, count in subaddresses.items():
        slices[subaddress] = (offset, offset + count)
        offset += count
    return slices, offset


def _names_from_dict(subaddresses, prefix):
    return [
        (f"{prefix}_sa{subaddress}_w{i}", None)
        for subaddress, count in subaddresses.items()
        for i in range(count)
    ]
