"""Tests for the khimsim logging facility: silent by default, per-subsystem
toggling, and no logging on the hot path."""
import io
import logging

import numpy as np
import pytest

import khimsim
from khimsim import (System, Simulator, Constant, Sine, Integrator, Relay,
                     get_logger, enable_logging, disable_logging, set_log_level)


@pytest.fixture(autouse=True)
def _reset_logging():
    """Restore every khimsim logger to NOTSET after each test."""
    yield
    for name in ("khimsim",) + tuple(f"khimsim.{s}" for s in khimsim.SUBSYSTEMS):
        logging.getLogger(name).setLevel(logging.NOTSET)


def _small_run(sim=None):
    sys = System()
    src = sys.add(Sine(amplitude=1.0, frequency=1.0, name="src"))
    integ = sys.add(Integrator(name="i"))
    sys.connect(src, 0, integ, 0)
    return (sim or Simulator(sys)).run(0.0, 2.0, dt_max=0.05)


# ==============================================================================
# silent by default
# ==============================================================================
def test_silent_by_default(capsys):
    _small_run()
    out = capsys.readouterr()
    assert out.err == "" and out.out == ""     # NullHandler swallows everything


def test_root_has_nullhandler():
    root = logging.getLogger("khimsim")
    assert any(isinstance(h, logging.NullHandler) for h in root.handlers)


# ==============================================================================
# capturing via a handler + level (integration path, no console handler)
# ==============================================================================
def _attach_capture(logger_name):
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setLevel(logging.DEBUG)
    lg = logging.getLogger(logger_name)
    lg.addHandler(h)
    return buf, h, lg


def test_set_log_level_enables_records():
    buf, h, lg = _attach_capture("khimsim.simulator")
    try:
        set_log_level("DEBUG", "simulator")
        _small_run()
        text = buf.getvalue()
    finally:
        lg.removeHandler(h)
    assert "region" in text and "simulate_scipy" in text


def test_per_subsystem_isolation():
    # enable ONLY the scheduler; the simulator logger must stay silent
    sim_buf, sim_h, sim_lg = _attach_capture("khimsim.simulator")
    sch_buf, sch_h, sch_lg = _attach_capture("khimsim.scheduler")
    try:
        set_log_level("DEBUG", "scheduler")        # simulator left at NOTSET
        # a clocked system so the scheduler actually logs ticks
        sys = System()
        ref = sys.add(Constant(1.0, name="ref"))
        from khimsim import ZeroOrderHolder
        zoh = sys.add(ZeroOrderHolder(period=0.25, name="zoh"))
        sys.connect(ref, 0, zoh, 0)
        # needs a continuous state to hit simulate_scipy's tick logging
        integ = sys.add(Integrator(name="plant"))
        sys.connect(zoh, 0, integ, 0)
        Simulator(sys).run(0.0, 1.0, dt_max=0.05)
        sch_text = sch_buf.getvalue()
        sim_text = sim_buf.getvalue()
    finally:
        sch_lg.removeHandler(sch_h)
        sim_lg.removeHandler(sim_h)
    assert "tick" in sch_text                       # scheduler spoke
    assert sim_text == ""                           # simulator stayed silent


def test_events_subsystem_logs_handlers():
    buf, h, lg = _attach_capture("khimsim.events")
    try:
        set_log_level("DEBUG", "events")
        sys = System()
        src = sys.add(Sine(amplitude=2.0, frequency=1.0, name="src"))
        relay = sys.add(Relay(switch_on=1.0, switch_off=-1.0,
                              on_output=1.0, off_output=-1.0, name="r"))
        integ = sys.add(Integrator(name="i"))
        sys.connect(src, 0, relay, 0)
        sys.connect(relay, 0, integ, 0)
        Simulator(sys).run(0.0, 4.0, dt_max=0.05)
        text = buf.getvalue()
    finally:
        lg.removeHandler(h)
    assert "handler" in text and "fired" in text


# ==============================================================================
# enable_logging / disable_logging convenience
# ==============================================================================
def test_enable_logging_writes_to_stream():
    stream = io.StringIO()
    enable_logging("INFO", stream=stream)
    try:
        _small_run()
    finally:
        disable_logging()
    text = stream.getvalue()
    assert "run [scipy]" in text and "run done" in text


def test_disable_logging_silences_subsystem():
    stream = io.StringIO()
    enable_logging("DEBUG", stream=stream)
    disable_logging("simulator")           # mute just the simulator
    try:
        _small_run()
    finally:
        disable_logging()
    assert "region" not in stream.getvalue()


def test_set_log_level_accepts_names_and_ints():
    set_log_level("WARNING", "fmu")
    assert get_logger("fmu").level == logging.WARNING
    set_log_level(logging.INFO, "fmu")
    assert get_logger("fmu").level == logging.INFO
    with pytest.raises(ValueError):
        set_log_level("NOTALEVEL")


def test_get_logger_names():
    assert get_logger().name == "khimsim"
    assert get_logger("simulator").name == "khimsim.simulator"


# ==============================================================================
# efficiency: the hot path (derivative / _compute_outputs) never logs
# ==============================================================================
def test_no_logging_on_hot_path():
    # Even with DEBUG on everywhere, a full-DEBUG run must not emit a record
    # for every solver step: the per-step derivative/output evaluation is
    # NOT instrumented. We assert the record count is tiny relative to the
    # number of function evaluations.
    records = []

    class Counter(logging.Handler):
        def emit(self, record):
            records.append(record)

    h = Counter()
    lg = logging.getLogger("khimsim")
    lg.addHandler(h)
    try:
        set_log_level("DEBUG")             # whole library at DEBUG
        res = _small_run()
    finally:
        lg.removeHandler(h)

    n_samples = len(res.t)                 # ~ number of solver steps kept
    # region/run granularity => O(1)-ish, far below one-per-sample
    assert len(records) < n_samples, \
        f"{len(records)} records for {n_samples} samples -- logging is per-step"
    assert len(records) < 20               # a smooth 1-region run: a handful
