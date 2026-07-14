"""Tests for the lazy Scheduler, Clock-as-Iterable, and DynamicClock."""
import itertools
import numpy as np
import pytest

from khimsim import (System, Simulator, Scheduler, Clock, PeriodicClock,
                     ListClock, DynamicClock, Region, StopSimulation,
                     Constant, Integrator, ZeroOrderHolder, Sine)


# ==============================================================================
# lazy == eager for static clocks (no behaviour change)
# ==============================================================================
def _region_tuples(regions):
    return [(round(r.t_start, 9), round(r.t_final, 9),
             tuple(c.name for c in r.clock_handlers)) for r in regions]


def test_iter_regions_matches_get_regions_periodic():
    sch = Scheduler()
    sch.clocks = [PeriodicClock(period=0.3, name="a"),
                  PeriodicClock(period=0.5, name="b")]
    lazy = _region_tuples(sch.iter_regions(0.0, 2.0))
    eager = _region_tuples(sch.get_regions(0.0, 2.0))
    assert lazy == eager
    # boundaries land exactly on every tick of both clocks
    edges = {r[0] for r in lazy} | {r[1] for r in lazy}
    for k in range(1, 7):
        assert round(0.3 * k, 9) in edges or 0.3 * k > 2.0
    for k in range(1, 4):
        assert round(0.5 * k, 9) in edges or 0.5 * k > 2.0


def test_iter_regions_lazy_is_a_generator():
    sch = Scheduler()
    sch.clocks = [PeriodicClock(period=1.0, name="a")]
    it = sch.iter_regions(0.0, 1e9)          # unbounded-ish: must not hang
    first = list(itertools.islice(it, 3))    # only pull 3
    assert len(first) == 3
    assert isinstance(first[0], Region)


# ==============================================================================
# Clock is an Iterable (fresh, repeatable traversal)
# ==============================================================================
def test_clock_iterable_listclock():
    clk = ListClock(times=[0.5, 1.0, 2.5])
    assert list(clk) == [0.5, 1.0, 2.5]
    assert list(clk) == [0.5, 1.0, 2.5]      # repeatable, not one-shot


def test_clock_iterable_periodic_is_infinite():
    clk = PeriodicClock(period=0.25, start=0.0)
    prefix = list(itertools.islice(clk, 4))
    assert np.allclose(prefix, [0.0, 0.25, 0.5, 0.75])


# ==============================================================================
# re-running the same System still fires ticks (restart via iter_regions)
# ==============================================================================
def test_rerun_still_ticks():
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    zoh = sys.add(ZeroOrderHolder(period=0.25, name="zoh"))
    sys.connect(ref, 0, zoh, 0)
    sim = Simulator(sys)
    r1 = sim.run(0.0, 2.0, dt_max=0.05)
    r2 = sim.run(0.0, 2.0, dt_max=0.05)
    assert np.array_equal(r1.t, r2.t)
    assert np.array_equal(r1.y, r2.y)
    assert np.allclose(r2[zoh], 1.0)         # the hold actually sampled


# ==============================================================================
# DynamicClock: runtime-decided ticks the eager schedule can't express
# ==============================================================================
def test_dynamic_clock_self_reschedules():
    fired = []

    clk = DynamicClock(first_tick=1.0)

    def handler(t):
        fired.append(round(t, 6))
        if len(fired) < 3:
            clk.schedule(t + 1.0)            # decide the NEXT tick at runtime
    clk.handler = handler

    sys = System()
    src = sys.add(Constant(1.0, name="src"))
    intg = sys.add(Integrator(name="intg"))  # a continuous state -> scipy path
    sys.connect(src, 0, intg, 0)
    sys.add_clock(clk)

    res = Simulator(sys).run(0.0, 5.0, dt_max=0.1)
    assert fired == [1.0, 2.0, 3.0]
    # integration stopped exactly at each dynamically chosen tick
    for te in fired:
        assert np.any(np.abs(res.t - te) < 1e-9)


def test_dynamic_clock_eager_sees_only_first_tick():
    # the decisive difference: an eager, precomputed schedule runs the
    # generator to completion WITHOUT the caller's handler ever firing, so
    # it only ever sees the single initially-scheduled tick. The lazy loop
    # (exercised in the test above) sees the whole rescheduled sequence.
    clk = DynamicClock(first_tick=1.0, handler=lambda t: clk.schedule(t + 1.0))
    sch = Scheduler()
    sch.clocks = [clk]
    regions = sch.get_regions(0.0, 5.0)      # eager: handler never runs here
    tick_edges = [r.t_start for r in regions if r.clock_handlers]
    assert tick_edges == [1.0]               # just the first tick


def test_dynamic_clock_dormant_when_unscheduled():
    clk = DynamicClock()                     # nothing scheduled
    assert clk.end()
    sch = Scheduler()
    sch.clocks = [clk]
    regions = sch.get_regions(0.0, 3.0)
    assert len(regions) == 1                 # one region spanning the whole window
    assert regions[0].clock_handlers == []


# ==============================================================================
# StopSimulation stops region PRODUCTION (lazy), not just consumption
# ==============================================================================
def test_stop_simulation_halts_region_production():
    produced = []

    class CountingClock(PeriodicClock):
        def next_tick(self):
            produced.append(self.actual_tick())
            super().next_tick()

    clk = CountingClock(period=0.5, name="c")

    def stop_at_1(t):
        if t >= 1.0 - 1e-9:
            raise StopSimulation
    lst = ListClock(times=[1.0], handlers={1.0: stop_at_1}, name="stopper")

    sys = System()
    src = sys.add(Sine(amplitude=1.0, frequency=1.0, name="src"))
    intg = sys.add(Integrator(name="intg"))
    sys.connect(src, 0, intg, 0)
    sys.add_clock(clk)
    sys.add_clock(lst)

    res = Simulator(sys).run(0.0, 100.0, dt_max=0.1)   # would be huge if eager
    assert res.t[-1] <= 1.0 + 1e-9
    # the counting clock was not advanced for the full 100 s horizon
    assert max(produced) <= 1.0 + 1e-9
