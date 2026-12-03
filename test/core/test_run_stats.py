"""`SimulationResult.stats` -- what a run actually cost.

scipy reports `nfev`, `njev` and `nlu` from every `solve_ivp` call and
blocksim used to throw all three away, which meant the only way to find
out why a run was slow was to guess. These are the counters, summed over
the whole run, plus the ones the engine owns.
"""

import numpy as np
import pytest

from blocksim import (
    Block,
    Gain,
    PeriodicClock,
    Simulator,
    Sine,
    Step,
    Sum,
    System,
    TransferFunction,
    ZeroOrderHolder,
)
from blocksim.core import RunStats


def lag_chain(n=8, first_tau=0.5):
    """`n` first-order lags. A small `first_tau` makes it stiff."""
    sys = System()
    previous = sys.add(Sine(frequency=0.5, name="u"))
    for i in range(n):
        tau = first_tau if i == 0 else 0.5
        lag = sys.add(TransferFunction([1.0], [tau, 1.0], name=f"lag{i}"))
        sys.connect(previous, 0, lag, 0)
        previous = lag
    return sys.compile(), previous


class Ball(Block):
    """A bouncing ball: one terminal event per impact."""

    def __init__(self, restitution=0.8, name="ball"):
        super().__init__(
            num_states=2,
            num_outputs=2,
            name=name,
            outputs=[("h", None), ("v", None)],
            states=[("h", None), ("v", None)],
        )
        self.x0 = np.array([1.0, 0.0])
        self.restitution = restitution
        self.add_event(self.hit_ground, self.bounce, direction=-1, name="impact")

    def derivative(self, t, x):
        return np.array([x[1], -9.81])

    def output(self, t, x):
        return np.copy(x)

    def hit_ground(self, t, x):
        return x[0]

    def bounce(self, t, x):
        return np.array([0.0, -self.restitution * x[1]])


def test_a_run_reports_the_integrator_counters():
    system, _ = lag_chain()
    result = Simulator(system).run(0.0, 3.0)

    assert isinstance(result.stats, RunStats)
    assert result.stats.nfev > 0, "an integrated run evaluated the RHS at least once"
    assert result.stats.integrate_calls == 1, "one region, no events, one solve_ivp"
    assert result.stats.regions == 1
    assert result.stats.method == "RK45"


def test_an_explicit_method_forms_no_jacobian():
    """RK45 never factorizes anything, and saying so is information --
    a nonzero `nlu` here would mean the wrong method was chosen."""
    system, _ = lag_chain()
    stats = Simulator(system, method="RK45").run(0.0, 3.0).stats
    assert stats.njev == 0
    assert stats.nlu == 0


def test_an_implicit_method_reports_its_factorizations():
    """The counters are the difference between "this was slow" and
    knowing why: an implicit run refactorizing on nearly every step is a
    different problem from one evaluating the RHS too often."""
    system, _ = lag_chain()
    stats = Simulator(system, method="BDF").run(0.0, 3.0).stats
    assert stats.njev > 0, "BDF has to form a Jacobian"
    assert stats.nlu > 0, "BDF has to factorize it"


def test_auto_reports_the_method_it_actually_chose():
    """`method="auto"` resolves before the run; the stats say to what,
    so a surprising cost can be traced to a surprising choice."""
    smooth, _ = lag_chain(first_tau=0.5)
    stiff, _ = lag_chain(first_tau=1e-4)

    assert Simulator(smooth).run(0.0, 3.0).stats.method == "RK45"
    stiff_stats = Simulator(stiff).run(0.0, 3.0).stats
    assert stiff_stats.method == "BDF"
    assert stiff_stats.nlu > 0


def test_events_are_counted_as_restarts():
    """blocksim stops at each terminal event and integrates again, so
    scipy's per-call counters have to be summed -- and the restart count
    is what says how many times."""
    sys = System()
    sys.add(Ball())
    sys.compile()
    result = Simulator(sys).run(0.0, 3.0)

    assert len(result.events) > 1, "the ball should bounce more than once"
    assert result.stats.event_restarts == len(result.events)
    # one call per restart, plus the first
    assert result.stats.integrate_calls == result.stats.event_restarts + 1


def test_clock_ticks_are_counted_as_regions():
    """The scheduler cuts the timeline at every tick. A run whose cost is
    surprising for its length is often one that was cut very finely."""
    sys = System()
    source = sys.add(Sine(frequency=0.5, name="u"))
    hold = sys.add(ZeroOrderHolder(period=0.1, initial_value=[0.0], name="zoh"))
    plant = sys.add(TransferFunction([1.0], [0.5, 1.0], name="plant"))
    sys.connect(source, 0, hold, 0)
    sys.connect(hold, 0, plant, 0)
    sys.compile()

    stats = Simulator(sys).run(0.0, 1.0).stats
    assert stats.regions >= 10, f"a 0.1 s clock over 1 s cut {stats.regions} regions"
    assert stats.integrate_calls == stats.regions, "no events, so one solve per region"


def test_the_diagram_cost_is_counted_separately_from_the_integrator():
    """`output_passes` is the engine's own work. It is normally larger
    than `nfev`, because events and recording evaluate outputs too."""
    system, _ = lag_chain()
    stats = Simulator(system).run(0.0, 3.0).stats
    assert stats.output_passes > 0
    assert stats.output_passes >= stats.nfev


def test_algebraic_loops_report_their_own_iterations():
    """A loop is solved at every evaluation, and how hard that is does
    not show up in any integrator counter."""
    sys = System()
    source = sys.add(Step(step_time=0.5, step_value=1.0, name="u"))
    junction = sys.add(Sum(signs="+-", name="junction"))
    gain = sys.add(Gain(K=4.0, name="k"))
    plant = sys.add(TransferFunction([1.0], [1.0, 0.6, 1.0], name="plant"))
    sys.connect(source, 0, junction, 0)
    sys.connect(gain, 0, junction, 1)
    sys.connect(junction, 0, gain, 0)
    sys.connect(junction, 0, plant, 0)
    sys.compile()

    stats = Simulator(sys).run(0.0, 3.0).stats
    assert stats.algebraic_solves > 0
    assert stats.algebraic_nfev > stats.algebraic_solves, (
        "each solve costs at least one residual evaluation"
    )


def test_a_stateless_run_reports_zero_integrator_work():
    """No continuous states means no integrator. Zero is the honest
    answer, not a missing field."""
    sys = System()
    source = sys.add(Sine(frequency=1.0, name="u"))
    gain = sys.add(Gain(K=2.0, name="g"))
    sys.connect(source, 0, gain, 0)
    sys.compile()

    stats = Simulator(sys).run(0.0, 3.0).stats
    assert (stats.nfev, stats.njev, stats.nlu, stats.integrate_calls) == (0, 0, 0, 0)
    assert stats.output_passes > 0, "the diagram was still evaluated"


def test_the_counters_start_from_zero_on_every_run():
    """Two runs of one system must not accumulate into each other."""
    system, _ = lag_chain()
    simulator = Simulator(system)
    first = simulator.run(0.0, 3.0).stats
    second = simulator.run(0.0, 3.0).stats
    assert first.nfev == second.nfev
    assert first.output_passes == second.output_passes


def test_stats_print_as_one_readable_line():
    system, _ = lag_chain()
    text = str(Simulator(system).run(0.0, 1.0).stats)
    for field in ("nfev=", "njev=", "nlu=", "output_passes=", "method="):
        assert field in text


def test_a_clocked_run_also_reports_stats():
    """The zero-state path keeps its own counters; the only difference
    is that there is no integrator to report."""
    clock = PeriodicClock(period=0.25)

    class Counter(Block):
        def __init__(self):
            self.clock = clock
            super().__init__(
                num_outputs=1,
                num_discrete=1,
                clock=clock,
                name="counter",
                outputs=[("n", None)],
                discrete=[("n", None)],
            )
            self.clock.bind(self)
            self.xd0 = np.zeros(1)
            self.xd = np.zeros(1)

        def initialize(self):
            super().initialize()
            self.xd = np.zeros(1)

        def update(self, t):
            self.xd = self.xd + 1.0

        def output(self, t):
            return np.copy(self.xd)

    sys = System()
    sys.add(Counter())
    sys.compile()
    stats = Simulator(sys).run(0.0, 1.0).stats
    assert stats.regions >= 4
    assert stats.nfev == 0
    assert stats.output_passes > 0


@pytest.mark.parametrize("method", ["RK45", "BDF", "Radau"])
def test_every_method_reports_something(method):
    system, _ = lag_chain()
    stats = Simulator(system, method=method).run(0.0, 2.0).stats
    assert stats.nfev > 0
    assert stats.method == method
