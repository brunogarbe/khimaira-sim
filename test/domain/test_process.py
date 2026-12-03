"""
Process and chemical plant.

Closed forms where they exist -- a tank integrates its imbalance, a
valve's characteristic is a formula, equilibrium at `alpha = 1` is the
identity -- and balances where they do not: a column at steady state
must close its component balance, a mixer must conserve what goes into
it, and a reactor's conversion must be what its kinetics say.
"""

import numpy as np
import pytest

from blocksim import AlgebraicGroup, Constant, Simulator, Step, System
from blocksim.process import (
    R_GAS,
    DistillationColumn,
    Reactor,
    StreamMixer,
    StreamSplitter,
    Tank,
    Valve,
    relative_volatility_equilibrium,
)


def run(system, t_final, method="BDF", **kw):
    return Simulator(system, method=method, **kw).run(0.0, t_final)


def channel(sys, block, port, result):
    return result.y[sys.blocks_spec[block].output_index[port], :]


def driven(block, values, name="drive"):
    sys = System()
    source = sys.add(Constant(values, name=name))
    sys.add(block)
    for port in range(block.num_inputs):
        sys.connect(source, port, block, port)
    return sys.compile()


# ==============================================================================
# tank
# ==============================================================================
def test_a_tank_integrates_its_imbalance():
    tank = Tank(area=2.0, height=5.0, level0=1.0, name="T")
    sys = driven(tank, [0.02, 0.01])
    res = run(sys, 100.0, method="RK45", rtol=1e-11, atol=1e-13)
    assert np.allclose(channel(sys, tank, 0, res), 1.0 + 0.01 / 2.0 * res.t)


def test_a_tank_stops_at_empty():
    """Integrated past zero a level goes negative, and every square root
    downstream returns NaN."""
    tank = Tank(area=1.0, height=3.0, level0=0.5, name="T")
    sys = driven(tank, [0.0, 0.01])
    res = run(sys, 200.0, method="RK45", rtol=1e-10, atol=1e-12)
    level = channel(sys, tank, 0, res)
    assert level.min() >= -1e-9
    assert level[-1] == pytest.approx(0.0, abs=1e-6)


def test_a_tank_stops_at_full_and_says_so():
    tank = Tank(area=1.0, height=2.0, level0=1.9, name="T")
    sys = driven(tank, [0.01, 0.0])
    res = run(sys, 100.0, method="RK45", rtol=1e-10, atol=1e-12)
    assert channel(sys, tank, 0, res).max() <= 2.0 + 1e-9
    assert channel(sys, tank, 3, res)[-1] == 1.0  # overflowing


def test_the_head_is_rho_g_h():
    tank = Tank(area=1.0, height=3.0, level0=2.0, density=1000.0, gravity=9.81)
    level, volume, head, _ = tank.output(0.0, np.array([2.0]))
    assert level == 2.0 and volume == 2.0
    assert head == pytest.approx(1000.0 * 9.81 * 2.0)


def test_tank_geometry_is_checked():
    with pytest.raises(ValueError, match="positive"):
        Tank(area=0.0)
    with pytest.raises(ValueError, match="positive"):
        Tank(height=-1.0)


# ==============================================================================
# valve
# ==============================================================================
@pytest.mark.parametrize(
    "characteristic", ["linear", "equal_percentage", "quick_opening"]
)
def test_every_characteristic_spans_shut_to_open(characteristic):
    valve = Valve(characteristic=characteristic)
    assert valve.fraction(0.0) == 0.0
    assert valve.fraction(1.0) == pytest.approx(1.0)
    assert 0.0 < valve.fraction(0.5) < 1.0


def test_a_linear_valve_is_linear():
    valve = Valve(characteristic="linear")
    for x in (0.25, 0.5, 0.75):
        assert valve.fraction(x) == pytest.approx(x)


def test_equal_percentage_opens_late_and_quick_opening_opens_early():
    """The whole reason to choose one over the other."""
    equal = Valve(characteristic="equal_percentage", rangeability=50.0)
    quick = Valve(characteristic="quick_opening")
    linear = Valve(characteristic="linear")
    assert equal.fraction(0.5) < linear.fraction(0.5) < quick.fraction(0.5)


def test_equal_percentage_gives_equal_fractional_change():
    """Its defining property: the same travel multiplies the flow by the
    same factor, whatever the travel."""

    def raw(x):
        """The characteristic before the offset that pins f(0) to zero."""
        return 50.0 ** (x - 1.0)

    assert raw(0.4) / raw(0.2) == pytest.approx(raw(0.8) / raw(0.6))


def test_flow_follows_the_square_root_of_the_pressure_drop():
    valve = Valve(cv=1e-4, characteristic="linear", critical_ratio=1.0)
    flow_low = valve.output(0.0, np.array([1.0, 4e5, 3e5]))[0]
    flow_high = valve.output(0.0, np.array([1.0, 4e5, 0.0]))[0]
    assert flow_high / flow_low == pytest.approx(np.sqrt(4.0), rel=1e-9)


def test_flow_reverses_with_the_pressure_drop():
    valve = Valve(cv=1e-4, characteristic="linear")
    forward = valve.output(0.0, np.array([1.0, 3e5, 2e5]))[0]
    backward = valve.output(0.0, np.array([1.0, 2e5, 3e5]))[0]
    assert forward > 0.0 > backward


def test_a_choked_valve_ignores_the_downstream_pressure():
    """Past the critical ratio the flow stops responding, which is a
    cliff a control loop needs to know about."""
    valve = Valve(cv=1e-4, characteristic="linear", critical_ratio=0.5)
    partly = valve.output(0.0, np.array([1.0, 4e5, 1e5]))  # dp = 3e5 > 2e5
    fully = valve.output(0.0, np.array([1.0, 4e5, 0.0]))  # dp = 4e5
    assert partly[2] == 1.0 and fully[2] == 1.0
    assert partly[0] == pytest.approx(fully[0])


def test_a_shut_valve_passes_nothing():
    valve = Valve(cv=1e-4)
    assert valve.output(0.0, np.array([0.0, 4e5, 0.0]))[0] == 0.0


def test_valve_parameters_are_checked():
    with pytest.raises(ValueError, match="unknown characteristic"):
        Valve(characteristic="butterfly")
    with pytest.raises(ValueError, match="rangeability"):
        Valve(rangeability=1.0)


# ==============================================================================
# reactor
# ==============================================================================
def test_the_rate_constant_is_arrhenius():
    reactor = Reactor(k0=1e10, activation_energy=8e4)
    assert reactor.rate_constant(300.0) == pytest.approx(
        1e10 * np.exp(-8e4 / (R_GAS * 300.0))
    )
    # and it rises steeply with temperature, which is the whole point
    assert reactor.rate_constant(320.0) / reactor.rate_constant(300.0) > 5.0


def test_a_reactor_settles_where_its_balances_close():
    """At steady state the feed brings in exactly what the reaction
    consumes, and the jacket carries off exactly what it releases."""
    reactor = Reactor(volume=0.1, UA=5e4, Ca0=0.5, T0=350.0, name="cstr")
    flow, feed_conc, feed_temp, jacket = 0.1, 1.0, 350.0, 300.0
    sys = driven(reactor, [flow, feed_conc, feed_temp, jacket])

    res = run(sys, 20.0, rtol=1e-9, atol=1e-11)
    concentration = channel(sys, reactor, 0, res)[-1]
    temperature = channel(sys, reactor, 1, res)[-1]

    residence = flow / reactor.volume
    rate = reactor.rate_constant(temperature) * concentration
    assert residence * (feed_conc - concentration) == pytest.approx(rate, rel=1e-4)

    heat_capacity = reactor.density * reactor.specific_heat
    balance = (
        residence * (feed_temp - temperature)
        + reactor.heat_of_reaction * rate / heat_capacity
        + reactor.UA * (jacket - temperature) / (reactor.volume * heat_capacity)
    )
    assert balance == pytest.approx(0.0, abs=1e-4)


def test_a_colder_jacket_gives_less_conversion():
    """Cooling harder slows the reaction, because the rate depends on the
    temperature the cooling is holding down."""
    conversions = []
    for jacket in (280.0, 320.0):
        reactor = Reactor(volume=0.1, Ca0=0.5, T0=340.0, name="cstr")
        sys = driven(reactor, [0.1, 1.0, 350.0, jacket])
        res = run(sys, 30.0, rtol=1e-9, atol=1e-11)
        conversions.append(channel(sys, reactor, 2, res)[-1])
    assert conversions[0] < conversions[1]


def test_conversion_is_what_was_consumed_over_what_was_fed():
    reactor = Reactor()
    _, _, conversion, _, _ = reactor.output(
        0.0, np.array([0.2, 340.0]), np.array([0.1, 0.8, 350.0, 300.0])
    )
    assert conversion == pytest.approx((0.8 - 0.2) / 0.8)


def test_the_reaction_releases_heat_in_proportion_to_the_rate():
    reactor = Reactor(volume=0.2, heat_of_reaction=5e4)
    _, _, _, rate, heat = reactor.output(
        0.0, np.array([0.3, 350.0]), np.array([0.1, 1.0, 350.0, 300.0])
    )
    assert heat == pytest.approx(5e4 * rate * 0.2)


def test_the_adiabatic_temperature_rise_is_physical():
    """The test the other reactor tests cannot be.

    Every other check here recomputes the block's own expression and
    compares it with the block -- which passes whatever the constants
    are. This one checks a MAGNITUDE against the outside world:

        dT_adiabatic = dH * Caf / (rho * cp)

    is what the contents would heat up by with the cooling off and the
    feed fully converted, and for a real exothermic reaction that is tens
    to hundreds of kelvin. The default was once 1000x too small -- a
    J/mol literature value in a J/kmol slot -- and gave 0.2 K, which no
    formula-versus-formula test could see.
    """
    reactor = Reactor()
    feed_concentration = 1.0  # kmol/m^3
    heat_capacity = reactor.density * reactor.specific_heat  # J/(m^3 K)
    adiabatic_rise = reactor.heat_of_reaction * feed_concentration / heat_capacity

    assert 20.0 < adiabatic_rise < 2000.0, (
        f"adiabatic temperature rise is {adiabatic_rise:.3g} K for a 1 kmol/m^3 "
        f"feed, which is not an exothermic reaction. heat_of_reaction is "
        f"J/kmol, so a J/mol value is 1000x too small."
    )

    # and the same statement seen through the block's own watt output
    rate = reactor.rate_constant(350.0) * 0.5
    _, _, _, _, heat = reactor.output(
        0.0, np.array([0.5, 350.0]), np.array([0.1, feed_concentration, 350.0, 300.0])
    )
    assert heat == pytest.approx(reactor.heat_of_reaction * rate * reactor.volume)
    assert heat > 1.0e3, (
        f"a {reactor.volume * 1000:.0f} litre exothermic reactor releasing "
        f"{heat:.1f} W is a light bulb, not a reaction"
    )


def test_reactor_volume_is_checked():
    with pytest.raises(ValueError, match="volume"):
        Reactor(volume=0.0)


# ==============================================================================
# equilibrium and the column
# ==============================================================================
def test_equilibrium_is_the_identity_when_nothing_separates():
    """alpha = 1: the two components are indistinguishable and no column
    on earth will part them."""
    for x in (0.0, 0.3, 0.7, 1.0):
        assert relative_volatility_equilibrium(x, 1.0) == pytest.approx(x)


def test_the_light_component_is_enriched_in_the_vapour():
    for x in (0.1, 0.4, 0.9):
        assert relative_volatility_equilibrium(x, 2.5) > x
    assert relative_volatility_equilibrium(0.0, 2.5) == 0.0
    assert relative_volatility_equilibrium(1.0, 2.5) == pytest.approx(1.0)


def test_equilibrium_needs_a_positive_volatility():
    with pytest.raises(ValueError, match="volatility"):
        relative_volatility_equilibrium(0.5, 0.0)


def test_a_column_separates_and_closes_its_component_balance():
    """At steady state, what goes in as feed leaves as distillate plus
    bottoms -- and the top is richer in the light component than the
    feed, which is why the column is there."""
    feed, feed_composition = 1.0, 0.5
    reflux, boil_up = 2.5, 3.0
    column = DistillationColumn(trays=10, feed_tray=5, alpha=2.5, name="col")
    sys = driven(column, [reflux, boil_up, feed, feed_composition])

    res = run(sys, 4000.0, rtol=1e-9, atol=1e-11)
    x_top = channel(sys, column, 0, res)[-1]
    x_bottom = channel(sys, column, 1, res)[-1]

    distillate = boil_up - reflux
    bottoms = reflux + feed - boil_up
    assert distillate > 0.0 and bottoms > 0.0

    assert x_top > feed_composition > x_bottom
    assert feed * feed_composition == pytest.approx(
        distillate * x_top + bottoms * x_bottom, rel=1e-3
    )


def test_more_trays_separate_better():
    """The one thing a column designer buys with height."""
    tops = []
    for trays in (6, 14):
        column = DistillationColumn(trays=trays, feed_tray=trays // 2, alpha=2.0)
        sys = driven(column, [2.5, 3.0, 1.0, 0.5])
        res = run(sys, 4000.0, rtol=1e-9, atol=1e-11)
        tops.append(channel(sys, column, 0, res)[-1])
    assert tops[1] > tops[0]


def test_compositions_stay_between_zero_and_one():
    column = DistillationColumn(trays=8, feed_tray=4, alpha=3.0)
    sys = driven(column, [3.0, 3.5, 1.0, 0.3])
    res = run(sys, 2000.0, rtol=1e-9, atol=1e-11)
    for port in range(2, 2 + 8):
        profile = channel(sys, column, port, res)
        assert profile.min() >= -1e-9 and profile.max() <= 1.0 + 1e-9


def test_the_column_profile_decreases_down_the_tower():
    """Light at the top, heavy at the bottom, monotonically -- which is
    what a working column looks like and a broken model does not."""
    column = DistillationColumn(trays=10, feed_tray=5, alpha=2.5)
    sys = driven(column, [2.5, 3.0, 1.0, 0.5])
    res = run(sys, 4000.0, rtol=1e-9, atol=1e-11)
    profile = np.array([channel(sys, column, 2 + k, res)[-1] for k in range(10)])
    assert np.all(np.diff(profile) < 1e-6)


def test_column_geometry_is_checked():
    with pytest.raises(ValueError, match="at least"):
        DistillationColumn(trays=2)
    with pytest.raises(ValueError, match="feed tray"):
        DistillationColumn(trays=8, feed_tray=0)
    with pytest.raises(ValueError, match="feed tray"):
        DistillationColumn(trays=8, feed_tray=7)


# ==============================================================================
# connections
# ==============================================================================
def test_a_mixer_weights_by_flow():
    mixer = StreamMixer(n_streams=2)
    flow, composition, temperature = mixer.output(
        0.0, np.array([3.0, 0.2, 300.0, 1.0, 0.6, 400.0])
    )
    assert flow == pytest.approx(4.0)
    assert composition == pytest.approx((3 * 0.2 + 1 * 0.6) / 4)
    assert temperature == pytest.approx((3 * 300 + 1 * 400) / 4)


def test_a_mixer_conserves_what_goes_into_it():
    mixer = StreamMixer(n_streams=3)
    streams = np.array([2.0, 0.1, 290.0, 5.0, 0.9, 350.0, 3.0, 0.4, 310.0])
    flow, composition, temperature = mixer.output(0.0, streams)
    inflows = streams.reshape(3, 3)
    assert flow * composition == pytest.approx(inflows[:, 0] @ inflows[:, 1])
    assert flow * temperature == pytest.approx(inflows[:, 0] @ inflows[:, 2])


def test_a_mixer_with_no_flow_does_not_divide_by_zero():
    mixer = StreamMixer(n_streams=2)
    flow, composition, temperature = mixer.output(
        0.0, np.array([0.0, 0.2, 300.0, 0.0, 0.6, 400.0])
    )
    assert flow == 0.0
    assert composition == pytest.approx(0.4)
    assert temperature == pytest.approx(350.0)


def test_a_splitter_divides_the_flow_and_nothing_else():
    splitter = StreamSplitter(n_streams=3)
    out = splitter.output(0.0, np.array([10.0, 0.35, 320.0, 0.5, 0.2])).reshape(3, 3)
    assert out[:, 0] == pytest.approx([5.0, 2.0, 3.0])
    assert np.allclose(out[:, 1], 0.35)
    assert np.allclose(out[:, 2], 320.0)
    assert out[:, 0].sum() == pytest.approx(10.0)


def test_split_fractions_that_overrun_are_renormalized():
    """They always sum to the feed exactly, never to a bit more."""
    splitter = StreamSplitter(n_streams=3)
    fractions = splitter.fractions([0.8, 0.6])
    assert fractions.sum() == pytest.approx(1.0)
    assert np.all(fractions >= 0.0)


def test_connection_blocks_need_at_least_two_streams():
    with pytest.raises(ValueError, match="at least two"):
        StreamMixer(n_streams=1)
    with pytest.raises(ValueError, match="at least two"):
        StreamSplitter(n_streams=1)


# ==============================================================================
# a small flowsheet
# ==============================================================================
def test_a_tank_and_valve_loop_has_no_algebraic_loop():
    """The level sets the head, the head drives the valve, the valve
    drains the tank -- and none of it has to be solved simultaneously,
    because the level is a state."""
    sys = System()
    feed = sys.add(Step(step_time=10.0, initial_value=0.0, step_value=2e-3, name="in"))
    tank = sys.add(Tank(area=1.0, height=4.0, level0=2.0, name="tank"))
    valve = sys.add(
        Valve(cv=2e-5, characteristic="linear", critical_ratio=10.0, name="drain")
    )
    opening = sys.add(Constant(0.6, name="cmd"))
    ambient = sys.add(Constant(0.0, name="atm"))

    sys.connect(feed, 0, tank, 0)
    sys.connect(valve, 0, tank, 1)
    sys.connect(opening, 0, valve, 0)
    sys.connect(tank, 2, valve, 1)  # head pressure drives the valve
    sys.connect(ambient, 0, valve, 2)
    sys.compile()

    loops = [step for step in sys.eval_plan if isinstance(step, AlgebraicGroup)]
    assert loops == [], f"unexpected algebraic loop: {loops}"

    res = run(sys, 4000.0, rtol=1e-9, atol=1e-11)
    level = channel(sys, tank, 0, res)
    assert np.all(level >= -1e-9)

    # the feed exceeds what the valve passes at the starting head, so the
    # level rises until it does not: cv f sqrt(rho g h) = Q_in
    balance = (2e-3 / (2e-5 * 0.6)) ** 2 / (tank.density * tank.gravity)
    assert balance < tank.height  # it never reaches the top
    assert level[0] < level[-1] < balance
    assert level[-1] > 0.9 * balance  # and gets most of the way there
