"""
Power systems: the network, the machines on it, and their controls.

Two things are hard to get right in this field and easy to get wrong
convincingly, so both are tested directly rather than through their
consequences.

The first is the **rotation** between the synchronous reference frame and
each rotor's own dq frame. A sign error there gives a model that runs,
swings, and describes a machine that does not exist. The check is
`initialise()`: a power flow is solved, a machine is started from it, and
every derivative in the diagram has to be zero. Nothing but the right
transformation produces that.

The second is the **power flow** itself. Newton on a network converges to
something whether or not the Jacobian is right, so the tests here compare
against a solution constructed backwards -- pick the voltages, compute
the injections they imply, then ask the solver to recover the voltages --
which needs no second implementation to be trusted.
"""

import cmath
import math

import numpy as np
import pytest

from blocksim import AlgebraicGroup, Constant, Simulator, System
from blocksim.power import (
    PQ,
    PV,
    SLACK,
    Exciter,
    Governor,
    Grid,
    Network,
    PowerFlowError,
    SynchronousMachine,
    ZIPLoad,
    power_flow,
    to_dq,
    to_network,
)


# ==============================================================================
# the rotation between the frames
# ==============================================================================
def test_the_two_frames_are_inverses():
    for delta in (0.0, 0.3, 1.9, -2.4, 7.0):
        d, q = to_dq(0.87, -0.31, delta)
        assert to_network(d, q, delta) == pytest.approx((0.87, -0.31), abs=1e-15)


def test_the_rotation_preserves_power_and_magnitude():
    """It is a rotation, so it had better be one: the same power crosses
    the terminals whichever frame it is measured in."""
    v_re, v_im, i_re, i_im = 0.9, 0.4, 0.6, -0.2
    for delta in (0.0, 0.7, -1.3):
        v_d, v_q = to_dq(v_re, v_im, delta)
        i_d, i_q = to_dq(i_re, i_im, delta)
        assert v_d * i_d + v_q * i_q == pytest.approx(v_re * i_re + v_im * i_im)
        assert math.hypot(v_d, v_q) == pytest.approx(math.hypot(v_re, v_im))


def test_a_quarter_turn_swaps_the_axes():
    """delta = 0 puts the q axis on the real axis, which is the choice
    the whole module is written around."""
    assert to_dq(1.0, 0.0, 0.0) == pytest.approx((0.0, 1.0))
    assert to_dq(0.0, 1.0, 0.0) == pytest.approx((-1.0, 0.0))


# ==============================================================================
# building a network
# ==============================================================================
def two_bus(r=0.01, x=0.10, b=0.02, p=0.80, q=0.30, v=1.03):
    grid = Grid(base_mva=100.0, frequency=60.0)
    grid.bus("slack", kind=SLACK, v=v)
    grid.bus("load", kind=PQ)
    grid.line("slack", "load", r=r, x=x, b=b)
    grid.load("load", p=p, q=q)
    return grid


def test_a_line_stamps_a_pi_section():
    grid = Grid()
    grid.line("a", "b", r=0.0, x=0.25, b=0.04)
    y = grid.ybus()
    series = 1.0 / 0.25j
    assert y[0, 1] == pytest.approx(-series)
    assert y[1, 0] == pytest.approx(-series)
    assert y[0, 0] == pytest.approx(series + 0.02j)


def test_a_transformer_ratio_scales_the_two_ends_differently():
    """The off-nominal pi equivalent: `1/a^2` on the tap side, `1` on the
    other, and `1/a` between -- which is what makes a tap change move
    voltage instead of just adding impedance."""
    grid = Grid()
    grid.transformer("a", "b", r=0.0, x=0.10, tap=1.05)
    y = grid.ybus()
    series = 1.0 / 0.10j
    assert y[0, 0] == pytest.approx(series / 1.05**2)
    assert y[1, 1] == pytest.approx(series)
    assert y[0, 1] == pytest.approx(-series / 1.05)


def test_a_phase_shifter_makes_the_matrix_unsymmetric():
    """Which is the point of one. A symmetric stamp cannot move real
    power around a loop, and moving real power around a loop is the only
    reason a phase shifter is ever installed."""
    grid = Grid()
    grid.transformer("a", "b", x=0.10, shift=15.0)
    y = grid.ybus()
    ratio = cmath.rect(1.0, math.radians(15.0))
    series = 1.0 / 0.10j

    assert not np.allclose(y, y.T)
    assert y[0, 1] == pytest.approx(-series / np.conj(ratio))
    assert y[1, 0] == pytest.approx(-series / ratio)
    assert abs(y[0, 1]) == pytest.approx(abs(y[1, 0]))


def test_a_branch_with_no_impedance_is_refused():
    with pytest.raises(ValueError, match="no impedance"):
        Grid().line("a", "b")
    with pytest.raises(ValueError, match="no impedance"):
        Grid().transformer("a", "b")


def test_a_bus_is_created_by_being_mentioned():
    grid = Grid()
    grid.line("a", "b", x=0.1)
    assert grid.names == ["a", "b"]
    assert grid.kind["a"] == PQ


def test_a_generator_with_a_voltage_becomes_a_pv_bus():
    grid = Grid()
    grid.bus("a", kind=SLACK)
    grid.generator("b", p=0.4, v=1.01)
    assert grid.kind["b"] == PV
    grid.generator("a", p=0.1, v=1.0)
    assert grid.kind["a"] == SLACK  # the slack stays the slack


# ==============================================================================
# power flow
# ==============================================================================
def test_a_power_flow_recovers_voltages_it_was_built_from():
    """Constructed backwards, so there is nothing to compare against but
    arithmetic: choose the voltages, compute the injections they imply,
    then ask Newton to find the voltages again."""
    grid = Grid()
    grid.bus("s", kind=SLACK, v=1.04)
    grid.bus("a", kind=PQ)
    grid.bus("c", kind=PQ)
    grid.line("s", "a", r=0.02, x=0.12, b=0.03)
    grid.line("a", "c", r=0.01, x=0.08, b=0.02)
    grid.line("s", "c", r=0.03, x=0.15, b=0.02)

    wanted = np.array([1.04, 0.97 * np.exp(-0.07j), 0.955 * np.exp(-0.11j)])
    injections = wanted * np.conj(grid.ybus() @ wanted)
    for i, name in enumerate(grid.names[1:], start=1):
        grid.generator(name, p=injections[i].real, q=injections[i].imag)

    result = power_flow(grid)
    assert np.allclose(result.voltage, wanted, rtol=1e-11)
    assert result.iterations <= 6


def test_the_converged_solution_satisfies_the_bus_equations():
    grid = two_bus()
    result = power_flow(grid)
    power = result.voltage * np.conj(grid.ybus() @ result.voltage)
    assert power[1].real == pytest.approx(-0.80, abs=1e-12)
    assert power[1].imag == pytest.approx(-0.30, abs=1e-12)


def test_the_slack_picks_up_the_losses():
    """Everything injected has to arrive somewhere or be lost in a line,
    and the loss is positive because a resistance cannot generate."""
    result = power_flow(two_bus())
    assert result.p[0] == pytest.approx(0.80 + result.losses)
    assert result.losses > 0.0


def test_a_lossless_network_loses_nothing():
    result = power_flow(two_bus(r=0.0, b=0.0))
    assert result.losses == pytest.approx(0.0, abs=1e-12)


def test_a_pv_bus_holds_its_voltage_and_its_real_power():
    grid = Grid()
    grid.bus("s", kind=SLACK, v=1.0)
    grid.bus("g", kind=PV, v=1.02)
    grid.line("s", "g", r=0.02, x=0.12, b=0.03)
    grid.line("g", "load", r=0.01, x=0.08, b=0.02)
    grid.generator("g", p=0.5, v=1.02)
    grid.load("load", p=1.2, q=0.4)
    grid.line("s", "load", r=0.03, x=0.15, b=0.02)

    result = power_flow(grid)
    assert abs(result.voltage[1]) == pytest.approx(1.02, abs=1e-12)
    assert result.p[1] == pytest.approx(0.5, abs=1e-12)
    assert result.at("g")[0] == result.voltage[1]


def test_a_heavier_load_pulls_the_voltage_down():
    light = power_flow(two_bus(p=0.2, q=0.1))
    heavy = power_flow(two_bus(p=1.2, q=0.5))
    assert abs(heavy.voltage[1]) < abs(light.voltage[1])
    assert heavy.losses > light.losses


def test_a_flow_that_cannot_converge_says_so():
    """Far past the nose of the PV curve there is no solution at all, and
    Newton wandering for thirty iterations is not an answer."""
    with pytest.raises(PowerFlowError, match="did not converge"):
        power_flow(two_bus(p=40.0, q=20.0))


def test_stalling_short_of_tolerance_is_named_as_scaling():
    """Newton stopping at 1e-9 is not a network with no solution -- it is
    a network whose residual cannot be computed any smaller. The message
    has to say which, because the fix is completely different: an
    infeasible case needs less load, a badly scaled one needs a look at
    the branch that is orders of magnitude off the others."""
    grid = Grid()
    grid.bus("source", kind=SLACK, v=1.0)
    grid.bus("mid", kind=PQ)
    grid.bus("load", kind=PQ)
    grid.line("source", "mid", r=0.0, x=1e-8, b=0.0)  # a nearly ideal source
    grid.line("mid", "load", r=0.0, x=0.2, b=0.0)
    grid.generator("load", p=0.5, v=1.0)

    with pytest.raises(PowerFlowError, match="scaling problem"):
        power_flow(grid)

    # and it is genuinely converged by any engineering standard, so a
    # tolerance that admits it must succeed
    result = power_flow(grid, tolerance=1e-6)
    assert result.mismatch < 1e-6


def test_two_slack_buses_are_refused():
    grid = two_bus()
    grid.bus("load", kind=SLACK)
    with pytest.raises(PowerFlowError, match="exactly one slack"):
        power_flow(grid)


def test_the_summary_names_every_bus():
    text = power_flow(two_bus()).summary()
    assert "slack" in text and "load" in text


# ==============================================================================
# the network as a block
# ==============================================================================
def test_the_network_block_solves_the_bus_equations():
    grid = two_bus()
    grid.shunt("load", g=0.8, b=-0.3)
    network = Network(grid)
    injection = np.array([0.4, 0.1, -0.2, 0.05])
    voltage = network.output(0.0, injection)
    complex_v = voltage[0::2] + 1j * voltage[1::2]
    complex_i = injection[0::2] + 1j * injection[1::2]
    assert np.allclose(grid.ybus() @ complex_v, complex_i)


def test_a_network_with_no_path_to_ground_is_refused():
    """Nothing determines the voltage of an island that has no
    admittance to ground: every solution is a solution plus a constant."""
    grid = Grid()
    grid.line("a", "b", r=0.0, x=0.1, b=0.0)
    with pytest.raises(PowerFlowError, match="singular"):
        Network(grid)


def test_the_network_names_its_ports_by_bus():
    grid = two_bus()
    grid.shunt("load", g=1.0)
    network = Network(grid)
    assert network.ports_of("load") == (2, 3)
    assert network.outputs[2].name == "V_re_load"


# ==============================================================================
# a machine, started where the power flow left off
# ==============================================================================
def machine_on_a_load(order=6, h=6.0, damping=0.0):
    """A generator feeding a load through one line, initialised from the
    power flow so that nothing in the diagram is moving at t = 0.

    The load is converted to a constant impedance at its solved voltage,
    which is what keeps the network linear and reproduces the power-flow
    point exactly -- the standard preparation for a stability run.
    """
    grid = two_bus()
    flow = power_flow(grid)

    magnitude = abs(flow.voltage[1])
    grid.shunt("load", g=0.80 / magnitude**2, b=-0.30 / magnitude**2)
    machine = SynchronousMachine(order=order, h=h, d=damping, name="G")
    grid.machine("slack", ra=machine.ra, x=machine.norton_reactance)

    terminal, delivered = flow.at("slack")
    field, mechanical = machine.initialise(terminal, delivered)

    system = System()
    network = system.add(Network(grid, name="net"))
    system.add(machine)
    efd = system.add(Constant(field, name="Efd"))
    p_mech = system.add(Constant(mechanical, name="Pm"))
    re, im = network.ports_of("slack")
    system.connect(network, re, machine, 0)
    system.connect(network, im, machine, 1)
    system.connect(machine, 0, network, re)
    system.connect(machine, 1, network, im)
    system.connect(efd, 0, machine, 2)
    system.connect(p_mech, 0, machine, 3)
    system.compile()
    return system, machine, flow, field, mechanical


@pytest.mark.parametrize("order", [2, 4, 6])
def test_a_machine_started_from_a_power_flow_does_not_move(order):
    """The load-bearing test of the whole module. Every derivative has to
    be zero, which pins the frame rotation, the stator relation, the
    rotor equations and the network interface all at once -- get any one
    of them wrong and this is the test that says so."""
    system, _, _, _, _ = machine_on_a_load(order=order)
    rates = system.derivative(0.0, system.initial())
    assert np.max(np.abs(rates)) < 1e-12


@pytest.mark.parametrize("order", [2, 4, 6])
def test_the_machine_reproduces_the_power_flow_it_started_from(order):
    system, machine, flow, _, mechanical = machine_on_a_load(order=order)
    outputs = system.output(0.0, system.initial())
    index = system.blocks_spec[machine].output_index
    terminal, delivered = flow.at("slack")
    assert outputs[index[5]] == pytest.approx(abs(terminal), rel=1e-12)
    assert outputs[index[4]] == pytest.approx(delivered.real, rel=1e-10)
    assert outputs[index[4]] == pytest.approx(mechanical, rel=1e-12)


def test_a_round_rotor_machine_is_not_in_an_algebraic_loop():
    """Which is what folding the Norton admittance into the bus matrix
    buys, and the reason a hundred-machine network is one LU solve."""
    system, machine, _, _, _ = machine_on_a_load(order=6)
    assert not machine.salient
    assert [s for s in system.eval_plan if isinstance(s, AlgebraicGroup)] == []


def test_a_salient_machine_is_in_one_and_says_so():
    """Order 4 has transient saliency -- X'q is not X'd -- so the stator
    really is simultaneous with the network. The block declares it rather
    than approximating its way out."""
    system, machine, _, _, _ = machine_on_a_load(order=4)
    assert machine.salient
    loops = [s for s in system.eval_plan if isinstance(s, AlgebraicGroup)]
    assert len(loops) == 1
    assert {data.model.name for data in loops[0].blocks} == {"G", "net"}


def test_the_two_field_models_share_a_rotor_angle():
    """Orders 4 and 6 place the rotor the same way, against `Xq`, so they
    sit at the same angle. Order 2 does not and must not: its angle is
    the angle of the constant voltage behind `X'd`, which is the only
    thing the classical model means by a rotor angle. Same machine, same
    operating point, two different conventions for saying where it is."""
    angles = {}
    for order in (2, 4, 6):
        system, machine, _, _, _ = machine_on_a_load(order=order)
        angles[order] = system.initial()[system.blocks_spec[machine].state_index[0]]
    assert angles[6] == pytest.approx(angles[4], rel=1e-12)
    assert angles[2] < angles[4]


def test_a_machine_cannot_be_started_from_a_dead_bus():
    with pytest.raises(ValueError, match="zero voltage"):
        SynchronousMachine().initialise(0.0, 0.5)


def test_an_order_that_is_not_a_model_is_refused():
    with pytest.raises(ValueError, match="order must be"):
        SynchronousMachine(order=3)


def test_machine_parameters_are_referred_to_the_system_base():
    """A 50 MVA machine on a 100 MVA system has twice the per-unit
    reactance and half the per-unit inertia constant."""
    own = SynchronousMachine(h=4.0, xdp=0.3, mva=100.0, base_mva=100.0)
    referred = SynchronousMachine(h=4.0, xdp=0.3, mva=50.0, base_mva=100.0)
    assert referred.xdp == pytest.approx(2.0 * own.xdp)
    assert referred.h == pytest.approx(0.5 * own.h)


# ==============================================================================
# swinging
# ==============================================================================
def machine_and_infinite_bus(x_line=0.20, h=5.0, damping=0.0, p=0.5, stiff=1e-4):
    """One classical machine against an infinite bus.

    An infinite bus is an ideal source behind a vanishing impedance, and
    a network built out of current injections has no ideal sources -- so
    it goes in as its Norton equivalent: `1/(j*stiff)` folded into the
    bus, `1/(j*stiff)` amps injected into it. Thevenin and Norton are the
    same circuit exactly, not nearly, which matters here: the power flow
    is run on the version with the source impedance drawn as a branch,
    and the dynamics on the version with it folded in, and the two have
    to agree to the last bit or the machine starts a little way off its
    equilibrium and drifts.
    """
    ideal = Grid(base_mva=100.0, frequency=60.0)
    ideal.bus("source", kind=SLACK, v=1.0)
    ideal.bus("inf", kind=PQ)
    ideal.bus("gen", kind=PQ)
    ideal.line("source", "inf", r=0.0, x=stiff, b=0.0)
    ideal.line("gen", "inf", r=0.0, x=x_line, b=0.0)
    ideal.generator("gen", p=p, v=1.0)
    flow = power_flow(ideal)

    grid = Grid(base_mva=100.0, frequency=60.0)
    grid.bus("inf", kind=PQ)
    grid.bus("gen", kind=PQ)
    grid.line("gen", "inf", r=0.0, x=x_line, b=0.0)
    machine = SynchronousMachine(order=2, h=h, d=damping, xdp=0.30, ra=0.0, name="G")
    grid.machine("gen", ra=0.0, x=machine.norton_reactance)
    grid.machine("inf", ra=0.0, x=stiff)

    terminal, delivered = flow.at("gen")
    field, mechanical = machine.initialise(terminal, delivered)

    system = System()
    network = system.add(Network(grid, name="net"))
    system.add(machine)
    efd = system.add(Constant(field, name="Efd"))
    p_mech = system.add(Constant(mechanical, name="Pm"))
    source = system.add(Constant([0.0, -1.0 / stiff], name="inf"))

    re, im = network.ports_of("gen")
    system.connect(network, re, machine, 0)
    system.connect(network, im, machine, 1)
    system.connect(machine, 0, network, re)
    system.connect(machine, 1, network, im)
    system.connect(efd, 0, machine, 2)
    system.connect(p_mech, 0, machine, 3)
    inf_re, inf_im = network.ports_of("inf")
    system.connect(source, 0, network, inf_re)
    system.connect(source, 1, network, inf_im)
    system.compile()
    return system, machine, mechanical, x_line + machine.xdp + stiff


def jacobian_of(system, x0, step=1e-7):
    n = x0.size
    matrix = np.zeros((n, n))
    for i in range(n):
        up, down = x0.copy(), x0.copy()
        up[i] += step
        down[i] -= step
        matrix[:, i] = (system.derivative(0.0, up) - system.derivative(0.0, down)) / (
            2.0 * step
        )
    return matrix


def test_the_swing_frequency_is_the_textbook_one():
    """`f = sqrt(w_s Ks / 2H) / 2pi` with `Ks = E' V cos(delta) / X`, the
    formula every stability course opens with. If the rotor equation, the
    stator and the network agree, this comes out; if any of them is
    scaled wrongly, it does not."""
    system, machine, _, reactance = machine_and_infinite_bus(h=5.0)
    x0 = system.initial()
    eigenvalues = np.linalg.eigvals(jacobian_of(system, x0))

    internal = math.hypot(*machine.e_const)
    synchronising = internal * 1.0 * math.cos(x0[0]) / reactance
    expected = math.sqrt(2.0 * math.pi * 60.0 * synchronising / (2.0 * machine.h))

    assert np.max(np.abs(eigenvalues.real)) < 1e-6  # undamped
    assert np.max(np.abs(eigenvalues.imag)) == pytest.approx(expected, rel=2e-3)


def test_more_inertia_swings_more_slowly():
    frequencies = []
    for h in (3.0, 12.0):
        system, _, _, _ = machine_and_infinite_bus(h=h)
        eigenvalues = np.linalg.eigvals(jacobian_of(system, system.initial()))
        frequencies.append(np.max(np.abs(eigenvalues.imag)))
    assert frequencies[1] == pytest.approx(frequencies[0] / 2.0, rel=0.02)


def test_damping_moves_the_poles_off_the_axis():
    undamped, _, _, _ = machine_and_infinite_bus(damping=0.0)
    damped, _, _, _ = machine_and_infinite_bus(damping=4.0)
    assert np.max(np.linalg.eigvals(jacobian_of(undamped, undamped.initial())).real) > (
        -1e-6
    )
    assert np.max(np.linalg.eigvals(jacobian_of(damped, damped.initial())).real) < -0.1


def test_a_machine_left_alone_stays_where_it_was_put():
    """Integrated, not just differentiated: a run from an initialised
    state must be a straight line."""
    system, machine, _, _ = machine_and_infinite_bus(damping=2.0)
    result = Simulator(system, method="BDF", rtol=1e-10, atol=1e-12).run(0.0, 5.0)
    angle = result.y[system.blocks_spec[machine].output_index[3], :]
    assert np.max(np.abs(angle - angle[0])) < 1e-8


def test_more_mechanical_power_pushes_the_rotor_forward():
    """And it settles where the electrical power matches again, which for
    a lossless tie is `Pe = E'V sin(delta)/X`."""
    system, machine, mechanical, reactance = machine_and_infinite_bus(damping=8.0)
    for block in system.blocks:
        if block.name == "Pm":
            block.value = np.array([mechanical + 0.10])

    result = Simulator(system, method="BDF", rtol=1e-10, atol=1e-12).run(0.0, 30.0)
    index = system.blocks_spec[machine].output_index
    settled = result.y[index[3], -1]
    assert settled > system.initial()[0]

    internal = math.hypot(*machine.e_const)
    assert internal * math.sin(settled) / reactance == pytest.approx(
        mechanical + 0.10, rel=1e-4
    )
    assert result.y[index[2], -1] == pytest.approx(1.0, abs=1e-6)  # back in step


# ==============================================================================
# excitation
# ==============================================================================
def test_an_initialised_exciter_holds_its_field():
    exciter = Exciter()
    reference = exciter.initialise(field=1.8, terminal=1.03)
    rates = exciter.derivative(0.0, exciter.x0, [1.03, reference, 0.0])
    # Ka/Ta is 10^4 here, so round-off in the state arrives amplified
    assert np.max(np.abs(rates)) < 1e-10
    assert exciter.output(0.0, exciter.x0)[0] == pytest.approx(1.8)


def test_the_rate_feedback_vanishes_at_rest():
    """It is a washout, so a steady field must not bias the regulator --
    otherwise every operating point would sit at a different voltage from
    the one asked for."""
    exciter = Exciter(kf=0.5, tf=0.8)
    reference = exciter.initialise(field=2.4, terminal=1.0)
    assert reference == pytest.approx(1.0 + 2.4 / exciter.ka)


def test_raising_the_reference_raises_the_field():
    exciter = Exciter()
    reference = exciter.initialise(field=1.8, terminal=1.03)
    rates = exciter.derivative(0.0, exciter.x0, [1.03, reference + 0.02, 0.0])
    assert rates[1] > 0.0  # the regulator drives up


def test_the_ceiling_does_not_wind_up():
    """Pinned at the limit, the state stops. It must come off the limit
    the instant the error changes sign, not after unwinding."""
    exciter = Exciter(vr_max=4.0)
    # the regulator sees the *measured* voltage, which is a state -- the
    # terminal input reaches it only through Tr, so it is the state that
    # has to move for this to be testing anything
    low, high = np.array([0.95, 4.0, 3.9, 0.117]), np.array([1.20, 4.0, 3.9, 0.117])

    assert exciter.derivative(0.0, low, [0.95, 1.05, 0.0])[1] == 0.0
    assert exciter.derivative(0.0, high, [1.20, 1.05, 0.0])[1] < 0.0


def test_saturation_costs_the_exciter_field():
    """With `Se > 0` the same regulator output holds less field, which is
    what an exciter's own iron losses do."""
    plain, saturating = Exciter(), Exciter(saturation=(0.05, 0.5))
    plain.initialise(field=2.0, terminal=1.0)
    saturating.initialise(field=2.0, terminal=1.0)
    assert saturating.x0[1] > plain.x0[1]


def test_an_exciter_that_cannot_reach_the_point_says_so():
    with pytest.raises(ValueError, match="outside the limits"):
        Exciter(vr_max=1.0).initialise(field=5.0, terminal=1.0)


def test_a_zero_time_constant_is_refused():
    for bad in ({"ta": 0.0}, {"te": 0.0}, {"tf": 0.0}, {"tr": 0.0}):
        with pytest.raises(ValueError, match="must be positive"):
            Exciter(**bad)


def test_an_exciter_breaks_loops():
    """Efd is a state, so an exciter can never be part of one."""
    assert not Exciter().has_direct_feedthrough


# ==============================================================================
# governing
# ==============================================================================
def test_an_initialised_governor_holds_its_power():
    governor = Governor()
    reference = governor.initialise(0.8)
    assert governor.output(0.0, governor.x0, [1.0, reference])[0] == pytest.approx(0.8)
    assert (
        np.max(np.abs(governor.derivative(0.0, governor.x0, [1.0, reference]))) == 0.0
    )


def test_droop_sets_how_much_power_a_speed_error_buys():
    """5 % droop means a 5 % speed drop opens the valve by one per unit:
    that number is why two machines share a load change instead of
    fighting over it."""
    governor = Governor(r=0.05)
    reference = governor.initialise(0.5)
    rate = governor.derivative(0.0, governor.x0, [1.0 - 0.05, reference])
    settled = governor.x0[0] + rate[0] * governor.t1
    assert settled == pytest.approx(1.5)


def test_a_slow_machine_calls_for_more_power():
    governor = Governor()
    reference = governor.initialise(0.5)
    assert governor.derivative(0.0, governor.x0, [0.99, reference])[0] > 0.0
    assert governor.derivative(0.0, governor.x0, [1.01, reference])[0] < 0.0


def test_the_valve_does_not_wind_past_wide_open():
    governor = Governor(v_max=1.0)
    wide_open = np.array([1.0, 0.7])
    assert governor.derivative(0.0, wide_open, [0.9, 1.0])[0] == 0.0
    assert governor.derivative(0.0, wide_open, [1.1, 1.0])[0] < 0.0


def test_the_reheater_delays_most_of_the_power():
    """`T2 < T3` is a lag, not a lead. The valve moves and the steam
    chest gives `T2/T3` of the answer at once; the reheater brings the
    rest over `T3`, which is why a steam unit cannot arrest a frequency
    excursion on its own and why its response is quoted in tens of
    seconds. Getting this the wrong way round would make a governor look
    like it overshoots, which no reheat unit does.
    """
    governor = Governor(t1=0.1, t2=3.0, t3=10.0)
    reference = governor.initialise(0.5)
    system = System()
    block = system.add(governor)
    speed = system.add(Constant(1.0 - 0.01, name="w"))
    demand = system.add(Constant(reference, name="Pref"))
    system.connect(speed, 0, block, 0)
    system.connect(demand, 0, block, 1)
    system.compile()

    result = Simulator(system, rtol=1e-10, atol=1e-12).run(0.0, 300.0)
    power = result.y[system.blocks_spec[block].output_index[0], :]
    settled = 0.5 + 0.01 / governor.r

    assert np.all(np.diff(power) > -1e-9)  # monotone: no overshoot at all
    assert power[-1] == pytest.approx(settled, rel=1e-5)

    # and against the closed form of the two states, which is the whole
    # model written out: T2/T3 of the step arrives with the valve, the
    # rest through the reheater's own time constant
    step, t1, t3 = settled - 0.5, governor.t1, governor.t3
    share = governor.t2 / governor.t3

    def analytic(time):
        valve = step * (1.0 - math.exp(-time / t1))
        reheat = (
            (1.0 - share)
            * step
            * (
                1.0
                - (t3 * math.exp(-time / t3) - t1 * math.exp(-time / t1)) / (t3 - t1)
            )
        )
        return 0.5 + reheat + share * valve

    for when in (0.5, 1.0, 5.0, 20.0, 60.0):
        index = int(np.argmin(np.abs(result.t - when)))
        assert power[index] == pytest.approx(analytic(result.t[index]), rel=1e-6)


def test_a_governor_without_turbine_damping_breaks_loops():
    assert not Governor(dt=0.0).has_direct_feedthrough
    assert Governor(dt=2.0).has_direct_feedthrough


def test_zero_droop_is_refused():
    with pytest.raises(ValueError, match="droop must be positive"):
        Governor(r=0.0)


def test_a_valve_position_outside_its_travel_is_refused():
    with pytest.raises(ValueError, match="outside"):
        Governor(v_max=0.9).initialise(1.2)


# ==============================================================================
# loads
# ==============================================================================
def test_a_constant_power_load_draws_the_same_at_any_voltage():
    load = ZIPLoad(p=1.0, q=0.5)
    assert load.demand(1.0) == pytest.approx((1.0, 0.5))
    assert load.demand(0.8) == pytest.approx((1.0, 0.5))


def test_a_constant_impedance_load_falls_with_the_square():
    load = ZIPLoad(p=1.0, q=0.5, zip_p=(1.0, 0.0, 0.0))
    assert load.demand(0.5) == pytest.approx((0.25, 0.125))


def test_a_constant_current_load_falls_linearly():
    load = ZIPLoad(p=1.0, zip_p=(0.0, 1.0, 0.0))
    assert load.demand(0.5)[0] == pytest.approx(0.5)


def test_the_three_fractions_mix():
    load = ZIPLoad(p=1.0, zip_p=(0.5, 0.2, 0.3))
    assert load.demand(0.9)[0] == pytest.approx(0.5 * 0.81 + 0.2 * 0.9 + 0.3)


def test_the_injection_is_the_conjugate_current_and_negative():
    """A load takes power out, so its injection is negative -- and the
    reactive sign has to survive the conjugate, which is the easiest sign
    in the field to lose."""
    load = ZIPLoad(p=1.0, q=0.5)
    injection = load.output(0.0, [1.0, 0.0])
    assert injection[0] == pytest.approx(-1.0)
    assert injection[1] == pytest.approx(0.5)

    current = -(injection[0] + 1j * injection[1])
    assert (1.0 + 0j) * np.conj(current) == pytest.approx(1.0 + 0.5j)


def test_fractions_that_do_not_sum_to_one_are_refused():
    with pytest.raises(ValueError, match="must sum to one"):
        ZIPLoad(p=1.0, zip_p=(0.5, 0.2, 0.5))
    with pytest.raises(ValueError, match="three fractions"):
        ZIPLoad(p=1.0, zip_p=(0.5, 0.5))


def test_a_dead_bus_draws_nothing_rather_than_dividing_by_zero():
    assert np.array_equal(ZIPLoad(p=1.0).output(0.0, [0.0, 0.0]), np.zeros(2))
