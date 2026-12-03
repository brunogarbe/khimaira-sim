"""
Hydraulics and fluid power.

The library's claim is that a hydraulic circuit needs no solver of its
own: pressures are states, flows are outputs, and the diagram is causal
by construction. So the first thing tested is that a full circuit
compiles with no algebraic loop in it. After that, closed forms --
Hagen-Poiseuille for a line, the orifice law away from the origin,
`p V^n` for an accumulator, `beta Q / V` for a charging volume -- and
conservation laws where no closed form exists.
"""

import numpy as np
import pytest

from blocksim import AlgebraicGroup, Constant, Simulator, Step, Sum, System
from blocksim.hydraulics import (
    ATMOSPHERIC,
    Accumulator,
    Cylinder,
    DirectionalValve,
    Fluid,
    HydraulicMotor,
    Line,
    Orifice,
    Pump,
    ReliefValve,
    Volume,
    orifice_flow,
)

OIL = Fluid()
BAR = 1e5


def run(system, t_final, method="BDF", **kw):
    return Simulator(system, method=method, **kw).run(0.0, t_final)


def channel(sys, block, port, result):
    return result.y[sys.blocks_spec[block].output_index[port], :]


# ==============================================================================
# fluid
# ==============================================================================
def test_degassed_oil_has_its_nominal_bulk_modulus():
    fluid = Fluid(bulk_modulus=1.4e9, air_fraction=0.0)
    for p in (1e5, 1e7, 3e8):
        assert fluid.effective_bulk_modulus(p) == 1.4e9


def test_entrained_air_softens_the_oil_most_at_low_pressure():
    """The reason a real machine is spongy until it builds pressure."""
    fluid = Fluid(bulk_modulus=1.4e9, air_fraction=0.005)
    low = fluid.effective_bulk_modulus(2e5)
    high = fluid.effective_bulk_modulus(2e7)

    assert low < high < fluid.bulk_modulus
    assert low < 0.5 * fluid.bulk_modulus  # a half percent of air, half the stiffness
    # and it recovers towards the pure liquid as pressure rises
    assert fluid.effective_bulk_modulus(3e8) > 0.95 * fluid.bulk_modulus


def test_kinematic_viscosity_is_dynamic_over_density():
    fluid = Fluid(viscosity=0.03, density=870.0)
    assert fluid.kinematic_viscosity() == pytest.approx(0.03 / 870.0)


# ==============================================================================
# orifices
# ==============================================================================
def test_the_orifice_law_holds_away_from_the_origin():
    """Well past the transition the regularization must be invisible."""
    area, dp = 1e-6, 200.0 * BAR
    exact = 0.61 * area * np.sqrt(2.0 * dp / OIL.density)
    assert orifice_flow(dp, area, OIL, p_crit=1e5) == pytest.approx(exact, rel=1e-3)


def test_the_orifice_is_odd_and_smooth_through_zero():
    area = 1e-6
    for dp in (1e2, 1e4, 1e6, 1e8):
        assert orifice_flow(-dp, area) == pytest.approx(-orifice_flow(dp, area))
    assert orifice_flow(0.0, area) == 0.0

    # linear, not square-root, below the transition: doubling dp doubles Q
    small = orifice_flow(10.0, area, p_crit=1e5)
    assert orifice_flow(20.0, area, p_crit=1e5) == pytest.approx(2.0 * small, rel=1e-6)


def test_the_regularized_slope_at_zero_is_finite():
    """Which is the whole point: the raw square root has an infinite
    derivative there and no implicit solver survives it."""
    area, h = 1e-6, 1e-3
    slope = (orifice_flow(h, area) - orifice_flow(-h, area)) / (2 * h)
    assert np.isfinite(slope) and slope > 0.0


def test_a_shut_orifice_passes_nothing():
    assert orifice_flow(100.0 * BAR, 0.0) == 0.0
    assert orifice_flow(100.0 * BAR, -1e-6) == 0.0  # negative area clamps to shut


def test_the_orifice_block_reads_its_area_from_a_port():
    fixed = Orifice(area=2e-6, name="fixed")
    variable = Orifice(variable=True, name="variable")
    u = np.array([50.0 * BAR, 1.0 * BAR])
    assert variable.output(0.0, np.append(u, 2e-6))[0] == pytest.approx(
        fixed.output(0.0, u)[0]
    )


# ==============================================================================
# volumes
# ==============================================================================
def test_a_charging_volume_rises_at_beta_q_over_v():
    """dp/dt = beta Q / V, so a constant flow into a fixed volume is a
    straight line with a slope you can write down."""
    volume, flow = 1e-4, 1e-6
    fluid = Fluid(bulk_modulus=1.4e9, air_fraction=0.0)
    block = Volume(volume=volume, fluid=fluid, p0=ATMOSPHERIC, name="V")

    sys = System()
    source = sys.add(Constant(flow, name="Q"))
    sys.add(block)
    sys.connect(source, 0, block, 0)
    sys.compile()

    res = run(sys, 0.01, method="RK45", rtol=1e-11, atol=1e-13)
    p = channel(sys, block, 0, res)
    slope = fluid.bulk_modulus * flow / volume
    assert np.allclose(p, ATMOSPHERIC + slope * res.t, rtol=1e-8)


def test_a_volume_sums_every_port():
    block = Volume(volume=1e-4, n_ports=3, name="V")
    assert block.num_inputs == 3
    one = block.derivative(0.0, np.array([1e7]), np.array([3e-6, 0.0, 0.0]))
    split = block.derivative(0.0, np.array([1e7]), np.array([1e-6, 1e-6, 1e-6]))
    assert one[0] == pytest.approx(split[0])


def test_a_moving_wall_compresses_the_oil():
    """A variable volume whose wall closes in raises the pressure even
    with no flow: dp/dt = -beta/V dV/dt."""
    block = Volume(volume=1e-4, variable=True, name="V")
    fluid = block.fluid
    dvdt = -1e-6
    dp = block.derivative(0.0, np.array([1e7]), np.array([0.0, 1e-4, dvdt]))
    assert dp[0] == pytest.approx(-fluid.bulk_modulus / 1e-4 * dvdt)


def test_a_volume_must_have_a_volume():
    with pytest.raises(ValueError, match="volume must be positive"):
        Volume(volume=0.0)


# ==============================================================================
# lines
# ==============================================================================
def test_a_line_obeys_hagen_poiseuille():
    length, diameter = 2.0, 0.008
    line = Line(length=length, diameter=diameter, fluid=OIL, name="L")
    expected = 128.0 * OIL.viscosity * length / (np.pi * diameter**4)
    assert line.resistance == pytest.approx(expected)

    dp = 3.0 * BAR
    assert line.output(0.0, None, np.array([dp, 0.0]))[0] == pytest.approx(
        dp / expected
    )


def test_a_line_with_inertia_ramps_its_flow():
    """I dQ/dt = dp - R Q: the flow starts at zero and approaches the
    resistive value with time constant I/R."""
    line = Line(length=5.0, diameter=0.02, inertia=True, name="L")
    assert line.num_states == 1

    sys = System()
    upstream = sys.add(Constant(2.0 * BAR, name="pa"))
    downstream = sys.add(Constant(0.0, name="pb"))
    sys.add(line)
    sys.connect(upstream, 0, line, 0)
    sys.connect(downstream, 0, line, 1)
    sys.compile()

    tau = line.inertance / line.resistance
    res = run(sys, 5 * tau, method="RK45", rtol=1e-11, atol=1e-13)
    q = channel(sys, line, 0, res)
    steady = 2.0 * BAR / line.resistance
    assert np.allclose(q, steady * (1.0 - np.exp(-res.t / tau)), rtol=1e-6)


def test_line_geometry_is_checked():
    with pytest.raises(ValueError, match="positive"):
        Line(length=0.0)
    with pytest.raises(ValueError, match="positive"):
        Line(diameter=-0.01)


# ==============================================================================
# accumulator
# ==============================================================================
def test_an_accumulator_follows_its_gas_law():
    gas, precharge, n = 1e-3, 50.0 * BAR, 1.4
    block = Accumulator(gas_volume=gas, precharge=precharge, polytropic=n)

    assert block.pressure(0.0) == pytest.approx(precharge)
    for stored in (1e-4, 5e-4, 9e-4):
        remaining = gas - stored
        assert block.pressure(stored) == pytest.approx(
            precharge * (gas / remaining) ** n
        )
        # p V^n is the invariant
        assert block.pressure(stored) * remaining**n == pytest.approx(
            precharge * gas**n
        )


def test_an_accumulator_charges_and_holds():
    block = Accumulator(gas_volume=1e-3, precharge=50.0 * BAR, v0=0.0, name="acc")
    sys = System()
    source = sys.add(Constant(1e-5, name="Q"))
    sys.add(block)
    sys.connect(source, 0, block, 0)
    sys.compile()

    res = run(sys, 0.05, method="RK45", rtol=1e-10, atol=1e-12)
    stored = channel(sys, block, 1, res)
    pressure = channel(sys, block, 0, res)
    assert stored[-1] == pytest.approx(1e-5 * 0.05, rel=1e-6)
    assert pressure[-1] > pressure[0] > 0.0


def test_an_accumulator_cannot_be_emptied_past_its_precharge():
    block = Accumulator(gas_volume=1e-3, precharge=50.0 * BAR, v0=0.0)
    # asked to discharge from empty, it does not go negative
    assert block.derivative(0.0, np.array([0.0]), np.array([-1e-5]))[0] == 0.0
    # but it will still accept flow
    assert block.derivative(0.0, np.array([0.0]), np.array([1e-5]))[0] == 1e-5


def test_accumulator_parameters_are_checked():
    with pytest.raises(ValueError, match="must be positive"):
        Accumulator(gas_volume=0.0)
    with pytest.raises(ValueError, match="must be positive"):
        Accumulator(precharge=-1.0)


# ==============================================================================
# valves
# ==============================================================================
def test_a_relief_valve_is_shut_below_its_cracking_pressure():
    valve = ReliefValve(cracking=200.0 * BAR, span=10.0 * BAR, area=2e-5)
    shut = valve.output(0.0, np.array([150.0 * BAR, 0.0]))
    assert shut[1] == 0.0
    assert shut[0] == 0.0


def test_a_relief_valve_opens_across_its_span():
    valve = ReliefValve(cracking=200.0 * BAR, span=10.0 * BAR, area=2e-5)
    half = valve.output(0.0, np.array([205.0 * BAR, 0.0]))
    full = valve.output(0.0, np.array([220.0 * BAR, 0.0]))
    assert half[1] == pytest.approx(0.5)
    assert full[1] == pytest.approx(1.0)
    assert 0.0 < half[0] < full[0]


def test_a_relief_valve_holds_the_pressure_it_is_set_to():
    """A pump into a dead volume with a relief valve: the pressure
    settles just past cracking, not at the pump's stall."""
    fluid = Fluid(air_fraction=0.0)
    node = Volume(volume=1e-4, fluid=fluid, p0=ATMOSPHERIC, n_ports=2, name="node")
    valve = ReliefValve(cracking=150.0 * BAR, span=5.0 * BAR, area=2e-5, name="relief")

    sys = System()
    supply = sys.add(Constant(1e-4, name="Q"))  # 6 L/min
    tank = sys.add(Constant(ATMOSPHERIC, name="tank"))
    negate = sys.add(Sum(signs="-", name="neg"))
    sys.add(node)
    sys.add(valve)
    sys.connect(supply, 0, node, 0)
    sys.connect(negate, 0, node, 1)  # relief flow leaves the node
    sys.connect(node, 0, valve, 0)
    sys.connect(tank, 0, valve, 1)
    sys.connect(valve, 0, negate, 0)
    sys.compile()

    assert not [s for s in sys.eval_plan if isinstance(s, AlgebraicGroup)]

    res = run(sys, 0.5, method="BDF", rtol=1e-8, atol=1e-10)
    pressure = channel(sys, node, 0, res)[-1]
    assert 150.0 * BAR < pressure < 160.0 * BAR


def test_a_relief_valve_needs_a_finite_span():
    with pytest.raises(ValueError, match="span must be positive"):
        ReliefValve(span=0.0)


def test_a_spool_valve_meters_p_to_a_one_way_and_p_to_b_the_other():
    valve = DirectionalValve(area=2e-5, deadband=0.0, name="spool")
    pressures = [300.0 * BAR, ATMOSPHERIC, 100.0 * BAR, 100.0 * BAR]

    forward = valve.output(0.0, np.array([1.0, *pressures]))
    assert forward[0] > 0.0 and forward[1] > 0.0  # P->A and B->T
    assert forward[2] == 0.0 and forward[3] == 0.0

    reverse = valve.output(0.0, np.array([-1.0, *pressures]))
    assert reverse[0] == 0.0 and reverse[1] == 0.0
    assert reverse[2] > 0.0 and reverse[3] > 0.0


def test_a_spool_valve_is_shut_inside_its_deadband():
    valve = DirectionalValve(area=2e-5, deadband=0.2)
    pressures = [300.0 * BAR, ATMOSPHERIC, 100.0 * BAR, 100.0 * BAR]
    assert np.allclose(valve.output(0.0, np.array([0.15, *pressures])), 0.0)
    assert valve.output(0.0, np.array([0.25, *pressures]))[0] > 0.0

    # and it reaches full area at full travel despite the deadband
    assert valve.opening(1.0)[0] == pytest.approx(1.0)
    assert valve.opening(0.6)[0] == pytest.approx((0.6 - 0.2) / 0.8)


def test_spool_deadband_is_checked():
    with pytest.raises(ValueError, match="deadband"):
        DirectionalValve(deadband=1.0)


# ==============================================================================
# pumps and motors
# ==============================================================================
def test_pump_flow_is_displacement_times_speed_less_leakage():
    pump = Pump(
        displacement=2e-6, leakage=1e-12, mechanical_efficiency=1.0, friction=0.0
    )
    omega, dp = 150.0, 200.0 * BAR
    flow, torque, eta_v, eta_m = pump.output(
        0.0, np.array([omega, ATMOSPHERIC, ATMOSPHERIC + dp])
    )
    assert flow == pytest.approx(2e-6 * omega - 1e-12 * dp)
    assert torque == pytest.approx(2e-6 * dp)
    assert eta_v == pytest.approx(flow / (2e-6 * omega))
    assert eta_m == pytest.approx(1.0)


def test_an_ideal_pump_conserves_power():
    """Shaft power in equals hydraulic power out when nothing leaks and
    nothing rubs."""
    pump = Pump(displacement=3e-6, leakage=0.0, mechanical_efficiency=1.0, friction=0.0)
    omega, dp = 200.0, 150.0 * BAR
    flow, torque, _, _ = pump.output(
        0.0, np.array([omega, ATMOSPHERIC, ATMOSPHERIC + dp])
    )
    assert torque * omega == pytest.approx(flow * dp)


def test_volumetric_efficiency_falls_with_pressure():
    pump = Pump(displacement=2e-6, leakage=5e-12)
    at_low = pump.output(0.0, np.array([150.0, ATMOSPHERIC, ATMOSPHERIC + 50 * BAR]))
    at_high = pump.output(0.0, np.array([150.0, ATMOSPHERIC, ATMOSPHERIC + 300 * BAR]))
    assert at_high[2] < at_low[2] < 1.0


def test_a_variable_pump_destrokes():
    pump = Pump(displacement=2e-6, leakage=0.0, variable=True)
    full = pump.output(0.0, np.array([150.0, ATMOSPHERIC, ATMOSPHERIC, 1.0]))
    half = pump.output(0.0, np.array([150.0, ATMOSPHERIC, ATMOSPHERIC, 0.5]))
    over = pump.output(0.0, np.array([150.0, ATMOSPHERIC, ATMOSPHERIC, 3.0]))
    assert half[0] == pytest.approx(0.5 * full[0])
    assert over[0] == pytest.approx(full[0])  # the fraction clamps at 1


def test_a_motor_turns_pressure_into_torque():
    motor = HydraulicMotor(
        displacement=4e-6, leakage=0.0, mechanical_efficiency=1.0, friction=0.0
    )
    dp, omega = 180.0 * BAR, 120.0
    flow, torque = motor.output(0.0, np.array([ATMOSPHERIC + dp, ATMOSPHERIC, omega]))
    assert torque == pytest.approx(4e-6 * dp)
    assert flow == pytest.approx(4e-6 * omega)
    assert torque * omega == pytest.approx(flow * dp)  # ideal, so lossless


def test_motor_losses_go_the_other_way_from_a_pump():
    """Leakage adds to the flow a motor needs; friction subtracts from
    the torque it gives."""
    ideal = HydraulicMotor(
        displacement=4e-6, leakage=0.0, friction=0.0, mechanical_efficiency=1.0
    )
    lossy = HydraulicMotor(
        displacement=4e-6, leakage=1e-11, friction=1e-3, mechanical_efficiency=0.9
    )
    u = np.array([ATMOSPHERIC + 200.0 * BAR, ATMOSPHERIC, 120.0])
    assert lossy.output(0.0, u)[0] > ideal.output(0.0, u)[0]
    assert lossy.output(0.0, u)[1] < ideal.output(0.0, u)[1]


def test_pump_parameters_are_checked():
    with pytest.raises(ValueError, match="displacement"):
        Pump(displacement=0.0)
    with pytest.raises(ValueError, match="mechanical efficiency"):
        Pump(mechanical_efficiency=1.5)


# ==============================================================================
# cylinder
# ==============================================================================
def test_the_rod_makes_the_cylinder_asymmetric():
    cylinder = Cylinder(bore=0.05, rod=0.025)
    assert cylinder.area_a == pytest.approx(np.pi * 0.05**2 / 4)
    assert cylinder.area_b == pytest.approx(np.pi * 0.05**2 / 4 - np.pi * 0.025**2 / 4)
    assert cylinder.area_b < cylinder.area_a


def test_the_rod_must_fit_in_the_bore():
    with pytest.raises(ValueError, match="rod"):
        Cylinder(bore=0.02, rod=0.03)


def test_chamber_volumes_track_the_piston():
    cylinder = Cylinder(bore=0.05, rod=0.025, stroke=0.4, dead_volume=1e-5)
    at_start = cylinder.volumes(0.0)
    at_end = cylinder.volumes(0.4)
    assert at_start[0] == pytest.approx(1e-5)
    assert at_end[1] == pytest.approx(1e-5)
    assert at_end[0] == pytest.approx(1e-5 + cylinder.area_a * 0.4)


def test_a_loaded_cylinder_balances_pressure_against_force():
    """Held still against a load, the piston force must equal it."""
    cylinder = Cylinder(bore=0.05, rod=0.025, mass=100.0, coulomb=0.0, viscous=0.0)
    load = 5000.0
    p_a = (load + cylinder.area_b * ATMOSPHERIC) / cylinder.area_a
    x = np.array([p_a, ATMOSPHERIC, 0.25, 0.0])
    assert cylinder.piston_force(x) == pytest.approx(load, rel=1e-9)
    assert cylinder.net_force(x, load) == pytest.approx(0.0, abs=1e-6)


def test_the_cylinder_has_no_direct_feedthrough():
    """Its outputs are functions of the state alone, which is what stops
    a valve metering on its chamber pressures from closing a loop."""
    assert not Cylinder().has_direct_feedthrough


def _driven_cylinder(cylinder, flow_a, flow_b, load=0.0):
    sys = System()
    drive = sys.add(Constant([flow_a, flow_b, load], name="drive"))
    sys.add(cylinder)
    for port in range(3):
        sys.connect(drive, port, cylinder, port)
    return sys.compile()


def test_the_piston_stops_at_the_end_of_its_travel():
    """Extended against its end cap through a valve, it stops there.

    Driven through orifices rather than by a commanded flow, which is
    both the real configuration and the well-posed one: a cylinder is a
    very lightly damped hydraulic spring, and what damps it in a machine
    is the metering across the valve, not the seals.
    """
    cylinder = Cylinder(
        bore=0.04, rod=0.02, stroke=0.15, mass=40.0, dead_volume=2e-5, name="cyl"
    )
    sys = System()
    supply = sys.add(Constant(150.0 * BAR, name="supply"))
    tank = sys.add(Constant(ATMOSPHERIC, name="tank"))
    spool = sys.add(Constant(1.0, name="spool"))
    valve = sys.add(DirectionalValve(area=1.5e-5, deadband=0.0, name="valve"))
    load = sys.add(Constant(0.0, name="load"))
    negate = sys.add(Sum(signs="-", name="neg"))
    sys.add(cylinder)

    sys.connect(spool, 0, valve, 0)
    sys.connect(supply, 0, valve, 1)
    sys.connect(tank, 0, valve, 2)
    sys.connect(cylinder, 0, valve, 3)
    sys.connect(cylinder, 1, valve, 4)

    sys.connect(valve, 0, cylinder, 0)  # Q_PA fills chamber A
    sys.connect(valve, 1, negate, 0)  # Q_BT drains chamber B
    sys.connect(negate, 0, cylinder, 1)
    sys.connect(load, 0, cylinder, 2)
    sys.compile()

    assert not [step for step in sys.eval_plan if isinstance(step, AlgebraicGroup)]

    res = run(sys, 2.0, method="BDF", rtol=1e-7, atol=1e-9)
    position = channel(sys, cylinder, 2, res)
    assert position[0] == pytest.approx(0.075)  # mid-stroke by default
    assert position.max() < 0.15 + 2e-3  # the stop holds it
    assert position[-1] == pytest.approx(0.15, abs=2e-3)


def test_a_dead_ended_chamber_resists_the_piston():
    """With B blocked, the trapped oil has to be compressed before the
    piston can move at all -- so it travels a fraction of what an open
    return line allows, and B goes to a pressure the machine would not
    survive. Hydraulic lock."""
    ratio = (
        Cylinder(bore=0.05, rod=0.025).area_b / Cylinder(bore=0.05, rod=0.025).area_a
    )

    open_cyl = Cylinder(bore=0.05, rod=0.025, stroke=0.2, mass=50.0, coulomb=0.0)
    open_sys = _driven_cylinder(open_cyl, 2e-4, -2e-4 * ratio)
    open_res = run(open_sys, 0.4, method="BDF", rtol=1e-7, atol=1e-9)
    open_travel = np.ptp(channel(open_sys, open_cyl, 2, open_res))

    locked = Cylinder(bore=0.05, rod=0.025, stroke=0.2, mass=50.0, coulomb=0.0)
    locked_sys = _driven_cylinder(locked, 2e-4, 0.0)
    locked_res = run(locked_sys, 0.4, method="BDF", rtol=1e-7, atol=1e-9)
    locked_travel = np.ptp(channel(locked_sys, locked, 2, locked_res))
    p_b = channel(locked_sys, locked, 1, locked_res)

    assert locked_travel < 0.6 * open_travel
    assert p_b[-1] > 500.0 * BAR


def test_a_starved_chamber_cavitates_instead_of_going_negative():
    """Drained with nothing feeding it, chamber B stops at the vapour
    pressure -- it does not go to a negative absolute pressure and hand
    the piston an unbounded force."""
    cylinder = Cylinder(
        bore=0.05, rod=0.025, stroke=0.2, mass=50.0, coulomb=0.0, p_min=1e3
    )
    sys = _driven_cylinder(cylinder, 0.0, -1e-4)

    res = run(sys, 0.3, method="BDF", rtol=1e-7, atol=1e-9)
    p_b = channel(sys, cylinder, 1, res)
    assert p_b.min() >= 1e3 - 1e-6
    assert p_b[-1] == pytest.approx(1e3, rel=1e-3)


def test_friction_always_opposes_motion():
    cylinder = Cylinder(viscous=1e3, coulomb=200.0)
    for velocity in (0.01, 0.5, 2.0):
        assert cylinder.friction_force(velocity) > 0.0
        assert cylinder.friction_force(-velocity) == pytest.approx(
            -cylinder.friction_force(velocity)
        )
    assert cylinder.friction_force(0.0) == 0.0


def test_moving_the_piston_pressurizes_one_chamber_and_relieves_the_other():
    """No flow in, but the piston moving: A empties and B fills."""
    cylinder = Cylinder(bore=0.05, rod=0.025, stroke=0.4)
    x = np.array([1e7, 1e7, 0.2, 0.1])  # extending at 0.1 m/s
    dx = cylinder.derivative(0.0, x, np.array([0.0, 0.0, 0.0]))
    assert dx[0] < 0.0  # chamber A is growing, so its pressure falls
    assert dx[1] > 0.0  # chamber B is shrinking


# ==============================================================================
# a whole circuit
# ==============================================================================
def test_a_pump_valve_cylinder_circuit_has_no_algebraic_loop():
    """The architectural claim, checked on a real circuit: pressures are
    states and flows are outputs, so nothing has to be solved
    simultaneously."""
    fluid = Fluid(air_fraction=0.002)
    sys = System()

    speed = sys.add(Constant(150.0, name="rpm"))
    tank = sys.add(Constant(ATMOSPHERIC, name="tank"))
    spool = sys.add(Step(step_time=0.1, initial_value=0.0, step_value=1.0, name="cmd"))

    pump = sys.add(Pump(displacement=8e-6, name="pump"))
    supply = sys.add(
        Volume(volume=2e-4, fluid=fluid, p0=ATMOSPHERIC, n_ports=2, name="supply")
    )
    valve = sys.add(DirectionalValve(area=3e-5, deadband=0.05, name="valve"))
    cylinder = sys.add(
        Cylinder(bore=0.06, rod=0.03, stroke=0.3, mass=200.0, name="cyl")
    )
    load = sys.add(Constant(2000.0, name="load"))
    drain = sys.add(Sum(signs="-", name="drain"))

    sys.connect(speed, 0, pump, 0)
    sys.connect(tank, 0, pump, 1)
    sys.connect(supply, 0, pump, 2)

    sys.connect(pump, 0, supply, 0)
    sys.connect(drain, 0, supply, 1)

    sys.connect(spool, 0, valve, 0)
    sys.connect(supply, 0, valve, 1)
    sys.connect(tank, 0, valve, 2)
    sys.connect(cylinder, 0, valve, 3)
    sys.connect(cylinder, 1, valve, 4)

    sys.connect(valve, 0, drain, 0)  # what the valve takes leaves the supply
    sys.connect(valve, 0, cylinder, 0)  # Q_PA into chamber A
    sys.connect(valve, 1, cylinder, 1)  # Q_BT out of chamber B (sign per port)
    sys.connect(load, 0, cylinder, 2)
    sys.compile()

    loops = [s for s in sys.eval_plan if isinstance(s, AlgebraicGroup)]
    assert loops == [], f"unexpected algebraic loop: {loops}"


def test_the_pump_builds_pressure_into_a_closed_volume():
    """Deadheaded, the supply pressure climbs until the relief opens."""
    fluid = Fluid(air_fraction=0.0)
    sys = System()
    speed = sys.add(Constant(150.0, name="omega"))
    tank = sys.add(Constant(ATMOSPHERIC, name="tank"))
    pump = sys.add(Pump(displacement=4e-6, leakage=2e-12, name="pump"))
    supply = sys.add(
        Volume(volume=5e-4, fluid=fluid, p0=ATMOSPHERIC, n_ports=2, name="supply")
    )
    relief = sys.add(
        ReliefValve(cracking=180.0 * BAR, span=8.0 * BAR, area=3e-5, name="relief")
    )
    drain = sys.add(Sum(signs="-", name="drain"))

    sys.connect(speed, 0, pump, 0)
    sys.connect(tank, 0, pump, 1)
    sys.connect(supply, 0, pump, 2)
    sys.connect(pump, 0, supply, 0)
    sys.connect(drain, 0, supply, 1)
    sys.connect(supply, 0, relief, 0)
    sys.connect(tank, 0, relief, 1)
    sys.connect(relief, 0, drain, 0)
    sys.compile()

    res = run(sys, 1.0, method="BDF", rtol=1e-8, atol=1e-10)
    pressure = channel(sys, supply, 0, res)
    assert pressure[0] == pytest.approx(ATMOSPHERIC)
    assert 180.0 * BAR < pressure[-1] < 190.0 * BAR
    assert np.all(np.diff(pressure) >= -1.0)  # monotone rise to the setting
