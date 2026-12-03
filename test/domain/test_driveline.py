"""
Driveline and powertrain.

The architectural claim is that inertia-compliance-inertia is causal by
construction, so the first thing tested is that a full driveline
compiles with no algebraic loop. The rest is conservation and closed
forms: a gear preserves power when it is ideal, two inertias on a shaft
ring at `sqrt(k / J_reduced)`, a differential splits torque equally and
averages speed.
"""

import numpy as np
import pytest

from blocksim import AlgebraicGroup, Constant, Gain, Simulator, Step, Sum, System
from blocksim.driveline import (
    Clutch,
    Differential,
    EngineMap,
    FinalDrive,
    Gear,
    RotationalInertia,
    TorqueConverter,
    TorsionalSpring,
    reflect_inertia,
)


def run(system, t_final, method="BDF", **kw):
    return Simulator(system, method=method, **kw).run(0.0, t_final)


def channel(sys, block, port, result):
    return result.y[sys.blocks_spec[block].output_index[port], :]


# ==============================================================================
# inertia
# ==============================================================================
def test_constant_torque_gives_constant_angular_acceleration():
    inertia = RotationalInertia(inertia=0.4, n_ports=1, name="J")
    sys = System()
    torque = sys.add(Constant(2.0, name="tau"))
    sys.add(inertia)
    sys.connect(torque, 0, inertia, 0)
    sys.compile()

    res = run(sys, 5.0, method="RK45", rtol=1e-11, atol=1e-13)
    assert np.allclose(channel(sys, inertia, 0, res), 2.0 / 0.4 * res.t)
    assert np.allclose(channel(sys, inertia, 1, res), 0.5 * 2.0 / 0.4 * res.t**2)


def test_damping_gives_a_terminal_speed():
    inertia = RotationalInertia(inertia=0.4, damping=0.05, n_ports=1, name="J")
    sys = System()
    torque = sys.add(Constant(2.0, name="tau"))
    sys.add(inertia)
    sys.connect(torque, 0, inertia, 0)
    sys.compile()

    tau_const = 0.4 / 0.05
    res = run(sys, 6 * tau_const, method="RK45", rtol=1e-11, atol=1e-13)
    assert channel(sys, inertia, 0, res)[-1] == pytest.approx(2.0 / 0.05, rel=1e-2)


def test_rpm_is_reported_alongside_rad_per_second():
    inertia = RotationalInertia(inertia=1.0)
    _, _, rpm = inertia.output(0.0, np.array([2 * np.pi, 0.0]))
    assert rpm == pytest.approx(60.0)


def test_inertia_must_be_positive():
    with pytest.raises(ValueError, match="inertia must be positive"):
        RotationalInertia(inertia=0.0)


# ==============================================================================
# gears
# ==============================================================================
def test_an_ideal_gear_conserves_power():
    gear = Gear(ratio=4.0, efficiency=1.0)
    torque_in, omega_out = 10.0, 25.0
    torque_out, omega_in = gear.output(0.0, np.array([torque_in, omega_out]))

    assert omega_in == pytest.approx(4.0 * omega_out)
    assert torque_out == pytest.approx(4.0 * torque_in)
    assert torque_in * omega_in == pytest.approx(torque_out * omega_out)


def test_a_lossy_gear_takes_its_cut_in_both_directions():
    gear = Gear(ratio=3.0, efficiency=0.95)
    driving = gear.output(0.0, np.array([10.0, 20.0]))[0]
    coasting = gear.output(0.0, np.array([-10.0, 20.0]))[0]

    assert driving == pytest.approx(3.0 * 10.0 * 0.95)
    # coasting the loss still subtracts, so the magnitude is larger
    assert abs(coasting) == pytest.approx(3.0 * 10.0 / 0.95)
    assert coasting < 0.0


def test_reflected_inertia_scales_with_the_square_of_the_ratio():
    """Because kinetic energy is what has to be preserved."""
    assert reflect_inertia(0.5, 4.0) == pytest.approx(8.0)
    assert reflect_inertia(0.5, -4.0) == pytest.approx(8.0)


def test_a_final_drive_is_a_gear():
    assert isinstance(FinalDrive(ratio=3.9), Gear)
    assert FinalDrive(ratio=3.9).output(0.0, np.array([1.0, 1.0]))[1] == 3.9


def test_gear_parameters_are_checked():
    with pytest.raises(ValueError, match="ratio cannot be zero"):
        Gear(ratio=0.0)
    with pytest.raises(ValueError, match="efficiency"):
        Gear(efficiency=0.0)


# ==============================================================================
# compliance
# ==============================================================================
def test_a_wound_up_shaft_carries_torque():
    spring = TorsionalSpring(stiffness=5000.0, damping=0.0)
    torque, phi = spring.output(0.0, np.array([0.02]), np.array([0.0, 0.0]))
    assert torque == pytest.approx(100.0)
    assert phi == 0.02


def test_the_shaft_damper_opposes_the_speed_difference():
    spring = TorsionalSpring(stiffness=0.0 + 1e-9, damping=12.0)
    torque, _ = spring.output(0.0, np.array([0.0]), np.array([3.0, 1.0]))
    assert torque == pytest.approx(12.0 * 2.0, rel=1e-6)


def test_two_inertias_on_a_shaft_ring_at_the_reduced_frequency():
    """The free-free torsional mode: sqrt(k / (J1 J2 / (J1 + J2)))."""
    j1, j2, k = 0.2, 0.5, 4000.0
    driving = RotationalInertia(inertia=j1, n_ports=1, omega0=1.0, name="J1")
    driven = RotationalInertia(inertia=j2, n_ports=1, name="J2")
    shaft = TorsionalSpring(stiffness=k, damping=0.0, name="shaft")

    sys = System()
    negate = sys.add(Sum(signs="-", name="neg"))
    sys.add(driving)
    sys.add(driven)
    sys.add(shaft)
    sys.connect(driving, 0, shaft, 0)
    sys.connect(driven, 0, shaft, 1)
    sys.connect(shaft, 0, negate, 0)
    sys.connect(negate, 0, driving, 0)  # the shaft resists the driving side
    sys.connect(shaft, 0, driven, 0)
    sys.compile()

    assert not [s for s in sys.eval_plan if isinstance(s, AlgebraicGroup)]

    expected = shaft.natural_frequency(j1, j2)
    assert expected == pytest.approx(np.sqrt(k / (j1 * j2 / (j1 + j2))))

    res = run(sys, 4.0, method="RK45", rtol=1e-12, atol=1e-14)
    phi = channel(sys, shaft, 1, res)
    # count the zero crossings of the wind-up to recover the frequency
    crossings = np.count_nonzero(np.diff(np.sign(phi)))
    measured = np.pi * crossings / res.t[-1]
    assert measured == pytest.approx(expected, rel=0.02)


def test_momentum_is_conserved_on_a_free_free_shaft():
    """Nothing outside acts on the pair, so J1 w1 + J2 w2 is constant."""
    j1, j2 = 0.2, 0.5
    driving = RotationalInertia(inertia=j1, n_ports=1, omega0=1.0, name="J1")
    driven = RotationalInertia(inertia=j2, n_ports=1, name="J2")
    shaft = TorsionalSpring(stiffness=4000.0, damping=2.0, name="shaft")

    sys = System()
    negate = sys.add(Sum(signs="-", name="neg"))
    sys.add(driving)
    sys.add(driven)
    sys.add(shaft)
    sys.connect(driving, 0, shaft, 0)
    sys.connect(driven, 0, shaft, 1)
    sys.connect(shaft, 0, negate, 0)
    sys.connect(negate, 0, driving, 0)
    sys.connect(shaft, 0, driven, 0)
    sys.compile()

    res = run(sys, 5.0, method="RK45", rtol=1e-12, atol=1e-14)
    momentum = j1 * channel(sys, driving, 0, res) + j2 * channel(sys, driven, 0, res)
    assert np.allclose(momentum, momentum[0], rtol=1e-9)
    # and the damper eventually brings them to a common speed
    assert channel(sys, driving, 0, res)[-1] == pytest.approx(
        channel(sys, driven, 0, res)[-1], rel=1e-3
    )


def test_shaft_stiffness_is_checked():
    with pytest.raises(ValueError, match="stiffness"):
        TorsionalSpring(stiffness=0.0)


# ==============================================================================
# differential
# ==============================================================================
def test_an_open_differential_splits_torque_equally():
    diff = Differential(ratio=3.5, efficiency=1.0, bias=1.0)
    tau_l, tau_r, omega_in, delta = diff.output(0.0, np.array([100.0, 10.0, 30.0]))

    assert tau_l == pytest.approx(tau_r)
    assert tau_l + tau_r == pytest.approx(3.5 * 100.0)
    assert omega_in == pytest.approx(3.5 * 20.0)
    assert delta == pytest.approx(20.0)


def test_a_limited_slip_differential_favours_the_slower_side():
    diff = Differential(ratio=3.5, efficiency=1.0, bias=3.0)
    tau_l, tau_r, _, _ = diff.output(0.0, np.array([100.0, 10.0, 30.0]))
    # the right side is spinning faster, so the left should take more
    assert tau_l > tau_r
    assert tau_l + tau_r == pytest.approx(3.5 * 100.0)


def test_a_differential_with_no_slip_still_splits_evenly():
    diff = Differential(bias=3.0)
    tau_l, tau_r, _, delta = diff.output(0.0, np.array([100.0, 20.0, 20.0]))
    assert delta == 0.0
    assert tau_l == pytest.approx(tau_r)


def test_torque_bias_below_one_is_refused():
    with pytest.raises(ValueError, match="bias"):
        Differential(bias=0.5)


# ==============================================================================
# clutch
# ==============================================================================
def test_a_slipping_clutch_saturates_at_its_capacity():
    clutch = Clutch(capacity=250.0, slip_tol=0.5)
    torque, slip, locked = clutch.output(0.0, np.array([1.0, 100.0, 0.0]))
    assert torque == pytest.approx(250.0, rel=1e-6)
    assert slip == 100.0
    assert locked == 0.0


def test_clutch_torque_reverses_with_the_slip():
    clutch = Clutch(capacity=250.0)
    forward = clutch.output(0.0, np.array([1.0, 50.0, 0.0]))[0]
    backward = clutch.output(0.0, np.array([1.0, -50.0, 0.0]))[0]
    assert forward == pytest.approx(-backward)


def test_a_released_clutch_carries_nothing():
    clutch = Clutch(capacity=250.0)
    assert clutch.output(0.0, np.array([0.0, 100.0, 0.0]))[0] == 0.0


def test_engagement_scales_the_capacity():
    clutch = Clutch(capacity=250.0, slip_tol=0.1)
    half = clutch.output(0.0, np.array([0.5, 100.0, 0.0]))[0]
    full = clutch.output(0.0, np.array([1.0, 100.0, 0.0]))[0]
    assert half == pytest.approx(0.5 * full)


def test_a_clutch_reports_when_it_is_effectively_locked():
    clutch = Clutch(capacity=250.0, slip_tol=1.0)
    assert clutch.output(0.0, np.array([1.0, 0.2, 0.0]))[2] == 1.0
    assert clutch.output(0.0, np.array([1.0, 5.0, 0.0]))[2] == 0.0


def test_clutch_parameters_are_checked():
    with pytest.raises(ValueError, match="capacity"):
        Clutch(capacity=0.0)


# ==============================================================================
# torque converter
# ==============================================================================
def test_a_converter_multiplies_torque_at_stall():
    converter = TorqueConverter()
    tau_p, tau_t, speed_ratio, torque_ratio = converter.output(
        0.0, np.array([200.0, 0.0])
    )
    assert speed_ratio == 0.0
    assert torque_ratio == pytest.approx(2.0)
    assert tau_t == pytest.approx(2.0 * tau_p)
    assert tau_p > 0.0


def test_the_torque_ratio_falls_to_one_at_the_coupling_point():
    converter = TorqueConverter()
    _, _, _, ratio = converter.output(0.0, np.array([200.0, 190.0]))
    assert ratio == pytest.approx(1.0, abs=1e-6)


def test_pump_torque_goes_as_the_square_of_speed():
    """At a fixed speed ratio the capacity factor is fixed, so doubling
    both speeds quadruples the torque."""
    converter = TorqueConverter()
    slow = converter.output(0.0, np.array([100.0, 40.0]))[0]
    fast = converter.output(0.0, np.array([200.0, 80.0]))[0]
    assert fast == pytest.approx(4.0 * slow, rel=1e-9)


def test_a_stopped_pump_carries_nothing():
    converter = TorqueConverter()
    assert converter.output(0.0, np.array([0.0, 0.0]))[0] == 0.0


# ==============================================================================
# engine
# ==============================================================================
def test_a_closed_throttle_gives_engine_braking():
    engine = EngineMap(friction=30.0)
    assert engine.steady_torque(0.0, 300.0) == pytest.approx(-30.0)
    assert engine.steady_torque(1.0, 300.0) > 0.0


def test_wide_open_throttle_follows_the_map():
    engine = EngineMap(wot=([100.0, 400.0], [150.0, 210.0]), friction=20.0)
    assert engine.steady_torque(1.0, 100.0) == pytest.approx(150.0)
    assert engine.steady_torque(1.0, 400.0) == pytest.approx(210.0)
    assert engine.steady_torque(0.5, 100.0) == pytest.approx(0.5 * 170.0 - 20.0)


def test_the_engine_lags_a_throttle_step():
    engine = EngineMap(wot=([50.0, 700.0], [200.0, 200.0]), friction=20.0, tau=0.2)
    sys = System()
    throttle = sys.add(Step(step_time=0.5, step_value=1.0, name="pedal"))
    speed = sys.add(Constant(300.0, name="omega"))
    sys.add(engine)
    sys.connect(throttle, 0, engine, 0)
    sys.connect(speed, 0, engine, 1)
    sys.compile()

    res = run(sys, 3.0, method="RK45", rtol=1e-10, atol=1e-12)
    torque = channel(sys, engine, 0, res)
    assert torque[0] == pytest.approx(0.0)
    assert torque[-1] == pytest.approx(200.0, rel=1e-3)
    # one time constant after the step it is 63% of the way there
    at_tau = np.interp(0.7, res.t, torque)
    assert at_tau == pytest.approx(
        (1 - np.exp(-1.0)) * 200.0 + np.exp(-1.0) * -20.0, rel=0.02
    )


# ==============================================================================
# a whole driveline
# ==============================================================================
def test_an_engine_gearbox_halfshaft_wheel_chain_has_no_algebraic_loop():
    """Inertia, gear, compliance, inertia -- the pattern the module is
    built around, on a real chain."""
    sys = System()
    throttle = sys.add(Step(step_time=0.2, step_value=0.8, name="pedal"))
    engine = sys.add(EngineMap(name="engine"))
    crank = sys.add(
        RotationalInertia(inertia=0.25, n_ports=2, omega0=90.0, name="crank")
    )
    gearbox = sys.add(Gear(ratio=3.2, efficiency=0.96, name="gearbox"))
    halfshaft = sys.add(
        TorsionalSpring(stiffness=9000.0, damping=15.0, name="halfshaft")
    )
    wheel = sys.add(
        RotationalInertia(inertia=2.5, damping=0.4, n_ports=2, name="wheel")
    )
    drag = sys.add(Gain(K=-0.02, name="drag"))
    negate = sys.add(Sum(signs="-", name="react"))

    sys.connect(throttle, 0, engine, 0)
    sys.connect(crank, 0, engine, 1)
    sys.connect(engine, 0, crank, 0)

    # the gearbox takes the shaft torque back from the halfshaft, and
    # hands the halfshaft the geared-up wheel speed
    sys.connect(halfshaft, 0, gearbox, 0)
    sys.connect(wheel, 0, gearbox, 1)
    sys.connect(gearbox, 0, negate, 0)
    sys.connect(negate, 0, crank, 1)

    sys.connect(crank, 0, halfshaft, 0)
    sys.connect(gearbox, 1, halfshaft, 1)
    sys.connect(halfshaft, 0, wheel, 0)
    sys.connect(wheel, 0, drag, 0)
    sys.connect(drag, 0, wheel, 1)
    sys.compile()

    # No loop, damper and all. This used to find one: the compiler
    # knew only that a gear "has feedthrough", so it assumed the torque
    # path and the speed path were joined and closed a cycle through a
    # transformer that closes nothing. `Gear.output_pattern()` says
    # otherwise now, and the chain plans in one pass.
    loops = [s for s in sys.eval_plan if isinstance(s, AlgebraicGroup)]
    assert loops == [], f"unexpected algebraic loop: {loops}"

    res = run(sys, 6.0, method="BDF", rtol=1e-8, atol=1e-10)
    wheel_speed = channel(sys, wheel, 0, res)
    assert wheel_speed[-1] > wheel_speed[0]  # it accelerates
    assert np.all(np.isfinite(wheel_speed))


def test_an_undamped_compliance_is_not_direct_feedthrough():
    """`k phi` is a function of the state alone."""
    assert not TorsionalSpring(stiffness=1e4, damping=0.0).has_direct_feedthrough
    assert TorsionalSpring(stiffness=1e4, damping=5.0).has_direct_feedthrough


def test_a_gear_is_a_transformer_and_says_so():
    """Torque one way, speed the other, and neither output touching the
    other input -- which is what stops a geared chain looking like a
    loop."""
    import numpy as np

    assert np.array_equal(Gear(ratio=3.0).feedthrough_pattern(), np.eye(2, dtype=bool))


def test_the_same_chain_with_an_undamped_shaft_has_no_loop_at_all():
    sys = System()
    throttle = sys.add(Step(step_time=0.2, step_value=0.8, name="pedal"))
    engine = sys.add(EngineMap(name="engine"))
    crank = sys.add(
        RotationalInertia(inertia=0.25, n_ports=2, omega0=90.0, name="crank")
    )
    gearbox = sys.add(Gear(ratio=3.2, efficiency=0.96, name="gearbox"))
    halfshaft = sys.add(TorsionalSpring(stiffness=9000.0, damping=0.0, name="hs"))
    wheel = sys.add(
        RotationalInertia(inertia=2.5, damping=0.4, n_ports=2, name="wheel")
    )
    drag = sys.add(Gain(K=-0.02, name="drag"))
    negate = sys.add(Sum(signs="-", name="react"))

    sys.connect(throttle, 0, engine, 0)
    sys.connect(crank, 0, engine, 1)
    sys.connect(engine, 0, crank, 0)
    sys.connect(halfshaft, 0, gearbox, 0)
    sys.connect(wheel, 0, gearbox, 1)
    sys.connect(gearbox, 0, negate, 0)
    sys.connect(negate, 0, crank, 1)
    sys.connect(crank, 0, halfshaft, 0)
    sys.connect(gearbox, 1, halfshaft, 1)
    sys.connect(halfshaft, 0, wheel, 0)
    sys.connect(wheel, 0, drag, 0)
    sys.connect(drag, 0, wheel, 1)
    sys.compile()

    loops = [s for s in sys.eval_plan if isinstance(s, AlgebraicGroup)]
    assert loops == [], f"unexpected algebraic loop: {loops}"
