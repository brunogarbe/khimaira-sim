"""Tests for blocksim.vehicle: the Fiala tire, wheel dynamics, the planar
chassis, the longitudinal driver and the steer profiles -- then the whole
car checked against closed-form bicycle-model handling theory."""

import numpy as np
import pytest

from blocksim import Simulator
from blocksim.core import AlgebraicGroup
from blocksim.vehicle import (
    GRAVITY,
    FialaTire,
    VehicleBody4Wheel,
    four_wheel_vehicle,
    LongitudinalDriver,
    SteeringManeuver,
    VehicleBody3DOF,
    Wheel,
    fiala_lateral,
    fiala_longitudinal,
    rear_wheel_drive_vehicle,
)

FZ = 4000.0
MU = 0.9
C_ALPHA = 6.0e4
C_KAPPA = 8.0e4


# ==============================================================================
# Fiala tire: pure slip
# ==============================================================================
def test_lateral_recovers_the_cornering_stiffness():
    """The slope at the origin must be exactly -C_alpha.

    Expanding the cubic gives Fy = -C_alpha tan(a) (1 - z + z^2/3) with
    z = C_alpha tan(a) / (3 mu Fz), so the relative error away from the
    origin is z to leading order -- asserted here as well, because getting
    that shape right is what makes the tire nonlinear in the way a tire is.
    """
    h = 1e-7
    slope = (fiala_lateral(h, FZ, MU, C_ALPHA) - fiala_lateral(-h, FZ, MU, C_ALPHA)) / (
        2 * h
    )
    assert slope == pytest.approx(-C_ALPHA, rel=1e-5)

    for alpha in (1e-6, 1e-5, 1e-4, 1e-3):
        z = C_ALPHA * np.tan(alpha) / (3.0 * MU * FZ)
        error = abs(fiala_lateral(alpha, FZ, MU, C_ALPHA) + C_ALPHA * alpha) / (
            C_ALPHA * alpha
        )
        assert error == pytest.approx(z, rel=5e-3)


def test_lateral_saturates_at_the_friction_limit():
    alpha_c = np.arctan(3.0 * MU * FZ / C_ALPHA)
    for alpha in (alpha_c, alpha_c + 0.1, 0.8):
        assert fiala_lateral(alpha, FZ, MU, C_ALPHA) == pytest.approx(-MU * FZ)
    # and never exceeds it anywhere
    grid = np.linspace(-1.0, 1.0, 501)
    assert np.max(np.abs([fiala_lateral(a, FZ, MU, C_ALPHA) for a in grid])) <= MU * FZ


def test_lateral_is_continuous_at_the_critical_angle():
    alpha_c = np.arctan(3.0 * MU * FZ / C_ALPHA)
    below = fiala_lateral(alpha_c - 1e-9, FZ, MU, C_ALPHA)
    above = fiala_lateral(alpha_c + 1e-9, FZ, MU, C_ALPHA)
    assert below == pytest.approx(above, abs=1e-6)


def test_longitudinal_is_linear_then_saturating():
    kappa_c = MU * FZ / (2.0 * C_KAPPA)
    assert fiala_longitudinal(0.5 * kappa_c, FZ, MU, C_KAPPA) == pytest.approx(
        C_KAPPA * 0.5 * kappa_c
    )
    # both branches give exactly half the friction limit at the crossover
    assert fiala_longitudinal(kappa_c, FZ, MU, C_KAPPA) == pytest.approx(MU * FZ / 2)
    assert fiala_longitudinal(kappa_c + 1e-9, FZ, MU, C_KAPPA) == pytest.approx(
        MU * FZ / 2, abs=1e-4
    )
    # and it approaches, without exceeding, mu Fz
    assert fiala_longitudinal(50.0, FZ, MU, C_KAPPA) < MU * FZ
    assert fiala_longitudinal(50.0, FZ, MU, C_KAPPA) == pytest.approx(MU * FZ, rel=1e-2)


def test_both_curves_are_odd_and_vanish_at_zero_load():
    assert fiala_lateral(0.1, FZ, MU, C_ALPHA) == -fiala_lateral(-0.1, FZ, MU, C_ALPHA)
    assert fiala_longitudinal(0.1, FZ, MU, C_KAPPA) == -fiala_longitudinal(
        -0.1, FZ, MU, C_KAPPA
    )
    assert fiala_lateral(0.1, 0.0, MU, C_ALPHA) == 0.0
    assert fiala_longitudinal(0.1, -1.0, MU, C_KAPPA) == 0.0


# ==============================================================================
# FialaTire block: slip kinematics and combined slip
# ==============================================================================
def test_free_rolling_wheel_has_no_slip():
    tire = FialaTire(Re=0.31)
    vx = 20.0
    kappa, alpha = tire.slip(omega=vx / 0.31, vx=vx, vy_axle=0.0)
    assert kappa == pytest.approx(0.0, abs=1e-12)
    assert alpha == pytest.approx(0.0, abs=1e-12)


def test_locked_wheel_slips_at_minus_one():
    tire = FialaTire(Re=0.31)
    kappa, _ = tire.slip(omega=0.0, vx=20.0, vy_axle=0.0)
    assert kappa == pytest.approx(-1.0)


def test_steer_angle_sets_the_slip_angle():
    """Rolling straight with the wheel turned, the slip angle is -delta."""
    tire = FialaTire(steered=True)
    _, alpha = tire.slip(omega=64.5, vx=20.0, vy_axle=0.0, delta=0.05)
    assert alpha == pytest.approx(-0.05, abs=1e-9)


def test_slip_is_regularised_at_standstill():
    tire = FialaTire(v_low=1.0)
    kappa, alpha = tire.slip(omega=0.0, vx=0.0, vy_axle=0.0)
    assert np.isfinite(kappa) and np.isfinite(alpha)
    assert kappa == 0.0


def test_combined_slip_stays_inside_the_friction_circle():
    tire = FialaTire(C_kappa=C_KAPPA, C_alpha=C_ALPHA, mu=MU)
    limit = MU * FZ
    for kappa in np.linspace(-0.5, 0.5, 21):
        for alpha in np.linspace(-0.4, 0.4, 21):
            Fx, Fy = tire.forces(kappa, alpha, FZ)
            assert np.hypot(Fx, Fy) <= limit * (1 + 1e-9), (kappa, alpha)


def test_pure_slip_is_untouched_below_the_circle():
    """Friction-circle limiting must not alter forces that already fit."""
    tire = FialaTire(C_kappa=C_KAPPA, C_alpha=C_ALPHA, mu=MU)
    Fx, Fy = tire.forces(0.005, 0.005, FZ)
    assert Fx == pytest.approx(fiala_longitudinal(0.005, FZ, MU, C_KAPPA))
    assert Fy == pytest.approx(fiala_lateral(0.005, FZ, MU, C_ALPHA))


def test_aligning_moment_opposes_the_slip_angle():
    tire = FialaTire(C_alpha=C_ALPHA, mu=MU)
    out = tire.output(0.0, [64.5, 20.0, 1.0, FZ])  # positive vy -> positive alpha
    Fy, Mz, alpha = out[FialaTire.FY], out[FialaTire.MZ], out[FialaTire.ALPHA]
    assert alpha > 0 and Fy < 0
    assert Mz > 0, "the aligning moment should steer the wheel back"


def test_unloaded_tire_makes_no_force():
    tire = FialaTire()
    out = tire.output(0.0, [50.0, 20.0, 2.0, 0.0])
    assert out[FialaTire.FX] == 0.0 and out[FialaTire.FY] == 0.0


def test_tire_parameter_validation():
    with pytest.raises(ValueError, match="stiffness"):
        FialaTire(C_alpha=-1.0)
    with pytest.raises(ValueError, match="mu"):
        FialaTire(mu=0.0)


# ==============================================================================
# Wheel
# ==============================================================================
def test_wheel_has_no_direct_feedthrough():
    """The design invariant: the tire force must not reach the outputs."""
    assert Wheel().has_direct_feedthrough is False


def test_drive_torque_accelerates_the_wheel():
    wheel = Wheel(J=1.2, Re=0.31)
    dw = wheel.derivative(0.0, np.array([0.0]), [120.0, 0.0, 0.0])
    assert dw[0] == pytest.approx(100.0)


def test_tire_force_decelerates_the_wheel():
    wheel = Wheel(J=1.2, Re=0.31)
    dw = wheel.derivative(0.0, np.array([50.0]), [0.0, 0.0, 1000.0])
    assert dw[0] == pytest.approx(-1000.0 * 0.31 / 1.2)


def test_brake_torque_always_opposes_rotation():
    wheel = Wheel(J=1.2, omega_eps=1.0)
    forward = wheel.derivative(0.0, np.array([50.0]), [0.0, 600.0, 0.0])[0]
    backward = wheel.derivative(0.0, np.array([-50.0]), [0.0, 600.0, 0.0])[0]
    assert forward < 0 and backward > 0
    assert forward == pytest.approx(-backward)


def test_wheel_outputs_speed_in_both_units():
    wheel = Wheel(Re=0.31)
    out = wheel.output(0.0, np.array([100.0]))
    assert out[Wheel.OMEGA] == 100.0
    assert out[Wheel.V_WHEEL] == pytest.approx(31.0)


def test_wheel_validation():
    with pytest.raises(ValueError, match="inertia"):
        Wheel(J=0.0)


# ==============================================================================
# VehicleBody3DOF
# ==============================================================================
def test_body_has_no_direct_feedthrough():
    """The invariant that keeps the whole diagram loop-free."""
    assert VehicleBody3DOF().has_direct_feedthrough is False


def test_static_axle_loads_carry_the_whole_weight():
    body = VehicleBody3DOF(mass=1500.0, a=1.2, b=1.5)
    total = body.static_load_front + body.static_load_rear
    assert total == pytest.approx(1500.0 * GRAVITY)
    # the axle nearer the CG carries more
    assert body.static_load_front > body.static_load_rear


def test_load_transfers_forward_under_braking():
    body = VehicleBody3DOF(mass=1500.0, h_cg=0.55, a=1.2, b=1.5)
    x = np.zeros(8)
    x[0] = 20.0
    x[6] = -8.0  # decelerating hard
    out = body.output(0.0, x)
    assert out[VehicleBody3DOF.FZ_F] > body.static_load_front
    assert out[VehicleBody3DOF.FZ_R] < body.static_load_rear
    # weight is conserved by the transfer
    assert out[VehicleBody3DOF.FZ_F] + out[VehicleBody3DOF.FZ_R] == pytest.approx(
        1500.0 * GRAVITY
    )


def test_normal_load_never_goes_negative():
    body = VehicleBody3DOF()
    x = np.zeros(8)
    x[6] = -1e3  # absurd deceleration
    out = body.output(0.0, x)
    assert out[VehicleBody3DOF.FZ_R] == 0.0


def test_axle_lateral_velocities_follow_the_yaw_rate():
    body = VehicleBody3DOF(a=1.2, b=1.5)
    x = np.zeros(8)
    x[1], x[2] = 0.5, 0.3  # vy, r
    out = body.output(0.0, x)
    assert out[VehicleBody3DOF.VY_F] == pytest.approx(0.5 + 1.2 * 0.3)
    assert out[VehicleBody3DOF.VY_R] == pytest.approx(0.5 - 1.5 * 0.3)


def test_resistance_opposes_motion_and_vanishes_at_rest():
    body = VehicleBody3DOF()
    assert body._resistance(20.0) > 0.0
    assert body._resistance(-20.0) < 0.0
    assert body._resistance(0.0) == pytest.approx(0.0)


def test_understeer_gradient_matches_gillespie():
    body = VehicleBody3DOF(mass=1500.0, a=1.2, b=1.5)
    K = body.understeer_gradient(6.0e4, 1.0e5)
    expected = body.static_load_front / 6.0e4 - body.static_load_rear / 1.0e5
    assert K == pytest.approx(expected)
    assert K > 0, "a soft front axle understeers"
    assert body.understeer_gradient(1.0e5, 6.0e4) < 0, "a soft rear axle oversteers"


def test_neutral_steer_car_follows_ackermann():
    """With K = 0 the yaw gain collapses to the kinematic v/L."""
    body = VehicleBody3DOF(mass=1500.0, a=1.35, b=1.35)
    C = 8.0e4
    assert body.understeer_gradient(C, C) == pytest.approx(0.0)
    assert body.yaw_rate_gain(20.0, C, C) == pytest.approx(20.0 / body.L)


def test_body_validation():
    with pytest.raises(ValueError, match="mass"):
        VehicleBody3DOF(mass=0.0)
    with pytest.raises(ValueError, match="axle distances"):
        VehicleBody3DOF(a=-1.0)
    with pytest.raises(ValueError, match="tau_load"):
        VehicleBody3DOF(tau_load=0.0)
    with pytest.raises(ValueError, match="x0"):
        VehicleBody3DOF(x0=[1.0, 2.0])


# ==============================================================================
# LongitudinalDriver
# ==============================================================================
def test_driver_uses_one_pedal_at_a_time():
    driver = LongitudinalDriver()
    for x, u in ((np.array([2.0]), [30.0, 20.0]), (np.array([-2.0]), [10.0, 20.0])):
        throttle, brake = driver.output(0.0, x, u)
        assert throttle == 0.0 or brake == 0.0


def test_driver_asks_for_throttle_when_slow_and_brake_when_fast():
    driver = LongitudinalDriver(Kp=0.5)
    assert driver.output(0.0, np.zeros(1), [25.0, 20.0])[driver.THROTTLE] > 0
    assert driver.output(0.0, np.zeros(1), [15.0, 20.0])[driver.BRAKE] > 0


def test_driver_integrator_stops_winding_up_when_saturated():
    driver = LongitudinalDriver(Kp=0.5, Ki=0.2)
    # far too slow: the throttle is pegged, so the integral must hold
    assert driver.derivative(0.0, np.array([100.0]), [60.0, 20.0])[0] == 0.0
    # but it still integrates when the pedal has room
    assert driver.derivative(0.0, np.zeros(1), [20.5, 20.0])[0] == pytest.approx(0.5)


def test_driver_deadband_silences_small_errors():
    driver = LongitudinalDriver(deadband=0.5)
    throttle, brake = driver.output(0.0, np.zeros(1), [20.2, 20.0])
    assert throttle == 0.0 and brake == 0.0


# ==============================================================================
# SteeringManeuver
# ==============================================================================
def test_step_profile():
    steer = SteeringManeuver(profile="step", amplitude=0.05, t_start=1.0)
    assert steer.output(0.5)[0] == 0.0
    assert steer.output(1.5)[0] == pytest.approx(0.05)


def test_ramp_profile_grows_at_the_configured_rate():
    steer = SteeringManeuver(profile="ramp", ramp_rate=0.01, t_start=1.0)
    assert steer.output(0.5)[0] == 0.0
    assert steer.output(3.0)[0] == pytest.approx(0.02)


def test_double_lane_change_goes_out_and_comes_back():
    steer = SteeringManeuver(
        profile="double_lane_change",
        amplitude=0.06,
        frequency=0.5,
        t_start=1.0,
        gap=0.5,
    )
    period = 2.0
    trace = np.array([steer.output(t)[0] for t in np.linspace(0.0, 7.0, 2000)])
    assert trace.max() == pytest.approx(0.06, rel=1e-2), "first lobe positive"
    assert trace.min() == pytest.approx(-0.06, rel=1e-2), "second lobe negative"
    assert steer.output(1.0 + period + 0.25)[0] == 0.0, "straight through the gap"
    assert steer.output(20.0)[0] == 0.0, "and finished afterwards"
    # the net steer integral is ~0: the car ends up parallel to where it started
    assert abs(np.trapezoid(trace, np.linspace(0.0, 7.0, 2000))) < 1e-3


def test_sine_dwell_holds_the_second_peak():
    steer = SteeringManeuver(
        profile="sine_dwell", amplitude=0.1, frequency=0.7, dwell=0.5, t_start=0.0
    )
    hold_start = 0.75 / 0.7
    for t in (hold_start + 0.05, hold_start + 0.25, hold_start + 0.45):
        assert steer.output(t)[0] == pytest.approx(-0.1)
    assert steer.output(0.25 / 0.7)[0] == pytest.approx(0.1, rel=1e-6)


def test_swept_sine_frequency_increases():
    steer = SteeringManeuver(
        profile="swept_sine",
        amplitude=0.05,
        f_start=0.5,
        f_end=4.0,
        duration=10.0,
        t_start=0.0,
    )
    t = np.linspace(0.0, 10.0, 20001)
    trace = np.array([steer.output(ti)[0] for ti in t])
    crossings = t[:-1][(trace[:-1] < 0) & (trace[1:] >= 0)]
    gaps = np.diff(crossings)
    assert np.all(np.diff(gaps) < 1e-6), "the period must shorten monotonically"
    # the sweep should arrive at f_end by the time it runs out
    assert 1.0 / gaps[-1] == pytest.approx(4.0, rel=0.1)
    # and every gap lies between the two endpoint periods
    assert np.all(gaps <= 1.0 / 0.5) and np.all(gaps >= 1.0 / 4.0 * 0.9)


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match="unknown profile"):
        SteeringManeuver(profile="drift")


# ==============================================================================
# the assembled vehicle, against bicycle-model theory
# ==============================================================================
def build(speed=20.0, steer=None, v_ref=None, C_f=8.0e4, C_r=8.0e4, mu=MU):
    car = rear_wheel_drive_vehicle(
        speed=speed,
        tire_front=FialaTire(C_alpha=C_f, mu=mu, steered=True, name="tire_front"),
        tire_rear=FialaTire(C_alpha=C_r, mu=mu, steered=False, name="tire_rear"),
        steering=steer,
    )
    if v_ref is not None:
        car.speed_reference.value = np.atleast_1d(np.asarray([v_ref], dtype=float))
    car.system.compile()
    return car


def test_the_assembled_vehicle_has_no_algebraic_loop():
    """The whole point of the wheel/tire and body/tire split."""
    car = build()
    loops = [s for s in car.system.eval_plan if isinstance(s, AlgebraicGroup)]
    assert loops == [], f"unexpected algebraic loop: {loops}"


def test_the_driver_holds_the_trim_speed():
    car = build(speed=20.0)
    res = Simulator(car.system).run(0.0, 10.0, dt_max=0.01)
    vx = np.asarray(res[car.body])[VehicleBody3DOF.VX]
    assert vx[-1] == pytest.approx(20.0, abs=0.05)


def steady_state(car, t_end=8.0):
    """Mean of the last second: the steady-state response to a step steer."""
    res = Simulator(car.system).run(0.0, t_end, dt_max=0.01)
    tail = res.t > t_end - 1.0
    out = np.asarray(res[car.body])
    return {
        "ay": out[VehicleBody3DOF.AY][tail].mean(),
        "r": out[VehicleBody3DOF.R][tail].mean(),
        "vx": out[VehicleBody3DOF.VX][tail].mean(),
    }


@pytest.mark.parametrize("C_f, C_r", [(8.0e4, 8.0e4), (6.0e4, 1.0e5), (1.0e5, 6.0e4)])
def test_yaw_rate_gain_matches_the_bicycle_model(C_f, C_r):
    """r/delta in the linear region is the classic v / (L + K v^2/g)."""
    delta, speed = 0.002, 20.0
    car = build(
        speed=speed,
        C_f=C_f,
        C_r=C_r,
        steer=SteeringManeuver(profile="step", amplitude=delta, t_start=1.0),
    )
    measured = steady_state(car)["r"] / delta
    predicted = car.body.yaw_rate_gain(speed, C_f, C_r)
    assert measured == pytest.approx(predicted, rel=0.05)


@pytest.mark.parametrize(
    "C_f, C_r, tolerance",
    [(8.0e4, 8.0e4, 0.15), (6.0e4, 1.0e5, 0.15), (1.0e5, 6.0e4, 0.20)],
)
def test_understeer_gradient_matches_theory(C_f, C_r, tolerance):
    """Steady-state steer against lateral acceleration: delta = L/R + K ay/g.

    The measured gradient runs slightly MORE understeering than the linear
    prediction, because Fiala's cubic softens the more heavily worked axle
    first; the bias shrinks as the steer angles shrink.
    """
    speed = 20.0
    angles = (0.002, 0.004, 0.006, 0.008)
    ays = []
    for delta in angles:
        car = build(
            speed=speed,
            C_f=C_f,
            C_r=C_r,
            steer=SteeringManeuver(profile="step", amplitude=delta, t_start=1.0),
        )
        ays.append(steady_state(car)["ay"])

    slope = np.polyfit(ays, angles, 1)[0]
    measured = (slope - car.body.L / speed**2) * GRAVITY
    predicted = car.body.understeer_gradient(C_f, C_r)
    assert measured == pytest.approx(predicted, rel=tolerance)
    assert np.sign(measured) == np.sign(predicted)


def test_understeer_ordering_is_strict():
    """Softening the front axle must always add understeer."""
    speed, delta = 20.0, 0.004
    gains = []
    for C_f, C_r in ((6.0e4, 1.0e5), (8.0e4, 8.0e4), (1.0e5, 6.0e4)):
        car = build(
            speed=speed,
            C_f=C_f,
            C_r=C_r,
            steer=SteeringManeuver(profile="step", amplitude=delta, t_start=1.0),
        )
        gains.append(steady_state(car)["r"])
    assert gains[0] < gains[1] < gains[2], (
        "understeer must yaw least and oversteer most for the same steer"
    )


def test_braking_distance_is_friction_limited():
    """Stopping from 25 m/s should take about v^2 / (2 mu g)."""
    car = build(speed=25.0, v_ref=0.0)
    res = Simulator(car.system).run(0.0, 12.0, dt_max=0.005)
    out = np.asarray(res[car.body])
    vx, X = out[VehicleBody3DOF.VX], out[VehicleBody3DOF.X]

    stopped = np.argmax(vx < 0.5)
    ideal = 25.0**2 / (2.0 * MU * GRAVITY)
    assert vx[stopped] < 0.5, "the car must actually stop"
    assert X[stopped] == pytest.approx(ideal, rel=0.10)
    assert np.all(np.diff(vx[: stopped + 1]) <= 1e-6), "and slow monotonically"


def test_lateral_acceleration_cannot_exceed_the_friction_limit():
    car = build(
        speed=25.0,
        steer=SteeringManeuver(profile="ramp", ramp_rate=0.02, t_start=1.0),
    )
    res = Simulator(car.system).run(0.0, 12.0, dt_max=0.01)
    ay = np.asarray(res[car.body])[VehicleBody3DOF.AY]
    limit = MU * GRAVITY
    assert ay.max() <= limit * 1.02, "no more grip than the road has"
    assert ay.max() > 0.85 * limit, "but the tires should get close to it"


def test_a_lower_friction_road_reduces_the_grip_ceiling():
    peaks = []
    for mu in (0.4, 0.9):
        car = build(
            speed=25.0,
            mu=mu,
            steer=SteeringManeuver(profile="ramp", ramp_rate=0.02, t_start=1.0),
        )
        res = Simulator(car.system).run(0.0, 12.0, dt_max=0.01)
        peaks.append(np.asarray(res[car.body])[VehicleBody3DOF.AY].max())
    assert peaks[0] < peaks[1]
    assert peaks[0] == pytest.approx(0.4 * GRAVITY, rel=0.15)


def test_double_lane_change_returns_to_the_original_heading():
    car = build(
        speed=20.0,
        steer=SteeringManeuver(
            profile="double_lane_change",
            amplitude=0.04,
            frequency=0.5,
            t_start=1.0,
            gap=0.5,
        ),
    )
    res = Simulator(car.system).run(0.0, 12.0, dt_max=0.005)
    out = np.asarray(res[car.body])
    psi, Y = out[VehicleBody3DOF.PSI], out[VehicleBody3DOF.Y]
    assert abs(psi[-1]) < np.radians(5.0), "the car ends up going straight again"
    assert abs(Y[-1]) < 1.0, "and back in its original lane"
    assert np.abs(Y).max() > 1.5, "having moved sideways in between"


def test_assembly_validation():
    with pytest.raises(ValueError, match="brake_bias"):
        rear_wheel_drive_vehicle(brake_bias=1.5)
    with pytest.raises(ValueError, match="steered=True"):
        rear_wheel_drive_vehicle(tire_front=FialaTire(steered=False))


# ==============================================================================
# load-sensitive tire: the physics that makes lateral transfer matter
# ==============================================================================
def test_load_sensitivity_is_off_by_default():
    """Without Fz_nominal the tire keeps the classic constant parameters."""
    tire = FialaTire(C_alpha=C_ALPHA, mu=MU)
    for Fz in (1000.0, 4000.0, 9000.0):
        assert tire.cornering_stiffness(Fz) == C_ALPHA
        assert tire.peak_friction(Fz) == MU


def test_peak_force_grows_as_load_to_the_exponent():
    """mu Fz must scale as Fz ** load_sensitivity, from the one exponent."""
    nominal, p = 4000.0, 0.75
    tire = FialaTire(mu=MU, Fz_nominal=nominal, load_sensitivity=p)
    for Fz in (1500.0, 4000.0, 8000.0):
        expected = MU * nominal * (Fz / nominal) ** p
        assert tire.peak_friction(Fz) * Fz == pytest.approx(expected)
    assert tire.peak_friction(nominal) == pytest.approx(MU)


def test_unit_exponent_makes_lateral_transfer_exactly_neutral():
    """The degenerate case: everything proportional to load, so an axle
    does not care how its load is split between the two wheels."""
    tire = FialaTire(mu=MU, Fz_nominal=4000.0, load_sensitivity=1.0)
    for alpha in (0.01, 0.05, 0.15):
        even = 2.0 * tire.forces(0.0, alpha, 4000.0)[1]
        split = tire.forces(0.0, alpha, 1500.0)[1] + tire.forces(0.0, alpha, 6500.0)[1]
        assert split == pytest.approx(even, rel=1e-12)


def test_a_concave_tire_loses_grip_when_load_moves_across_the_axle():
    tire = FialaTire(mu=MU, Fz_nominal=4000.0, load_sensitivity=0.75)
    alpha = 0.08
    even = abs(2.0 * tire.forces(0.0, alpha, 4000.0)[1])
    previous = even
    for transfer in (1000.0, 2000.0, 3000.0):
        split = abs(
            tire.forces(0.0, alpha, 4000.0 - transfer)[1]
            + tire.forces(0.0, alpha, 4000.0 + transfer)[1]
        )
        assert split < previous, "more transfer must cost more grip"
        previous = split
    assert previous < 0.97 * even, "and the loss should be worth having"


def test_load_sensitivity_validation():
    with pytest.raises(ValueError, match="Fz_nominal"):
        FialaTire(Fz_nominal=0.0)
    with pytest.raises(ValueError, match="load_sensitivity"):
        FialaTire(Fz_nominal=4000.0, load_sensitivity=1.5)
    with pytest.raises(ValueError, match="load_sensitivity"):
        FialaTire(Fz_nominal=4000.0, load_sensitivity=0.0)


# ==============================================================================
# VehicleBody4Wheel
# ==============================================================================
def test_four_wheel_body_has_no_direct_feedthrough():
    assert VehicleBody4Wheel().has_direct_feedthrough is False


def test_four_static_corners_carry_the_whole_weight():
    body = VehicleBody4Wheel(mass=1500.0, a=1.2, b=1.5)
    loads = body.corner_loads(0.0, 0.0)
    assert sum(loads) == pytest.approx(1500.0 * GRAVITY)
    assert loads[0] == pytest.approx(loads[1]), "no lateral transfer at rest"
    assert loads[2] == pytest.approx(loads[3])
    assert loads[0] == pytest.approx(body.static_load_front)
    assert loads[2] == pytest.approx(body.static_load_rear)


def test_lateral_transfer_loads_the_outside_wheels():
    """Positive ay is a left turn, which loads the RIGHT-hand wheels."""
    body = VehicleBody4Wheel(roll_couple_front=0.5)
    fl, fr, rl, rr = body.corner_loads(0.0, 5.0)
    assert fr > fl and rr > rl
    assert sum((fl, fr, rl, rr)) == pytest.approx(body.mass * GRAVITY)
    # and mirror-image for a right turn
    fl2, fr2, rl2, rr2 = body.corner_loads(0.0, -5.0)
    assert (fl2, fr2) == pytest.approx((fr, fl))


def test_roll_couple_splits_the_lateral_transfer():
    """chi = 1 puts the whole transfer on the front axle, and none behind."""
    front_only = VehicleBody4Wheel(roll_couple_front=1.0)
    fl, fr, rl, rr = front_only.corner_loads(0.0, 5.0)
    assert fr - fl > 0
    assert rr == pytest.approx(rl), "no transfer left for the rear"

    rear_only = VehicleBody4Wheel(roll_couple_front=0.0)
    fl, fr, rl, rr = rear_only.corner_loads(0.0, 5.0)
    assert fr == pytest.approx(fl)
    assert rr - rl > 0

    # an even split shares the roll moment, so each axle's transfer scales
    # inversely with its own track
    even = VehicleBody4Wheel(roll_couple_front=0.5, track_front=1.6, track_rear=1.4)
    fl, fr, rl, rr = even.corner_loads(0.0, 5.0)
    assert (fr - fl) / 2 * 1.6 == pytest.approx((rr - rl) / 2 * 1.4)


def test_longitudinal_and_lateral_transfer_combine():
    body = VehicleBody4Wheel()
    fl, fr, rl, rr = body.corner_loads(-6.0, 4.0)  # braking in a left turn
    assert fl + fr > rl + rr, "braking loads the front axle"
    assert fr > fl and rr > rl, "the left turn loads the right-hand wheels"
    assert fr == max(fl, fr, rl, rr), "front outside is the busiest corner"
    assert sum((fl, fr, rl, rr)) == pytest.approx(body.mass * GRAVITY)


def test_inside_wheel_lifts_rather_than_pulling_down():
    body = VehicleBody4Wheel()
    fl, fr, rl, rr = body.corner_loads(0.0, 30.0)  # far beyond any real grip
    assert fl == 0.0 and rl == 0.0
    assert fr > 0 and rr > 0


def test_outside_wheels_travel_faster_through_a_corner():
    body = VehicleBody4Wheel(track_front=1.6, track_rear=1.4)
    x = np.zeros(8)
    x[0], x[2] = 20.0, 0.4  # vx, yaw rate (left turn)
    out = body.output(0.0, x)
    assert out[VehicleBody4Wheel.VX_FR] > out[VehicleBody4Wheel.VX_FL]
    assert out[VehicleBody4Wheel.VX_FR] == pytest.approx(20.0 + 0.4 * 0.8)
    assert out[VehicleBody4Wheel.VX_RL] == pytest.approx(20.0 - 0.4 * 0.7)


def test_left_right_force_difference_makes_a_yaw_moment():
    """The term the bicycle model cannot express: split-mu and torque
    vectoring both live in it."""
    body = VehicleBody4Wheel(track_rear=1.6)
    x = np.zeros(8)
    x[0] = 20.0

    def yaw_accel(Fx_rl, Fx_rr):
        u = np.zeros(9)
        u[VehicleBody4Wheel.FX_RL] = Fx_rl
        u[VehicleBody4Wheel.FX_RR] = Fx_rr
        return body.derivative(0.0, x, u)[2]

    assert yaw_accel(500.0, 500.0) == pytest.approx(0.0, abs=1e-12)
    # more forward force on the right yaws the car to the left (positive)
    assert yaw_accel(0.0, 1000.0) > 0
    assert yaw_accel(1000.0, 0.0) < 0
    assert yaw_accel(0.0, 1000.0) == pytest.approx(0.5 * 1.6 * 1000.0 / body.Izz)


def test_four_wheel_body_validation():
    with pytest.raises(ValueError, match="tracks"):
        VehicleBody4Wheel(track_front=0.0)
    with pytest.raises(ValueError, match="roll_couple_front"):
        VehicleBody4Wheel(roll_couple_front=1.5)
    with pytest.raises(ValueError, match="axle distances"):
        VehicleBody4Wheel(b=0.0)


# ==============================================================================
# the assembled four-corner vehicle
# ==============================================================================
def build4(chi=0.5, delta=0.004, speed=20.0, mu=(MU,) * 4, p=None, v_ref=None):
    nominal = 3800.0
    tires = tuple(
        FialaTire(
            C_alpha=8.0e4,
            mu=m,
            steered=i < 2,
            Fz_nominal=None if p is None else nominal,
            load_sensitivity=1.0 if p is None else p,
            name=f"tire_{corner}",
        )
        for i, (corner, m) in enumerate(zip(("fl", "fr", "rl", "rr"), mu))
    )
    car = four_wheel_vehicle(
        speed=speed,
        body=VehicleBody4Wheel(
            roll_couple_front=chi, x0=[speed, 0, 0, 0, 0, 0], name="body"
        ),
        tires=tires,
        steering=SteeringManeuver(profile="step", amplitude=delta, t_start=1.0),
    )
    if v_ref is not None:
        car.speed_reference.value = np.atleast_1d(np.asarray([v_ref], dtype=float))
    car.system.compile()
    return car


def yaw_at_steady(car, t_end=6.0):
    res = Simulator(car.system).run(0.0, t_end, dt_max=0.02)
    tail = res.t > t_end - 1.0
    return np.asarray(res[car.body])[VehicleBody4Wheel.R][tail].mean()


def test_the_four_corner_vehicle_has_no_algebraic_loop():
    car = build4()
    loops = [s for s in car.system.eval_plan if isinstance(s, AlgebraicGroup)]
    assert loops == [], f"unexpected algebraic loop: {loops}"
    assert len(car.tires) == 4 and len(car.wheels) == 4


def test_corner_lookup_by_name():
    car = build4()
    assert car.tire("fl") is car.tires[0]
    assert car.wheel("rr") is car.wheels[3]


def test_roll_couple_tunes_the_handling_balance():
    """The headline capability: stiffen the front and the car understeers.

    Measured near the limit (ay ~ 5 m/s^2), where the transfer is large
    enough for the tire's concavity to bite.
    """
    yaw = [
        yaw_at_steady(build4(chi=chi, delta=0.04, p=0.75)) for chi in (0.2, 0.5, 0.8)
    ]
    assert yaw[0] > yaw[1] > yaw[2], "more front roll couple must understeer more"
    spread = (yaw[0] - yaw[2]) / np.mean(yaw)
    assert spread > 0.05, f"the knob should be worth turning, got {spread:.1%}"


def test_a_load_insensitive_tire_makes_the_knob_almost_useless():
    """With the exponent at 1 the transfer cancels, so the same sweep of
    roll couple barely moves the car -- which is why the tire needed the
    load sensitivity before the four-wheel body was worth building."""
    sensitive = [
        yaw_at_steady(build4(chi=chi, delta=0.04, p=0.75)) for chi in (0.2, 0.8)
    ]
    neutral = [yaw_at_steady(build4(chi=chi, delta=0.04, p=1.0)) for chi in (0.2, 0.8)]
    sensitive_spread = abs(sensitive[0] - sensitive[1]) / np.mean(sensitive)
    neutral_spread = abs(neutral[0] - neutral[1]) / np.mean(neutral)
    assert neutral_spread < 0.5 * sensitive_spread


def test_split_mu_braking_yaws_towards_the_grip():
    """Different friction left and right makes a yaw moment through the
    track -- the disturbance an ABS/ESC controller exists to reject."""
    car = build4(delta=0.0, speed=25.0, mu=(0.3, 0.9, 0.3, 0.9), p=0.75, v_ref=0.0)
    res = Simulator(car.system).run(0.0, 1.5, dt_max=0.005)
    out = np.asarray(res[car.body])
    # the right-hand side has the grip, so it brakes harder and the car
    # yaws that way -- clockwise, which is negative here
    assert out[VehicleBody4Wheel.R][-1] < -0.01
    assert out[VehicleBody4Wheel.PSI][-1] < 0.0

    uniform = build4(delta=0.0, speed=25.0, mu=(0.9,) * 4, p=0.75, v_ref=0.0)
    res_u = Simulator(uniform.system).run(0.0, 1.5, dt_max=0.005)
    straight = np.asarray(res_u[uniform.body])
    assert abs(straight[VehicleBody4Wheel.PSI][-1]) < 1e-6, "uniform mu goes straight"


def test_four_wheel_assembly_validation():
    with pytest.raises(ValueError, match="four tires"):
        four_wheel_vehicle(tires=(FialaTire(steered=True),) * 3)
    with pytest.raises(ValueError, match="front tires need steered"):
        four_wheel_vehicle(tires=(FialaTire(), FialaTire(), FialaTire(), FialaTire()))
    with pytest.raises(ValueError, match="rear tires"):
        four_wheel_vehicle(tires=(FialaTire(steered=True),) * 4)
    with pytest.raises(ValueError, match="brake_bias"):
        four_wheel_vehicle(brake_bias=-0.1)
