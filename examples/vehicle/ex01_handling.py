"""
Example 01 -- Vehicle handling: a car checked against bicycle-model theory
=========================================================================

# THE MODEL
    A 1500 kg rear-wheel-drive saloon on a mu = 0.9 road, built from five
    blocks -- a Fiala tire and a wheel per axle, a planar chassis, a PI
    speed-tracking driver, and an open-loop steer profile:

        steer -> delta                      driver -> throttle/brake
                   |                                       |
                   v                                       v
        VehicleBody3DOF  --(vx, vy_axle, Fz)-->  FialaTire -> Fx, Fy
               ^                                     ^   |
               +----------- Fx, Fy ------------------+   +-> Wheel -> omega

# WHY IT MATTERS
    Handling behaviour is not something you read off a parameter sheet: it
    falls out of where the grip is. This example changes ONLY the front and
    rear cornering stiffnesses -- same mass, same wheelbase, same road --
    and gets an understeering, a neutral and an oversteering car, each of
    which matches the closed-form gradient the theory predicts.

    That is also why the model is worth having: the closed form is only
    valid while the tires are linear. The simulation keeps going past that
    point, where the analytic formula quietly stops being true.

# HOW IT IS SOLVED
    The diagram is deliberately arranged so that NOTHING closes an
    algebraic loop, even though the wheel/tire and body/tire pairs are both
    mutual: the wheel and the body publish only functions of their states,
    so the compiler can order the whole thing topologically. Load transfer,
    which really would be a loop if it were instantaneous, is carried on a
    first-order suspension lag instead.

# VERIFICATION
    1. The compiled system contains zero algebraic loops.
    2. Yaw-rate gain r/delta matches v / (L + K v^2/g) for all three cars.
    3. The measured understeer gradient matches Gillespie's
       K = W_f/C_af - W_r/C_ar, and orders the three cars correctly.
    4. Braking from 25 m/s takes about v^2 / (2 mu g) metres.
    5. Lateral acceleration saturates at mu*g and nowhere above it.
    6. A double lane change returns the car to its original heading.
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Simulator
from khimsim.core import AlgebraicGroup
from khimsim.vehicle import (
    GRAVITY,
    FialaTire,
    SteeringManeuver,
    VehicleBody3DOF,
    rear_wheel_drive_vehicle,
)

MU = 0.9
SPEED = 20.0
SETUPS = {
    "understeer": (6.0e4, 1.0e5),
    "neutral": (8.0e4, 8.0e4),
    "oversteer": (1.0e5, 6.0e4),
}
STEER_ANGLES = (0.002, 0.004, 0.006, 0.008)


def build(C_f, C_r, speed=SPEED, steer=None, v_ref=None, mu=MU):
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


def steady_state(car, t_end=8.0):
    """Mean over the last second of the response to a step steer."""
    res = Simulator(car.system).run(0.0, t_end, dt_max=0.01)
    tail = res.t > t_end - 1.0
    out = np.asarray(res[car.body])
    return (
        out[VehicleBody3DOF.AY][tail].mean(),
        out[VehicleBody3DOF.R][tail].mean(),
    )


def create_system_and_simulate(show_plot=False):
    # ---- 1. the diagram compiles with no algebraic loop ---------------------
    car = build(*SETUPS["neutral"])
    loops = [s for s in car.system.eval_plan if isinstance(s, AlgebraicGroup)]
    print(
        f"blocks: {len(car.system.blocks)}, "
        f"connections: {len(car.system.connections)}, "
        f"algebraic loops: {len(loops)}"
    )
    assert not loops, "the wheel/tire and body/tire splits should avoid every loop"

    # ---- 2 & 3. handling gradients against the closed form ------------------
    print(f"\nsteady-state handling at {SPEED:.0f} m/s")
    print(
        f"  {'setup':<12}{'K predicted':>13}{'K measured':>12}"
        f"{'r/delta pred':>14}{'r/delta meas':>14}"
    )
    results = {}
    for tag, (C_f, C_r) in SETUPS.items():
        ays, rs = [], []
        for delta in STEER_ANGLES:
            car = build(
                C_f,
                C_r,
                steer=SteeringManeuver(profile="step", amplitude=delta, t_start=1.0),
            )
            ay, r = steady_state(car)
            ays.append(ay)
            rs.append(r)

        slope = np.polyfit(ays, STEER_ANGLES, 1)[0]
        K_meas = (slope - car.body.L / SPEED**2) * GRAVITY
        K_pred = car.body.understeer_gradient(C_f, C_r)
        gain_pred = car.body.yaw_rate_gain(SPEED, C_f, C_r)
        gain_meas = rs[0] / STEER_ANGLES[0]
        results[tag] = (K_pred, K_meas, gain_pred, gain_meas, ays, rs)

        print(
            f"  {tag:<12}{K_pred:>+13.5f}{K_meas:>+12.5f}"
            f"{gain_pred:>14.4f}{gain_meas:>14.4f}"
        )

        assert np.sign(K_meas) == np.sign(K_pred) or abs(K_pred) < 1e-3
        assert gain_meas == pytest_rel(gain_pred, 0.05), tag
        assert K_meas == pytest_rel(K_pred, 0.20), tag

    # the ordering must be strict: softening the front axle adds understeer
    yaw = [results[t][5][0] for t in ("understeer", "neutral", "oversteer")]
    assert yaw[0] < yaw[1] < yaw[2], "understeer should yaw least for a given steer"

    # ---- 4. braking distance ------------------------------------------------
    car = build(*SETUPS["neutral"], speed=25.0, v_ref=0.0)
    res_brake = Simulator(car.system).run(0.0, 12.0, dt_max=0.005)
    out = np.asarray(res_brake[car.body])
    vx, X = out[VehicleBody3DOF.VX], out[VehicleBody3DOF.X]
    stopped = int(np.argmax(vx < 0.5))
    ideal = 25.0**2 / (2.0 * MU * GRAVITY)
    print(
        f"\nbraking 25 -> 0 m/s: {X[stopped]:.1f} m in {res_brake.t[stopped]:.2f} s "
        f"(friction-limited ideal {ideal:.1f} m)"
    )
    assert X[stopped] == pytest_rel(ideal, 0.10)

    # ---- 5. the grip ceiling ------------------------------------------------
    print("\nlateral grip ceiling")
    ramps = {}
    for mu in (0.4, 0.9):
        car = build(
            *SETUPS["neutral"],
            speed=25.0,
            mu=mu,
            steer=SteeringManeuver(profile="ramp", ramp_rate=0.02, t_start=1.0),
        )
        res = Simulator(car.system).run(0.0, 12.0, dt_max=0.01)
        ramps[mu] = (res, car)
        ay = np.asarray(res[car.body])[VehicleBody3DOF.AY]
        print(
            f"  mu = {mu}: peak ay = {ay.max():.2f} m/s^2  (mu*g = {mu * GRAVITY:.2f})"
        )
        assert ay.max() <= mu * GRAVITY * 1.02, "no more grip than the road has"
        assert ay.max() > 0.85 * mu * GRAVITY, "but the tires should reach for it"

    # ---- 6. double lane change ----------------------------------------------
    car = build(
        *SETUPS["neutral"],
        steer=SteeringManeuver(
            profile="double_lane_change",
            amplitude=0.04,
            frequency=0.5,
            t_start=1.0,
            gap=0.5,
        ),
    )
    res_dlc = Simulator(car.system).run(0.0, 12.0, dt_max=0.005)
    out = np.asarray(res_dlc[car.body])
    psi, Y = out[VehicleBody3DOF.PSI], out[VehicleBody3DOF.Y]
    print(
        f"\ndouble lane change: peak lateral offset {np.abs(Y).max():.2f} m, "
        f"final heading {np.degrees(psi[-1]):+.2f} deg, "
        f"final offset {Y[-1]:+.2f} m"
    )
    assert abs(np.degrees(psi[-1])) < 5.0
    assert abs(Y[-1]) < 1.0 and np.abs(Y).max() > 1.5

    _plot(results, res_brake, res_dlc, car, ramps, show_plot)
    print("\n-- all assertions passed --")


def pytest_rel(value, rel):
    """Local approx helper so the example runs without pytest."""

    class _Rel:
        def __eq__(self, other):
            return abs(other - value) <= rel * abs(value)

    return _Rel()


def _plot(results, res_brake, res_dlc, dlc_car, ramps, show_plot=False):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping the plot")
        return

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    fig.suptitle("Vehicle handling: five blocks, checked against bicycle-model theory")
    ax1, ax2, ax3, ax4 = axes

    # (1) steer vs lateral acceleration: closed form as a line, simulation
    # as markers, so the two can be told apart where they agree
    L = dlc_car.body.L
    for tag, (K_pred, _K_meas, _gp, _gm, ays, _rs) in results.items():
        span = np.linspace(0.0, max(ays) * 1.05, 20)
        line = ax1.plot(
            span,
            (L / SPEED**2 + K_pred / GRAVITY) * span * 1e3,
            "-",
            lw=1.2,
            label=f"{tag} (theory)",
        )[0]
        ax1.plot(
            ays,
            np.array(STEER_ANGLES) * 1e3,
            "o",
            ms=6,
            color=line.get_color(),
            markerfacecolor="none",
            markeredgewidth=1.5,
        )
    ax1.set_xlabel("lateral acceleration [m/s$^2$]")
    ax1.set_ylabel("steer angle [mrad]")
    ax1.set_title("steady-state steer\n(line = closed form, o = simulated)", fontsize=9)
    ax1.legend(fontsize=7)

    # (2) grip ceiling as the steer ramps in. Only up to the peak: keeping
    # the wheel going past it spins the car, and a bicycle model at 100
    # degrees of sideslip is well outside what it can honestly claim.
    for mu, (res, car) in ramps.items():
        ay = np.asarray(res[car.body])[VehicleBody3DOF.AY]
        cut = int(np.argmax(ay)) + 1
        line = ax2.plot(res.t[:cut], ay[:cut], lw=1.6, label=f"$\\mu$ = {mu}")[0]
        ax2.axhline(mu * GRAVITY, ls="--", lw=0.9, color=line.get_color(), alpha=0.8)
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("lateral acceleration [m/s$^2$]")
    ax2.set_title("slowly increasing steer\n(dashed = $\\mu g$)", fontsize=9)
    ax2.legend(fontsize=8)

    # (3) braking: speed on the left axis, axle loads on the right
    ax3b = ax3.twinx()
    body_out = np.asarray(res_brake["body"])
    ax3.plot(res_brake.t, body_out[VehicleBody3DOF.VX], lw=1.6, color="tab:blue")
    ax3.set_ylabel("speed [m/s]", color="tab:blue")
    ax3b.plot(
        res_brake.t,
        body_out[VehicleBody3DOF.FZ_F],
        lw=1.2,
        color="tab:red",
        label="front",
    )
    ax3b.plot(
        res_brake.t,
        body_out[VehicleBody3DOF.FZ_R],
        lw=1.2,
        color="tab:orange",
        label="rear",
    )
    ax3b.set_ylabel("axle load [N]")
    ax3.set_xlabel("t [s]")
    ax3.set_title("braking: load transfers forward", fontsize=9)
    ax3b.legend(fontsize=8, loc="center right")

    # (4) the double lane change, in plan view
    dlc = np.asarray(res_dlc[dlc_car.body])
    ax4.plot(dlc[VehicleBody3DOF.X], dlc[VehicleBody3DOF.Y], lw=1.8)
    ax4.axhline(0.0, color="0.7", lw=0.8, ls=":")
    ax4.set_xlabel("X [m]")
    ax4.set_ylabel("Y [m]")
    ax4.set_title(
        "double lane change (plan view)\nnote the lateral scale is exaggerated",
        fontsize=9,
    )

    fig.tight_layout()
    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
