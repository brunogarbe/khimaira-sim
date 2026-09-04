"""
Example 02 -- Four corners: lateral load transfer as a handling knob
====================================================================

# THE MODEL
    The same car as example 01, but carried on four contact patches
    instead of two axles. That buys three things a bicycle model cannot
    express at all:

      * roll couple distribution -- how the lateral load transfer is
        split front to rear, which is THE chassis balance adjustment;
      * left/right asymmetry -- split-mu surfaces, and the yaw moment a
        left/right force difference makes through the track;
      * inside wheel unloading, clamped at zero rather than going negative.

# WHY IT MATTERS
    There is a trap here, and it is the point of this example. Adding a
    four-wheel body is NOT enough on its own: with a constant friction
    coefficient an axle's saturated capability is mu*Fz_in + mu*Fz_out =
    mu*Fz_total, which is exactly what it was before the load moved. Move
    all the weight onto one wheel and the axle can still, on paper, make
    the same force. So the roll couple knob does essentially nothing and
    the extra two corners have bought you only bookkeeping.

    What makes transfer cost grip is that real tires are load-SENSITIVE:
    the peak force grows LESS than proportionally with load. Once mu falls
    with load, the concavity is real, the axle that takes more transfer
    loses more grip, and roll couple distribution becomes the balance
    adjustment it is on a real car.

# HOW IT IS SOLVED
    `FialaTire` takes one exponent, `load_sensitivity`, applied through
    `Fz_nominal`: the cornering stiffness scales as Fz**p and mu as
    Fz**(p-1), so the peak force mu*Fz also scales as Fz**p. One knob,
    both effects, and p = 1 recovers the degenerate transfer-neutral case
    exactly -- which is what panel 1 and the sweep in panel 2 compare.

# VERIFICATION
    1. An axle's capability is exactly invariant to transfer at p = 1, and
       falls monotonically with transfer for p < 1.
    2. The four corner loads always sum to the vehicle weight.
    3. Sweeping roll couple front-to-rear moves the yaw rate monotonically
       towards understeer -- and barely moves it at all at p = 1.
    4. Split-mu braking yaws the car towards the high-friction side, while
       a uniform surface tracks perfectly straight.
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
    VehicleBody4Wheel,
    four_wheel_vehicle,
)

B = VehicleBody4Wheel
MU = 0.9
FZ_NOMINAL = 3800.0
SPEED = 20.0
ROLL_COUPLES = (0.2, 0.35, 0.5, 0.65, 0.8)
CORNERS = ("fl", "fr", "rl", "rr")
#: how long to run the split-mu case. Left uncorrected the car keeps
#: yawing, and by 1.5 s the sideslip is ~50 deg -- far outside what a
#: model without combined-slip fidelity at large slip can claim.
T_SPLIT_MU = 0.8


def build(chi=0.5, delta=0.004, speed=SPEED, mu=(MU,) * 4, p=0.75, v_ref=None):
    tires = tuple(
        FialaTire(
            C_alpha=8.0e4,
            mu=m,
            steered=i < 2,
            Fz_nominal=FZ_NOMINAL,
            load_sensitivity=p,
            name=f"tire_{corner}",
        )
        for i, (corner, m) in enumerate(zip(CORNERS, mu))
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


def steady_yaw(car, t_end=6.0):
    res = Simulator(car.system).run(0.0, t_end, dt_max=0.02)
    tail = res.t > t_end - 1.0
    out = np.asarray(res[car.body])
    return out[B.R][tail].mean(), out[B.AY][tail].mean()


def create_system_and_simulate(show_plot=False):
    car = build()
    loops = [s for s in car.system.eval_plan if isinstance(s, AlgebraicGroup)]
    print(
        f"blocks: {len(car.system.blocks)}, "
        f"connections: {len(car.system.connections)}, "
        f"algebraic loops: {len(loops)}"
    )
    assert not loops

    # ---- 1. why load sensitivity is required --------------------------------
    print("\naxle capability against lateral transfer, as % of an even split")
    transfers = np.array([0.0, 1000.0, 2000.0, 3000.0])
    capability = {}
    for p in (1.0, 0.85, 0.7):
        tire = FialaTire(mu=MU, Fz_nominal=FZ_NOMINAL, load_sensitivity=p)
        base = 2.0 * tire.peak_friction(FZ_NOMINAL) * FZ_NOMINAL
        row = [
            (
                tire.peak_friction(FZ_NOMINAL - d) * (FZ_NOMINAL - d)
                + tire.peak_friction(FZ_NOMINAL + d) * (FZ_NOMINAL + d)
            )
            / base
            for d in transfers
        ]
        capability[p] = np.array(row)
        print(f"  p = {p:<5} " + "  ".join(f"{100 * v:6.2f}%" for v in row))

    assert np.allclose(capability[1.0], 1.0), "p = 1 must be exactly neutral"
    for p in (0.85, 0.7):
        assert np.all(np.diff(capability[p]) < 0), "transfer must cost grip"
    assert capability[0.7][-1] < capability[0.85][-1], "more concave, more cost"

    # ---- 2. corner loads through a cornering ramp ---------------------------
    ramp_car = build(
        chi=0.5,
        delta=0.0,
        speed=25.0,
        p=0.75,
    )
    ramp_car.steering.profile = "ramp"
    ramp_car.steering.ramp_rate = 0.012
    res_ramp = Simulator(ramp_car.system).run(0.0, 9.0, dt_max=0.01)
    ramp = np.asarray(res_ramp[ramp_car.body])
    peak = int(np.argmax(ramp[B.AY]))
    loads = np.array([ramp[getattr(B, f"FZ_{c.upper()}")] for c in CORNERS])
    total = loads.sum(axis=0)
    print(f"\ncorner loads at peak grip (ay = {ramp[B.AY][peak]:.2f} m/s^2)")
    for name, row in zip(CORNERS, loads):
        print(f"  Fz_{name}: {row[peak]:8.1f} N")
    print(
        f"  sum      {total[peak]:8.1f} N   (m g = {ramp_car.body.mass * GRAVITY:.1f})"
    )
    assert np.allclose(total[: peak + 1], ramp_car.body.mass * GRAVITY, rtol=1e-9)
    assert loads[1][peak] > loads[0][peak], "the outside front carries most"

    # ---- 3. roll couple distribution as a balance knob ----------------------
    print("\nroll couple sweep near the limit (steer = 0.04 rad, 20 m/s)")
    sweeps = {}
    for p in (0.75, 1.0):
        yaws, ays = [], []
        for chi in ROLL_COUPLES:
            r, ay = steady_yaw(build(chi=chi, delta=0.04, p=p))
            yaws.append(r)
            ays.append(ay)
        sweeps[p] = np.array(yaws)
        spread = (max(yaws) - min(yaws)) / np.mean(yaws)
        label = "load-sensitive" if p < 1 else "transfer-neutral"
        print(
            f"  p = {p:<5} ({label:<16}) yaw rate "
            + " ".join(f"{v:.4f}" for v in yaws)
            + f"   spread {100 * spread:5.2f}%   ay ~ {np.mean(ays):.2f}"
        )

    assert np.all(np.diff(sweeps[0.75]) < 0), "more front roll couple, more understeer"
    spread_sensitive = np.ptp(sweeps[0.75]) / np.mean(sweeps[0.75])
    spread_neutral = np.ptp(sweeps[1.0]) / np.mean(sweeps[1.0])
    assert spread_sensitive > 0.05
    assert spread_neutral < 0.5 * spread_sensitive, (
        "without load sensitivity the knob should do almost nothing"
    )

    # ---- 4. split-mu braking ------------------------------------------------
    print("\nsplit-mu braking from 25 m/s (left mu = 0.3, right mu = 0.9)")
    split = build(delta=0.0, speed=25.0, mu=(0.3, 0.9, 0.3, 0.9), p=0.75, v_ref=0.0)
    res_split = Simulator(split.system).run(0.0, T_SPLIT_MU, dt_max=0.005)
    uniform = build(delta=0.0, speed=25.0, mu=(MU,) * 4, p=0.75, v_ref=0.0)
    res_uniform = Simulator(uniform.system).run(0.0, T_SPLIT_MU, dt_max=0.005)

    yaw_split = np.degrees(np.asarray(res_split[split.body])[B.PSI])
    yaw_uniform = np.degrees(np.asarray(res_uniform[uniform.body])[B.PSI])
    print(
        f"  after {T_SPLIT_MU} s: split-mu yaw {yaw_split[-1]:+.2f} deg, "
        f"uniform {yaw_uniform[-1]:+.2e} deg"
    )
    assert yaw_split[-1] < -1.0, "the car must pull towards the grip"
    assert abs(yaw_uniform[-1]) < 1e-4

    _plot(
        transfers,
        capability,
        res_ramp,
        loads,
        peak,
        sweeps,
        (res_split.t, yaw_split),
        (res_uniform.t, yaw_uniform),
        show_plot,
    )
    print("\n-- all assertions passed --")


def _plot(
    transfers,
    capability,
    res_ramp,
    loads,
    peak,
    sweeps,
    split,
    uniform,
    show_plot=False,
):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping the plot")
        return

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(17, 4.3))
    fig.suptitle(
        "Four corners: lateral load transfer only bites if the tire is load-sensitive"
    )

    for p, row in capability.items():
        label = "p = 1.0 (neutral)" if p == 1.0 else f"p = {p}"
        ax1.plot(transfers, 100 * row, "o-", lw=1.5, label=label)
    ax1.set_xlabel("lateral load transfer per axle [N]")
    ax1.set_ylabel("axle capability [% of even split]")
    ax1.set_title("1. why the exponent matters", fontsize=9)
    ax1.legend(fontsize=8)

    t = res_ramp.t[: peak + 1]
    for name, row in zip(CORNERS, loads):
        ax2.plot(t, row[: peak + 1], lw=1.5, label=name)
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("normal load [N]")
    ax2.set_title(
        "2. corner loads through a cornering ramp\n(the four always sum to m g)",
        fontsize=9,
    )
    ax2.legend(fontsize=7, ncol=2)

    for p, row in sweeps.items():
        label = "load-sensitive p = 0.75" if p < 1 else "transfer-neutral p = 1"
        ax3.plot(ROLL_COUPLES, row, "o-", lw=1.5, label=label)
    ax3.set_xlabel("roll couple at the front axle")
    ax3.set_ylabel("steady yaw rate [rad/s]")
    ax3.set_title("3. the balance knob\n(down = more understeer)", fontsize=9)
    ax3.legend(fontsize=8)

    ax4.plot(split[0], split[1], lw=1.6, label="split $\\mu$ (0.3 | 0.9)")
    ax4.plot(uniform[0], uniform[1], "k--", lw=1.2, label="uniform $\\mu$ = 0.9")
    ax4.set_xlabel("t [s]")
    ax4.set_ylabel("heading [deg]")
    ax4.set_title("4. split-mu braking pulls\ntowards the grip", fontsize=9)
    ax4.legend(fontsize=8)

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
