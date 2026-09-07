"""
Example 01 -- A powertrain launch, and why the chain is causal
=============================================================

# THE MODEL
    A whole automatic driveline, from the engine to the road:

        EngineMap -> Je -> TorqueConverter -> Gear -> Jt
                        -> TorsionalSpring -> FinalDrive -> Jw -> road load

    An `EngineMap` makes torque from throttle and speed; the engine
    inertia `Je` integrates it; a `TorqueConverter` couples it
    hydraulically to the gearbox; a `TorsionalSpring` stands in for the
    halfshafts; and `Jw` carries the vehicle, `m r^2` reflected to the
    wheel, against aerodynamic drag and rolling resistance.

# WHY IT MATTERS
    The whole of driveline modelling is choosing, at each joint, between
    STIFF and COMPLIANT:

    * an inertia integrates torque into speed -- it is a state;
    * a compliance integrates a speed difference into a torque -- it is
      also a state, and it is what lets two inertias connect without
      constraining each other;
    * a gear is a static ratio, torque one way and speed the other, with
      no state at all.

    Alternate inertia - compliance - inertia and the diagram is causal by
    construction: no algebraic loop, nothing to iterate. Join two
    inertias rigidly instead and you have written a constraint, which
    either shows up as an algebraic loop or has to be lumped away with
    `reflect_inertia`.

    A torque converter is what makes an automatic launch possible at all:
    it transmits torque between two shafts turning at different speeds,
    so the engine can idle at 800 rpm against a stopped car, and it
    MULTIPLIES that torque about 2:1 while the slip is large.

# HOW IT IS SOLVED
    Nothing special -- that is the point. Eight states, no algebraic
    loop, an explicit solver.

    **There is no upshift and no rev limiter**, so the engine winds to
    about 9100 rpm in first gear and the car reaches 82 km/h on a ratio
    it should have left long before. That is deliberately out of scope:
    a shift schedule is a CONTROLLER, not a driveline, and it needs a
    clock and a state machine -- `Gear.ratio` is read on every
    evaluation, so an event handler can change it. What is modelled here
    is the mechanical path.

# VERIFICATION
    1. The compiled diagram contains NO algebraic group.
    2. `reflect_inertia` reproduces a geared load exactly (1e-13 rad/s),
       which also pins down the direction it reflects in -- see the note
       in `lumped_equivalent`, because the natural first guess is wrong.
    3. The torque converter multiplies torque about 2:1 at stall and
       falls to 1:1 near the coupling point, which is what its capacity
       and torque-ratio curves say it should do.
    4. Power through the gearbox balances to its efficiency.
    5. The solver's step count tracks the fastest mode, `sqrt(k/J)`. That
       is the practical cost of choosing a small inertia next to a stiff
       shaft, measured rather than asserted.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from khimsim import Block, Constant, Simulator, Step, Sum, System
from khimsim.core import AlgebraicGroup
from khimsim.driveline import (
    EngineMap,
    FinalDrive,
    Gear,
    RotationalInertia,
    TorqueConverter,
    TorsionalSpring,
    reflect_inertia,
)

# ---- the vehicle ----------------------------------------------------------
MASS = 1500.0  # kg
R_WHEEL = 0.31  # m
CD_A = 0.62  # m^2, drag area
RHO = 1.225  # kg/m^3
CRR = 0.012  # rolling resistance coefficient
GRAVITY = 9.81

# ---- the driveline --------------------------------------------------------
J_ENGINE = 0.30  # kg m^2, crank + flywheel + converter pump
J_TRANS = 0.40  # kg m^2, gearbox output + propshaft. See note 5.
J_WHEEL = MASS * R_WHEEL**2 + 4.0  # vehicle reflected to the wheel, + wheels
K_SHAFT = 5000.0  # N m / rad, halfshafts
C_SHAFT = 60.0  # N m s / rad
GEAR_1 = 3.2
FINAL = 3.7
IDLE = 85.0  # rad/s, about 810 rpm

T_FINAL = 8.0
RPM = 60.0 / (2.0 * np.pi)
SHAFT_INERTIAS = (0.40, 0.10, 0.05)  # for note 5


class RoadLoad(Block):
    """Aerodynamic drag and rolling resistance, as a torque on the wheel.

    Drag is written `v |v|` rather than `v**2` so it opposes motion in
    both directions instead of pushing the car backwards in reverse. The
    `tanh` on rolling resistance is the usual regularization of a force
    that physically reverses sign at zero speed: a hard `sign()` there is
    a discontinuity in the middle of an integration region, and the
    launch starts at exactly zero.
    """

    def __init__(self, name=None):
        super().__init__(
            num_inputs=1,
            num_outputs=2,
            name=name,
            inputs=[("omega_wheel", "rad/s")],
            outputs=[("torque", "N*m"), ("speed", "m/s")],
        )

    def output(self, t, u):
        speed = float(u[0]) * R_WHEEL
        drag = 0.5 * RHO * CD_A * speed * abs(speed)
        rolling = CRR * MASS * GRAVITY * np.tanh(speed / 0.5)
        return np.array([(drag + rolling) * R_WHEEL, speed])


# ==============================================================================
# the driveline
# ==============================================================================
def powertrain(j_trans=J_TRANS, stiffness=K_SHAFT):
    """Engine to road, inertia - compliance - inertia throughout."""
    s = System()
    throttle = s.add(
        Step(step_time=0.5, initial_value=0.06, step_value=1.0, name="throttle")
    )
    engine = s.add(EngineMap(friction=25.0, tau=0.15, name="engine"))
    j_e = s.add(RotationalInertia(inertia=J_ENGINE, omega0=IDLE, n_ports=2, name="Je"))
    converter = s.add(TorqueConverter(name="converter"))
    gearbox = s.add(Gear(ratio=GEAR_1, efficiency=0.97, name="gearbox"))
    j_t = s.add(RotationalInertia(inertia=j_trans, n_ports=2, name="Jt"))
    halfshaft = s.add(
        TorsionalSpring(stiffness=stiffness, damping=C_SHAFT, name="halfshaft")
    )
    final = s.add(FinalDrive(ratio=FINAL, efficiency=0.97, name="final"))
    j_w = s.add(RotationalInertia(inertia=J_WHEEL, n_ports=2, name="Jw"))
    road = s.add(RoadLoad(name="road"))

    # every torque port of RotationalInertia ADDS, so a load is wired in
    # through a negating Sum rather than by remembering a sign convention
    less_pump = s.add(Sum(signs="-", name="-pump"))
    less_shaft = s.add(Sum(signs="-", name="-shaft"))
    less_road = s.add(Sum(signs="-", name="-road"))

    s.connect(throttle, 0, engine, 0)
    s.connect(j_e, 0, engine, 1)  # the map needs its own speed
    s.connect(engine, 0, j_e, 0)
    s.connect(converter, 0, less_pump, 0)
    s.connect(less_pump, 0, j_e, 1)  # the pump drags on the engine

    s.connect(j_e, 0, converter, 0)  # pump speed
    s.connect(gearbox, 1, converter, 1)  # turbine speed, back from the gear
    s.connect(converter, 1, gearbox, 0)  # turbine torque, into the gear
    s.connect(j_t, 0, gearbox, 1)  # and the gear needs its output speed

    s.connect(gearbox, 0, j_t, 0)
    s.connect(halfshaft, 0, less_shaft, 0)
    s.connect(less_shaft, 0, j_t, 1)

    s.connect(j_t, 0, halfshaft, 0)
    s.connect(final, 1, halfshaft, 1)
    s.connect(halfshaft, 0, final, 0)
    s.connect(j_w, 0, final, 1)

    s.connect(final, 0, j_w, 0)
    s.connect(j_w, 0, road, 0)
    s.connect(road, 0, less_road, 0)
    s.connect(less_road, 0, j_w, 1)

    return s.compile(), dict(
        engine=engine,
        j_e=j_e,
        converter=converter,
        gearbox=gearbox,
        j_t=j_t,
        halfshaft=halfshaft,
        j_w=j_w,
        road=road,
    )


def algebraic_loops(system):
    return [step for step in system.eval_plan if isinstance(step, AlgebraicGroup)]


# ==============================================================================
# note 2: which way does reflect_inertia reflect?
# ==============================================================================
def geared_load(ratio, inertia, torque, t_final=1.0):
    """A torque driving `inertia` through a gear. Returns the INPUT-side
    speed, which is what an equivalent lumped inertia has to reproduce."""
    s = System()
    source = s.add(Constant(torque, name="tau"))
    gear = s.add(Gear(ratio=ratio, efficiency=1.0, name="gear"))
    load = s.add(RotationalInertia(inertia=inertia, n_ports=1, name="Jload"))
    s.connect(source, 0, gear, 0)
    s.connect(load, 0, gear, 1)
    s.connect(gear, 0, load, 0)
    s.compile()
    result = Simulator(s).run(t_start=0.0, t_final=t_final)
    return result.t, ratio * np.asarray(result[load])[0]


def lumped_equivalent(ratio, inertia, torque, t_final=1.0):
    """The same thing as one inertia, with the gear lumped away.

    **The reflection is `reflect_inertia(J, 1/ratio)`, not
    `reflect_inertia(J, ratio)`.** `ratio` is `omega_in / omega_out`, so
    a load on the OUTPUT side seen from the input divides by `ratio^2`;
    passing `ratio` multiplies instead and gives an answer two orders of
    magnitude wrong. The function scales by the square of whatever it is
    given, and does not know which side you meant -- so the caller has to.
    """
    equivalent = reflect_inertia(inertia, 1.0 / ratio)
    s = System()
    source = s.add(Constant(torque, name="tau"))
    lump = s.add(RotationalInertia(inertia=equivalent, n_ports=1, name="Jlump"))
    s.connect(source, 0, lump, 0)
    s.compile()
    result = Simulator(s).run(t_start=0.0, t_final=t_final)
    return equivalent, result.t, np.asarray(result[lump])[0]


def create_system_and_simulate(show_plot=False):
    # ---- 1. the chain is causal -------------------------------------------
    system, blocks = powertrain()
    loops = algebraic_loops(system)
    print("1. inertia - compliance - inertia needs no loop solver")
    print(
        f"   {len(system.blocks)} blocks, {system.total_num_states} states, "
        f"{len(loops)} algebraic groups"
    )
    assert not loops, f"unexpected algebraic loop: {loops}"

    # ---- 2. lumping a gear away -------------------------------------------
    ratio, inertia, torque = 3.0, 0.4, 20.0
    t_geared, w_geared = geared_load(ratio, inertia, torque)
    equivalent, t_lump, w_lump = lumped_equivalent(ratio, inertia, torque)
    lump_err = float(np.max(np.abs(np.interp(t_geared, t_lump, w_lump) - w_geared)))
    print("\n2. a gear plus a load is one lumped inertia")
    print(
        f"   J = {inertia} kg m^2 behind ratio {ratio} -> {equivalent:.4f} kg m^2 "
        f"at the input"
    )
    print(f"   max |speed difference| = {lump_err:.2e} rad/s")
    assert lump_err < 1e-9, f"the lumped inertia is not equivalent: {lump_err:.3g}"

    # ---- 3. the launch -----------------------------------------------------
    result = Simulator(system, method="RK45", rtol=1e-7, atol=1e-9).run(
        t_start=0.0, t_final=T_FINAL
    )
    omega_e = np.asarray(result[blocks["j_e"]])[0]
    converter_out = np.asarray(result[blocks["converter"]])
    tau_pump, tau_turbine = converter_out[0], converter_out[1]
    speed_ratio, torque_ratio = converter_out[2], converter_out[3]
    speed_kph = np.asarray(result[blocks["road"]])[1] * 3.6

    print("\n3. the torque converter during the launch")
    print(
        f"   at rest      speed ratio {speed_ratio[0]:.3f}, "
        f"torque ratio {torque_ratio[0]:.2f}"
    )
    print(
        f"   at {T_FINAL:.0f} s      speed ratio {speed_ratio[-1]:.3f}, "
        f"torque ratio {torque_ratio[-1]:.2f}"
    )
    print(
        f"   engine {omega_e[0] * RPM:.0f} -> {omega_e.max() * RPM:.0f} rpm, "
        f"road speed 0 -> {speed_kph[-1]:.0f} km/h"
    )
    assert torque_ratio[0] > 1.9, "a stalled converter should nearly double the torque"
    assert torque_ratio[-1] < 1.1, "past the coupling point it should be 1:1"
    assert speed_ratio[0] < 0.01 and speed_ratio[-1] > 0.8

    # ---- 4. the gearbox conserves power, less its efficiency ---------------
    omega_turbine = GEAR_1 * np.asarray(result[blocks["j_t"]])[0]
    power_in = tau_turbine * omega_turbine
    gearbox_out = np.asarray(result[blocks["gearbox"]])
    power_out = gearbox_out[0] * np.asarray(result[blocks["j_t"]])[0]
    driving = power_in > 1.0  # only where power actually flows
    ratio_measured = float(np.median(power_out[driving] / power_in[driving]))
    print("\n4. the gear is a transformer, not a source")
    print(f"   power out / power in = {ratio_measured:.4f}  (efficiency 0.97)")
    assert abs(ratio_measured - 0.97) < 1e-6

    # ---- 5. what a small inertia next to a stiff shaft costs ---------------
    print("\n5. the step count tracks the fastest mode, sqrt(k/J)")
    print("      Jt        mode     steps    wall")
    modes, steps = [], []
    for j_trans in SHAFT_INERTIAS:
        stiff_system, _ = powertrain(j_trans=j_trans)
        started = time.perf_counter()
        stiff = Simulator(stiff_system, method="RK45", rtol=1e-7, atol=1e-9).run(
            t_start=0.0, t_final=1.5
        )
        wall = time.perf_counter() - started
        mode = np.sqrt(K_SHAFT / j_trans) / (2 * np.pi)
        modes.append(mode)
        steps.append(len(stiff.t))
        print(
            f"   {j_trans:5.2f} kg m^2  {mode:5.1f} Hz  {len(stiff.t):6}  {wall:5.2f} s"
        )
    # the claim: halving the inertia raises the mode by sqrt(2) and the
    # step count with it. A model whose cost did NOT follow the mode would
    # mean the steps were being set by something else entirely.
    assert steps[-1] > steps[0], (
        f"step count did not follow the mode: {steps} for modes "
        f"{[round(m, 1) for m in modes]}"
    )

    _plot(
        result,
        omega_e,
        speed_kph,
        speed_ratio,
        torque_ratio,
        tau_pump,
        tau_turbine,
        modes,
        steps,
        show_plot=show_plot,
    )
    return result, blocks


def _plot(
    result,
    omega_e,
    speed_kph,
    speed_ratio,
    torque_ratio,
    tau_pump,
    tau_turbine,
    modes,
    steps,
    show_plot=False,
):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not available -- skipping the plot")
        return

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.9))
    fig.suptitle("An automatic driveline launching: engine, converter, road")

    ax = axes[0]
    ax.plot(result.t, omega_e * RPM, lw=2, label="engine")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("engine speed [rpm]")
    ax2 = ax.twinx()
    ax2.plot(result.t, speed_kph, "r--", lw=1.6, label="road speed")
    ax2.set_ylabel("road speed [km/h]", color="r")
    ax.set_title("1. engine flares, then the\ncar catches up", fontsize=9)

    ax = axes[1]
    ax.plot(result.t, speed_ratio, lw=2, label="speed ratio")
    ax.plot(result.t, torque_ratio, lw=2, label="torque ratio")
    ax.axhline(1.0, color="0.7", lw=0.8)
    ax.set_xlabel("t [s]")
    ax.set_title("2. ~2:1 torque at stall,\n1:1 past coupling", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(result.t, tau_pump, lw=2, label="pump (on the engine)")
    ax.plot(result.t, tau_turbine, lw=2, label="turbine (to the gearbox)")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("torque [N m]")
    ax.set_title("3. the converter multiplies\nwhile it slips", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[3]
    ax.plot(modes, steps, "o-", lw=2)
    ax.set_xlabel("fastest mode, sqrt(k/J) [Hz]")
    ax.set_ylabel("solver steps for 1.5 s")
    ax.set_title("4. a small inertia next to a\nstiff shaft costs steps", fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"\nplot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
