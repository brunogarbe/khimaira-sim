"""
Example 01 -- Tank level control, and the two things that make it work
======================================================================

# THE MODEL
    The smallest complete process control problem: a vessel, an inlet
    control valve, an outlet valve as the disturbance, and a PI
    controller holding the level.

        setpoint -> [PI] -> [clamp] -> [inlet valve] -> [Tank]
                                       [outlet valve] <-'
                       ^                                 |
                       '--------- level -----------------'

    The outlet valve is driven by the tank's own head pressure, so the
    disturbance is not a fixed flow: it rises with level, which is what
    makes a real tank partly self-regulating.

# WHY IT MATTERS
    Two features of the blocks carry the whole example, and both would be
    easy to leave out of a model written from the equations alone.

    **The tank clamps at empty and at full.** A level integrated past
    zero goes negative, and the very next thing that happens is a valve
    taking `sqrt(head)` of a negative number and returning NaN, which
    takes the run with it. That failure is silent and it looks like a
    solver problem. The clamp is what stops it, and `Tank` reports
    running dry and overflowing so a controller can act on them instead
    of finding out afterwards.

    **The valve has an inherent characteristic.** `equal_percentage`
    gives an equal *fractional* change in flow per unit of stem travel,
    which is what most flow loops use: the flow through a line rises
    less than linearly with valve opening because the line resistance
    rises with flow, and the characteristic is chosen to cancel that so
    the loop gain stays roughly constant across the range. A `linear`
    valve in the same loop is over-sensitive when nearly shut and sluggish
    when nearly open.

    The diagram also has no algebraic loop, despite the obvious feedback:
    level sets the head, the head drives the outlet, the outflow changes
    the level. `Tank`'s outputs come from its STATE, so there is no
    feedthrough to close the cycle -- the same reason `khimsim.hydraulics`
    and `khimsim.driveline` are causal by construction.

# HOW IT IS SOLVED
    Three states -- the level and the PI controller's two -- and an
    explicit solver.

    The controller is a plain `PIDController` with a `Saturation` on its
    output, because a valve cannot open more than fully. **That clamp
    does nothing about integral windup**, which is exactly the warning in
    `continuous.PIDController`'s docstring: the block cannot see the
    limit downstream of it. The gains here are gentle enough that the
    valve does not sit on its stop for long. A tuning that does would
    need the integral clamped or the saturation error fed back.

# VERIFICATION
    1. The compiled diagram contains no algebraic group.
    2. The loop reaches the setpoint, and at steady state inflow equals
       outflow -- the only way a level can be constant.
    3. Draining a tank with the inlet shut takes the level to exactly
       zero and leaves it there, with every signal finite. Without the
       clamp this is where the NaN would come from.
    4. The three valve characteristics have the shapes their names claim:
       linear is a straight line, quick-opening is concave (most of the
       flow early), equal-percentage is convex.
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import (
    Constant,
    PIDController,
    Saturation,
    Simulator,
    Step,
    Sum,
    System,
)
from khimsim.core import AlgebraicGroup
from khimsim.process import Tank, Valve

SUPPLY = 3.0e5  # Pa, header pressure upstream of the inlet valve
AREA = 1.0  # m^2
HEIGHT = 3.0  # m
LEVEL_0 = 0.5  # m
SETPOINT = 1.5  # m
CV_IN = 2.0e-4
CV_OUT = 1.0e-4
OUTLET_OPEN = 0.5  # the disturbance: outlet valve held half open

# 400 s looks settled on a plot and is not: the flows still differ by
# 0.1 L/s there, and the level is creeping. Settling is what makes
# assertion 2 mean anything, so the run is long enough for the imbalance
# to reach 1e-6 L/s.
T_FINAL = 1500.0
CHARACTERISTICS = ("linear", "equal_percentage", "quick_opening")


def level_loop(characteristic="equal_percentage", outlet_open=OUTLET_OPEN):
    """The controlled tank."""
    s = System()
    setpoint = s.add(
        Step(step_time=0.0, initial_value=SETPOINT, step_value=SETPOINT, name="sp")
    )
    error = s.add(Sum(signs="+-", name="error"))
    pid = s.add(PIDController(Kp=0.9, Ki=0.06, Kd=0.0, tau=1.0, name="pid"))
    # a valve cannot open more than fully -- see the note on windup above
    clamp = s.add(Saturation(limit_min=0.0, limit_max=1.0, name="clamp"))
    inlet = s.add(Valve(cv=CV_IN, characteristic=characteristic, name="inlet"))
    tank = s.add(Tank(area=AREA, height=HEIGHT, level0=LEVEL_0, name="tank"))
    outlet = s.add(Valve(cv=CV_OUT, characteristic="linear", name="outlet"))

    supply = s.add(Constant(SUPPLY, name="supply"))
    atmosphere = s.add(Constant(0.0, name="atmosphere"))
    outlet_cmd = s.add(Constant(outlet_open, name="outlet_cmd"))

    s.connect(setpoint, 0, error, 0)
    s.connect(tank, 0, error, 1)  # measured level
    s.connect(error, 0, pid, 0)
    s.connect(pid, 0, clamp, 0)
    s.connect(clamp, 0, inlet, 0)
    s.connect(supply, 0, inlet, 1)
    s.connect(atmosphere, 0, inlet, 2)
    s.connect(inlet, 0, tank, 0)

    s.connect(outlet_cmd, 0, outlet, 0)
    s.connect(tank, 2, outlet, 1)  # head pressure drives the outlet
    s.connect(atmosphere, 0, outlet, 2)
    s.connect(outlet, 0, tank, 1)

    return s.compile(), dict(
        tank=tank, inlet=inlet, outlet=outlet, pid=pid, clamp=clamp
    )


def draining_tank(cv=3.0e-4, level0=1.5):
    """Inlet shut, outlet wide open: the tank has to stop at empty."""
    s = System()
    tank = s.add(Tank(area=AREA, height=HEIGHT, level0=level0, name="tank"))
    outlet = s.add(Valve(cv=cv, characteristic="linear", name="outlet"))
    shut = s.add(Constant(0.0, name="no_inflow"))
    wide = s.add(Constant(1.0, name="wide_open"))
    s.connect(shut, 0, tank, 0)
    s.connect(wide, 0, outlet, 0)
    s.connect(tank, 2, outlet, 1)
    s.connect(shut, 0, outlet, 2)
    s.connect(outlet, 0, tank, 1)
    return s.compile(), tank, outlet


def create_system_and_simulate(show_plot=False):
    # ---- 1. causal by construction -----------------------------------------
    system, blocks = level_loop()
    loops = [step for step in system.eval_plan if isinstance(step, AlgebraicGroup)]
    print("1. level -> head -> outflow -> level, and still no loop to solve")
    print(
        f"   {len(system.blocks)} blocks, {system.total_num_states} states, "
        f"{len(loops)} algebraic groups"
    )
    assert not loops, f"unexpected algebraic loop: {loops}"

    # ---- 2. it controls ----------------------------------------------------
    result = Simulator(system).run(t_start=0.0, t_final=T_FINAL)
    level = np.asarray(result[blocks["tank"]])[0]
    inflow = np.asarray(result[blocks["inlet"]])[0]
    outflow = np.asarray(result[blocks["outlet"]])[0]
    # a single-output block records as a 1-D array, not (1, N)
    opening = np.asarray(result[blocks["clamp"]]).ravel()

    settled = float(level[-1])
    imbalance = float(abs(inflow[-1] - outflow[-1]))
    print("\n2. the loop holds the level")
    print(f"   {LEVEL_0:.2f} m -> {settled:.3f} m against a setpoint of {SETPOINT} m")
    print(f"   overshoot to {level.max():.3f} m")
    print(
        f"   at rest: in {inflow[-1] * 1e3:.3f} L/s, out {outflow[-1] * 1e3:.3f} L/s, "
        f"imbalance {imbalance * 1e3:.4f} L/s"
    )
    print(
        f"   valve ends at {opening[-1] * 100:.1f}% open "
        f"(max {opening.max() * 100:.1f}%)"
    )
    assert abs(settled - SETPOINT) < 0.02, f"level settled at {settled:.3f} m"
    # a constant level is exactly the statement that the flows balance
    assert imbalance < 1e-9, f"flows do not balance: {imbalance:.3e} m^3/s"

    # ---- 3. the clamp is load-bearing --------------------------------------
    drain_system, drain_tank, drain_valve = draining_tank()
    drained = Simulator(drain_system).run(t_start=0.0, t_final=600.0)
    drain_level = np.asarray(drained[drain_tank])[0]
    drain_flow = np.asarray(drained[drain_valve])[0]
    print("\n3. draining to empty, which is where the NaN would be")
    print(
        f"   level {drain_level[0]:.2f} -> {drain_level[-1]:.6f} m, "
        f"minimum {drain_level.min():.6f} m"
    )
    print(
        f"   every level and flow finite: "
        f"{np.all(np.isfinite(drain_level)) and np.all(np.isfinite(drain_flow))}"
    )
    assert drain_level.min() >= 0.0, "the level went negative"
    assert np.all(np.isfinite(drain_level)) and np.all(np.isfinite(drain_flow))
    assert drain_flow[-1] == 0.0, "an empty tank is still discharging"

    # ---- 4. the characteristics are what they claim ------------------------
    print("\n4. the three inherent characteristics")
    travel = np.linspace(0.0, 1.0, 201)
    curves = {}
    for characteristic in CHARACTERISTICS:
        valve = Valve(cv=CV_IN, characteristic=characteristic)
        curves[characteristic] = np.array(
            [valve.output(0.0, np.array([x, SUPPLY, 0.0]))[0] for x in travel]
        )
        half = float(np.interp(0.5, travel, curves[characteristic]))
        full = float(curves[characteristic][-1])
        print(
            f"   {characteristic:17} half travel gives {half / full * 100:5.1f}% "
            f"of full flow"
        )
    # concave, straight, convex -- measured as the flow at half travel
    linear_half = np.interp(0.5, travel, curves["linear"]) / curves["linear"][-1]
    quick_half = (
        np.interp(0.5, travel, curves["quick_opening"]) / curves["quick_opening"][-1]
    )
    equal_half = (
        np.interp(0.5, travel, curves["equal_percentage"])
        / curves["equal_percentage"][-1]
    )
    assert quick_half > linear_half > equal_half, (
        f"characteristics are not ordered as named: quick {quick_half:.3f}, "
        f"linear {linear_half:.3f}, equal% {equal_half:.3f}"
    )

    _plot(
        result,
        level,
        inflow,
        outflow,
        opening,
        drained,
        drain_level,
        travel,
        curves,
        show_plot=show_plot,
    )
    return result, blocks


def _plot(
    result,
    level,
    inflow,
    outflow,
    opening,
    drained,
    drain_level,
    travel,
    curves,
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
    fig.suptitle("Tank level control: the clamp and the valve characteristic")

    ax = axes[0]
    ax.plot(result.t, level, lw=2, label="level")
    ax.axhline(SETPOINT, color="r", ls="--", lw=1, label="setpoint")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("level [m]")
    ax.set_title("1. PI holds the level", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(result.t, inflow * 1e3, lw=2, label="inflow")
    ax.plot(result.t, outflow * 1e3, lw=2, label="outflow")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("flow [L/s]")
    ax.set_title("2. a constant level means\nthe flows balance", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(drained.t, drain_level, lw=2)
    ax.axhline(0.0, color="r", ls="--", lw=1)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("level [m]")
    ax.set_title("3. draining stops at empty,\nit does not go negative", fontsize=9)

    ax = axes[3]
    for characteristic in CHARACTERISTICS:
        ax.plot(travel, curves[characteristic] * 1e3, lw=2, label=characteristic)
    ax.set_xlabel("stem travel")
    ax.set_ylabel("flow [L/s]")
    ax.set_title("4. inherent characteristics", fontsize=9)
    ax.legend(fontsize=7)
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
