"""
Example 02 -- Pure pursuit: one tuning knob, and the error it cannot fix
=======================================================================

# THE MODEL
    A differential-drive robot tracking a straight path:

        [DifferentialDrive] --pose--> [PurePursuit] --v, omega-->
              ^                                                 |
              '-------------- [ToWheels] <----------------------'

    `PurePursuit` aims at a goal point one `lookahead` ahead on the path
    and returns the speed and turn rate that would arc onto it.
    `ToWheels` converts that into the two wheel speeds the chassis wants,

        omega_R = (v + omega W/2) / r      omega_L = (v - omega W/2) / r

    which is the inverse of what `DifferentialDrive` does going the other
    way.

# WHY IT MATTERS
    Pure pursuit is GEOMETRY, not control. It has one parameter and no
    memory, and both facts show up in the numbers here.

    **The lookahead is the entire tuning.** Verification 2 sweeps it and
    the trade is monotone in both directions: a short lookahead converges
    onto the path in a third of a metre and costs an RMS turn rate of
    ~1 rad/s; a long one is sixty times gentler and takes six metres.
    There is no setting that is good at both, because it is one number
    buying two things.

    **There is no integral action.** Verification 3 gives the right wheel
    a 1% scale error -- a slightly worn tyre -- on a path the robot starts
    exactly on. It settles a fixed distance off the path and stays there
    for as long as you run it. The offset is proportional to the error
    and the tracker never removes it, because a geometric law has nothing
    to accumulate. A steady crosswind would do the same.

    And the chassis is KINEMATIC: no mass, no wheel slip, no motor. A
    commanded wheel speed is achieved instantly. That is the right model
    for path geometry and the wrong one for traction -- see
    `khimsim.robotics`' module docstring for where to go instead.

# HOW IT IS SOLVED
    Nothing implicit: the chassis integrates its pose from wheel speeds,
    and its outputs come from that state, so the obvious feedback -- pose
    into the tracker, wheels back into the chassis -- closes with no
    algebraic loop to solve.

# VERIFICATION
    1. The compiled diagram contains no algebraic group.
    2. Sweeping the lookahead, settling distance rises and control effort
       falls, monotonically. One knob, two things.
    3. A 1% wheel scale error produces a STANDING offset, constant to
       five decimal places over the second half of the run, and
       proportional to the error: 1% gives 0.010 m, 5% gives 0.049 m.
    4. Starting half a metre off the path, the robot converges onto it
       and stays -- which is only true because the goal point is chosen
       by searching forward from the nearest point on the path. Scanning
       the path in array order instead picks a point already passed, and
       the robot turns around; that used to be this block's behaviour.
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Block, Simulator, System
from khimsim.core import AlgebraicGroup
from khimsim.robotics import DifferentialDrive, PurePursuit

WHEEL_RADIUS = 0.1  # m
TRACK_WIDTH = 0.5  # m
SPEED = 0.5  # m/s, pure pursuit commands a constant one
PATH_LENGTH = 18.0  # m
T_FINAL = 40.0  # s -- long enough to cover the path at SPEED
LOOKAHEADS = (0.3, 0.5, 1.0, 2.0, 3.0)
NOMINAL_LOOKAHEAD = 1.0
START_OFFSET = -0.5  # m off the path, to have something to converge from
WHEEL_ERRORS = (1.00, 1.01, 1.02, 1.05)
LATE = 8.0  # m along the path: past any transient


def straight_path(length=PATH_LENGTH, points=181):
    return np.array([[x, 0.0] for x in np.linspace(0.0, length, points)])


class ToWheels(Block):
    """Turn (v, omega) into the two wheel speeds.

        omega_R = (v + omega W / 2) / r
        omega_L = (v - omega W / 2) / r

    `right_scale` multiplies the right wheel only, which is how a worn
    tyre or a miscalibrated encoder shows up: the robot believes it is
    driving straight and is not.
    """

    def __init__(
        self, radius=WHEEL_RADIUS, width=TRACK_WIDTH, right_scale=1.0, name=None
    ):
        self.radius = float(radius)
        self.width = float(width)
        self.right_scale = float(right_scale)
        super().__init__(
            num_inputs=2,
            num_outputs=2,
            name=name,
            inputs=[("v", "m/s"), ("omega", "rad/s")],
            outputs=[("omega_R", "rad/s"), ("omega_L", "rad/s")],
        )

    def output(self, t, u):
        speed, turn = float(u[0]), float(u[1])
        half = self.width / 2.0
        return np.array(
            [
                (speed + turn * half) / self.radius * self.right_scale,
                (speed - turn * half) / self.radius,
            ]
        )


def tracker(
    lookahead=NOMINAL_LOOKAHEAD, start_offset=0.0, right_scale=1.0, t_final=T_FINAL
):
    s = System()
    robot = s.add(
        DifferentialDrive(
            radius=WHEEL_RADIUS,
            width=TRACK_WIDTH,
            x0=[0.0, start_offset, 0.0],
            name="robot",
        )
    )
    guidance = s.add(
        PurePursuit(
            path=straight_path(), lookahead=lookahead, v_const=SPEED, name="pursuit"
        )
    )
    wheels = s.add(ToWheels(right_scale=right_scale, name="wheels"))

    for port in range(3):  # pose: x, y, theta
        s.connect(robot, port, guidance, port)
    s.connect(guidance, 0, wheels, 0)
    s.connect(guidance, 1, wheels, 1)
    s.connect(wheels, 0, robot, 0)
    s.connect(wheels, 1, robot, 1)
    system = s.compile()

    result = Simulator(system).run(t_start=0.0, t_final=t_final, dt_max=0.05)
    loops = [step for step in system.eval_plan if isinstance(step, AlgebraicGroup)]
    return result, robot, guidance, loops


def create_system_and_simulate(show_plot=False):
    # ---- 1. the loop closes without a loop solver ---------------------------
    result, robot, guidance, loops = tracker(start_offset=START_OFFSET)
    pose = np.asarray(result[robot])
    print("1. pose -> tracker -> wheels -> pose, and nothing to iterate")
    print(
        f"   {len(loops)} algebraic group(s): the chassis reports its own state, "
        f"so the cycle is broken by an integrator"
    )
    assert not loops, f"unexpected algebraic loop: {loops}"

    # ---- 4. (checked first, since everything else assumes it) ---------------
    converged = float(abs(pose[1][-1]))
    print(
        f"\n2. from {abs(START_OFFSET)} m off the path, it converges to "
        f"{converged:.5f} m and stays"
    )
    assert converged < 0.01, f"the robot did not reach the path: {converged:.4g} m"
    assert pose[0][-1] > PATH_LENGTH / 2, "the robot did not travel down the path"

    # ---- 2. one knob, two things -------------------------------------------
    print("\n3. the lookahead is the whole tuning")
    print("     Ld     settling distance    RMS turn rate")
    sweep = []
    for lookahead in LOOKAHEADS:
        run, run_robot, run_guidance, _ = tracker(
            lookahead=lookahead, start_offset=START_OFFSET, t_final=25.0
        )
        run_pose = np.asarray(run[run_robot])
        turn = np.asarray(run[run_guidance])[1]
        on_path = np.abs(run_pose[1]) < 0.05
        distance = float(run_pose[0][np.argmax(on_path)]) if on_path.any() else np.nan
        effort = float(np.sqrt(np.mean(turn**2)))
        sweep.append((lookahead, distance, effort))
        print(f"   {lookahead:5.1f}   {distance:14.2f} m   {effort:12.4f} rad/s")
    distances = [d for _, d, _ in sweep]
    efforts = [e for _, _, e in sweep]
    assert all(np.diff(distances) > 0), f"settling distance should rise: {distances}"
    assert all(np.diff(efforts) < 0), f"control effort should fall: {efforts}"
    print(
        f"   -> {distances[-1] / distances[0]:.0f}x the settling distance buys "
        f"{efforts[0] / efforts[-1]:.0f}x less steering"
    )

    # ---- 3. what geometry cannot fix ---------------------------------------
    print("\n4. a worn right tyre, on a path the robot starts exactly on")
    offsets = []
    for scale in WHEEL_ERRORS:
        run, run_robot, _, _ = tracker(right_scale=scale)
        run_pose = np.asarray(run[run_robot])
        late = run_pose[0] > LATE
        offset = float(np.mean(run_pose[1][late]))
        spread = float(np.std(run_pose[1][late]))
        offsets.append((scale, offset, spread))
        print(
            f"   right wheel x{scale:.2f} -> standing offset {offset:+.4f} m "
            f"(varies by {spread:.5f} m over the last {PATH_LENGTH - LATE:.0f} m)"
        )
    assert offsets[0][1] == 0.0, "no error should mean no offset"
    for scale, offset, spread in offsets[1:]:
        assert spread < 1e-4, "the offset should be STANDING, not decaying"
        # proportional: 1% -> ~0.010 m
        assert abs(offset / (scale - 1.0) - 1.0) < 0.05, (
            f"offset {offset:.4f} m is not proportional to a {scale - 1:.0%} error"
        )
    print("   the offset is proportional to the error and never decays: there is")
    print("   no integral term, and a geometric law has nothing to accumulate.")

    _plot(result, pose, sweep, offsets, show_plot=show_plot)
    return sweep, offsets


def _plot(result, pose, sweep, offsets, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not available -- skipping the plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    fig.suptitle("Pure pursuit: geometry, one knob, and no memory")

    ax = axes[0]
    path = straight_path()
    ax.plot(path[:, 0], path[:, 1], "k--", lw=1, label="path")
    for lookahead in (0.3, 1.0, 3.0):
        run, run_robot, _, _ = tracker(
            lookahead=lookahead, start_offset=START_OFFSET, t_final=25.0
        )
        p = np.asarray(run[run_robot])
        ax.plot(p[0], p[1], lw=1.6, label=f"Ld = {lookahead}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.7, 0.3)
    ax.set_title("1. converging onto the path", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot([d for _, d, _ in sweep], [e for _, _, e in sweep], "o-", lw=2)
    for lookahead, distance, effort in sweep:
        ax.annotate(
            f"{lookahead}",
            (distance, effort),
            fontsize=7,
            textcoords="offset points",
            xytext=(5, 4),
        )
    ax.set_yscale("log")
    ax.set_xlabel("settling distance [m]")
    ax.set_ylabel("RMS turn rate [rad/s]")
    ax.set_title("2. one knob buys two things,\nlabelled by lookahead", fontsize=9)
    ax.grid(alpha=0.3, which="both")

    ax = axes[2]
    ax.plot(
        [100 * (s - 1) for s, _, _ in offsets], [o for _, o, _ in offsets], "o-", lw=2
    )
    ax.set_xlabel("right wheel scale error [%]")
    ax.set_ylabel("standing offset [m]")
    ax.set_title("3. no integral action:\nthe error just stays", fontsize=9)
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
