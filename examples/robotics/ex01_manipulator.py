"""
Example 01 -- A robot arm from URDF, and why the loop belongs in the model
=========================================================================

# THE MODEL
    A three-link arm loaded from a URDF string, driven along a joint-space
    trajectory by a computed-torque controller:

        JointTrajectory -> (q*, qd*, qdd*)
                              |
                              v
        tau = M(q)(qdd* + Kd e' + Kp e) + C(q,qd) + G(q)   ->  Manipulator

    The rigid-body terms come straight off the imported model:
    `mass_matrix`, `velocity_product` and `gravity_torque` are all the same
    recursive Newton-Euler pass, so the controller's idea of the plant and
    the plant itself cannot disagree.

# WHY IT MATTERS
    Computed torque is exact on paper: cancel the nonlinearities and the
    tracking error obeys a linear second-order equation with whatever
    poles you chose. Everything interesting is in what breaks that. Here
    the same controller is run three ways -- perfect model, a 30% payload
    the controller does not know about, and a controller sampled at 50 Hz
    instead of continuously -- and the last two are where a real arm lives.

    That third case is the argument for having the dynamics inside a
    hybrid simulator at all. A discrete controller on a `PeriodicClock`
    driving a continuous plant is one diagram here; the zero-order hold
    and its phase lag are simulated, not assumed away. Pinocchio computes
    M(q) faster than this ever will, and gives you no way to ask that
    question.

# HOW IT IS SOLVED
    `load_urdf` builds a `RigidBodyTree`; `Manipulator` wraps it as a block
    whose output is a pure function of its state, so the feedback path
    closes with no algebraic loop. The sampled controller is a second block
    bound to a `PeriodicClock`, and the engine interleaves the two.

# VERIFICATION
    1. The imported model reproduces the closed-form two-link mass matrix
       and gravity torque (checked in the tests); here we check the arm is
       held exactly still by its own gravity torque.
    2. The passive arm conserves energy to ~1e-9 relative.
    3. Continuous computed torque tracks the trajectory to well under a
       milliradian.
    4. An unmodelled payload leaves a bounded steady error, and sampling
       the controller at 50 Hz costs an order of magnitude more error than
       running it continuously.
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Block, Constant, PeriodicClock, Simulator, System
from khimsim.core import AlgebraicGroup
from khimsim.manipulator import JointTrajectory, Manipulator, load_urdf

URDF = """<?xml version="1.0"?>
<robot name="arm3">
  <link name="base"/>
  <link name="upper"><inertial><origin xyz="0 0 0.15"/><mass value="3"/>
    <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.04" iyz="0" izz="0.02"/></inertial></link>
  <link name="fore"><inertial><origin xyz="0.2 0 0"/><mass value="2"/>
    <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.06"/></inertial></link>
  <link name="hand"><inertial><origin xyz="0.15 0 0.02"/><mass value="1"/>
    <inertia ixx="0.008" ixy="0.001" ixz="0" iyy="0.02" iyz="0" izz="0.02"/>
    </inertial></link>
  <joint name="pan" type="revolute">
    <parent link="base"/><child link="upper"/><origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="150" velocity="3"/></joint>
  <joint name="lift" type="revolute">
    <parent link="upper"/><child link="fore"/>
    <origin xyz="0 0 0.3" rpy="1.5707963 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" effort="150" velocity="3"/></joint>
  <joint name="elbow" type="revolute">
    <parent link="fore"/><child link="hand"/><origin xyz="0.4 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="60" velocity="3"/></joint>
</robot>
"""

WAYPOINTS = [[0.0, 0.0, 0.0], [1.2, 0.7, -0.9], [-0.6, 1.1, -0.3], [0.0, 0.2, 0.0]]
BREAKPOINTS = [0.5, 2.0, 3.5, 5.0]
KP, KD = 400.0, 40.0  # critically damped at 20 rad/s
T_FINAL = 6.0


class ComputedTorque(Block):
    """tau = M(q)(qdd* + Kd e' + Kp e) + C(q, qd) qd + G(q).

    `plant_tree` is the model the CONTROLLER believes in; the arm it drives
    may be a different one, which is how the payload case below is set up.
    """

    def __init__(self, tree, Kp=KP, Kd=KD, dt=None, name=None):
        self.tree = tree
        self.Kp, self.Kd = float(Kp), float(Kd)
        n = tree.num_joints
        self.n = n
        super().__init__(
            num_inputs=5 * n,  # q*, qd*, qdd*, q, qd
            num_outputs=n,
            num_discrete=n if dt else 0,
            name=name,
            outputs=[(f"tau_{nm}", "Nm") for nm in tree.joint_names],
        )
        self.held = np.zeros(n)
        if dt:
            self.clock = PeriodicClock(period=dt, name=f"{name or 'ctrl'}_clock")
            self.clock.bind(self)

    def torque(self, u):
        n = self.n
        u = np.asarray(u, dtype=float)
        q_ref, qd_ref, qdd_ref, q, qd = (u[i * n : (i + 1) * n] for i in range(5))
        commanded = qdd_ref + self.Kd * (qd_ref - qd) + self.Kp * (q_ref - q)
        return (
            self.tree.mass_matrix(q) @ commanded
            + self.tree.velocity_product(q, qd)
            + self.tree.gravity_torque(q)
        )

    def update(self, t, u):
        """Only reached when a clock is attached: sample and hold."""
        self.held = self.torque(u)

    def output(self, t, u):
        return self.held if self.clock is not None else self.torque(u)


def build(controller_tree, plant_tree, dt=None, q0=None):
    """Wire trajectory -> controller -> arm, with the state fed back."""
    system = System()
    plan = JointTrajectory(WAYPOINTS, BREAKPOINTS, method="quintic", name="plan")
    arm = Manipulator(plant_tree, q0=q0 or WAYPOINTS[0], name="arm")
    controller = ComputedTorque(controller_tree, dt=dt, name="ctrl")
    for block in (plan, arm, controller):
        system.add(block)

    n = plant_tree.num_joints
    for i in range(3 * n):  # q*, qd*, qdd* straight off the trajectory
        system.connect(plan, i, controller, i)
    for i in range(2 * n):  # measured q and qd
        system.connect(arm, i, controller, 3 * n + i)
    for i in range(n):
        system.connect(controller, i, arm, i)
    system.compile()
    return system, plan, arm, controller


def tracking_error(system, plan, arm):
    res = Simulator(system).run(0.0, T_FINAL, dt_max=0.005)
    out = np.asarray(res[arm])
    reference = np.array([plan.sample(t)[0] for t in res.t]).T
    return res, out, np.abs(out[: plan.num_joints] - reference)


def create_system_and_simulate(show_plot=False):
    tree = load_urdf(URDF)
    print(tree.describe())

    # ---- 1. the diagram is loop-free, and gravity holds it still ---------
    system, plan, arm, _ = build(tree, tree)
    loops = [s for s in system.eval_plan if isinstance(s, AlgebraicGroup)]
    print(
        f"\nblocks: {len(system.blocks)}, connections: {len(system.connections)}, "
        f"algebraic loops: {len(loops)}"
    )
    assert not loops

    q_hold = [0.5, 0.4, -0.3]
    held_system = System()
    held_arm = Manipulator(tree, q0=q_hold, name="held")
    source = Constant(value=list(tree.gravity_torque(q_hold)), name="tau_g")
    held_system.add(source)
    held_system.add(held_arm)
    for i in range(3):
        held_system.connect(source, i, held_arm, i)
    held_system.compile()
    res_hold = Simulator(held_system, rtol=1e-10, atol=1e-12).run(0.0, 3.0, dt_max=0.02)
    drift = np.max(
        np.abs(np.asarray(res_hold[held_arm])[:3] - np.array(q_hold)[:, None])
    )
    print(f"gravity compensation: max joint drift over 3 s = {drift:.2e} rad")
    assert drift < 1e-6

    # ---- 2. the passive arm conserves energy ----------------------------
    passive = System()
    free = Manipulator(tree, q0=[0.3, 0.5, -0.4], name="free")
    zero = Constant(value=[0.0, 0.0, 0.0], name="zero")
    passive.add(zero)
    passive.add(free)
    for i in range(3):
        passive.connect(zero, i, free, i)
    passive.compile()
    res_free = Simulator(passive, rtol=1e-10, atol=1e-12).run(0.0, 4.0, dt_max=0.02)
    out_free = np.asarray(res_free[free])
    energy = np.array([free.energy(out_free[:6, i]) for i in range(out_free.shape[1])])
    relative = np.max(np.abs(energy - energy[0])) / abs(energy[0])
    print(f"passive arm: energy drift = {relative:.2e} relative over 4 s")
    assert relative < 1e-7

    # ---- 3 & 4. computed torque, and the two things that break it -------
    print("\ncomputed torque tracking (max joint error over the move)")
    cases = {}

    res, out, error = tracking_error(*build(tree, tree)[:3])
    cases["exact model, continuous"] = (res, out, error)

    # a payload the controller has not been told about
    heavy = load_urdf(URDF)
    heavy.links["hand"].mass *= 1.3
    res_h, out_h, error_h = tracking_error(*build(tree, heavy)[:3])
    cases["30% payload, continuous"] = (res_h, out_h, error_h)

    # the same exact model, but the controller only runs at 50 Hz
    res_d, out_d, error_d = tracking_error(*build(tree, tree, dt=0.02)[:3])
    cases["exact model, 50 Hz"] = (res_d, out_d, error_d)

    for label, (_, _, err) in cases.items():
        print(f"  {label:<26} {err.max():.3e} rad")

    exact = cases["exact model, continuous"][2].max()
    payload = cases["30% payload, continuous"][2].max()
    sampled = cases["exact model, 50 Hz"][2].max()
    # with the true dynamics cancelled, only the integrator tolerance is left
    assert exact < 1e-5, "cancelling the true dynamics should track essentially exactly"
    assert payload > 1e-3, "an unmodelled payload must cost real error"
    assert sampled > 1e-4, "and so must sampling the controller"
    assert payload < 0.2 and sampled < 0.2, "but both stay bounded and stable"

    _plot(cases, plan, show_plot)
    print("\n-- all assertions passed --")


def _plot(cases, plan, show_plot=False):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping the plot")
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.3))
    fig.suptitle("A URDF arm under computed torque, and the two things that break it")

    res, out, _ = cases["exact model, continuous"]
    grid = np.linspace(0.0, res.t[-1], 400)
    for j, name in enumerate(("pan", "lift", "elbow")):
        line = ax1.plot(res.t, out[j], lw=1.6, label=name)[0]
        ax1.plot(
            grid,
            [plan.sample(t)[0][j] for t in grid],
            ":",
            lw=1.2,
            color=line.get_color(),
        )
    ax1.set_xlabel("t [s]")
    ax1.set_ylabel("joint angle [rad]")
    ax1.set_title("1. tracking the plan\n(dotted = reference)", fontsize=9)
    ax1.legend(fontsize=8)

    for label, (res_c, _, err) in cases.items():
        ax2.semilogy(res_c.t, np.maximum(err.max(axis=0), 1e-12), lw=1.4, label=label)
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("worst joint error [rad]")
    ax2.set_title("2. what the error costs", fontsize=9)
    ax2.legend(fontsize=7)

    res_e, out_e, _ = cases["exact model, continuous"]
    ax3.plot(out_e[6], out_e[7], lw=1.5)
    ax3.plot(out_e[6, 0], out_e[7, 0], "o", ms=7, label="start")
    ax3.plot(out_e[6, -1], out_e[7, -1], "s", ms=7, label="end")
    ax3.set_xlabel("x [m]")
    ax3.set_ylabel("y [m]")
    ax3.set_title("3. end-effector path (plan view)", fontsize=9)
    ax3.legend(fontsize=8)
    ax3.set_aspect("equal", adjustable="datalim")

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
