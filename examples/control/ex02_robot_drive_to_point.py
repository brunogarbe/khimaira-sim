"""
Example 07 -- Mobile robot driving to a point (unicycle model)
==============================================================

THE MODEL
    The unicycle (differential-drive) kinematic model:

        dx/dt     = v cos(theta)
        dy/dt     = v sin(theta)
        dtheta/dt = omega

    with the classic "go-to-goal" polar-coordinate control law
    (Aicardi et al. / Siegwart's textbook):

        rho   = distance to goal
        alpha = heading error to the goal bearing, wrapped to (-pi, pi]
        v     = k_rho * rho
        omega = k_alpha * alpha        (convergent for k_alpha > k_rho > 0)

WHY IT MATTERS
    This is the standard entry point to mobile robotics: a NONLINEAR,
    non-holonomic plant (the robot cannot move sideways) in closed loop
    with a nonlinear controller. It also demonstrates the block-diagram
    pattern for any plant/controller pair: the robot block's output map
    ignores u (pure state read-out), so the feedback loop is legal without
    any algebraic-loop machinery.

HOW IT IS SOLVED
    Two custom blocks: Unicycle (3 states) and GoToPoint (stateless,
    direct feedthrough). Wiring: robot pose -> controller -> (v, omega)
    -> robot. solve_ivp integrates the smooth closed loop.

VERIFICATION (analytic)
    Case A -- start aligned with the goal (alpha(0) = 0): then omega = 0
    forever, the motion is a straight line and

        d rho/dt = -k_rho * rho   =>   rho(t) = rho0 * e^(-k_rho t)

    an exact exponential we assert pointwise (and the straight-line
    positions x(t), y(t) with it).
    Case B -- start badly misaligned: Lyapunov theory guarantees
    convergence (rho -> 0); we assert the final distance is ~0.
"""
import os
import numpy as np
from khimsim import Block, System, Simulator


class Unicycle(Block):
    def __init__(self, x0=0.0, y0=0.0, th0=0.0, name="robot"):
        super().__init__(num_inputs=2, num_outputs=3, num_states=3, name=name,
                         inputs=[("v", "m/s"), ("omega", "rad/s")],
                         outputs=[("x", "m"), ("y", "m"), ("theta", "rad")],
                         states=[("x", "m"), ("y", "m"), ("theta", "rad")])
        self.x0 = np.array([x0, y0, th0])

    def derivative(self, t, x, u):
        v, w = u
        return np.array([v * np.cos(x[2]), v * np.sin(x[2]), w])

    def output(self, t, x):        # no u: breaks the feedthrough loop
        return x


class GoToPoint(Block):
    def __init__(self, gx, gy, k_rho=1.0, k_alpha=3.0, name="controller"):
        self.gx, self.gy = gx, gy
        self.k_rho, self.k_alpha = k_rho, k_alpha
        super().__init__(num_inputs=3, num_outputs=2, name=name,
                         inputs=[("x", "m"), ("y", "m"), ("theta", "rad")],
                         outputs=[("v", "m/s"), ("omega", "rad/s")])

    def output(self, t, u):
        dx, dy = self.gx - u[0], self.gy - u[1]
        rho = np.hypot(dx, dy)
        alpha = (np.arctan2(dy, dx) - u[2] + np.pi) % (2 * np.pi) - np.pi
        return np.array([self.k_rho * rho, self.k_alpha * alpha])


def out_idx(sys, blk, port=0):
    return sys.blocks_spec[blk].output_index[port]


def run_case(th0, k_rho, k_alpha, t_final):
    gx, gy = 3.0, 4.0
    sys = System()
    robot = sys.add(Unicycle(0.0, 0.0, th0))
    ctl = sys.add(GoToPoint(gx, gy, k_rho, k_alpha))
    for i in range(3):
        sys.connect(robot, i, ctl, i)
    sys.connect(ctl, 0, robot, 0)
    sys.connect(ctl, 1, robot, 1)
    t, y = Simulator(sys).run(0.0, t_final, dt_max=0.01)
    px = y[out_idx(sys, robot, 0), :]
    py = y[out_idx(sys, robot, 1), :]
    rho = np.hypot(gx - px, gy - py)
    return t, px, py, rho


def main():
    gx, gy = 3.0, 4.0
    rho0 = np.hypot(gx, gy)                 # = 5
    k_rho = 1.0

    # ---- Case A: aligned start => exact exponential approach --------------
    th_aligned = np.arctan2(gy, gx)
    t, px, py, rho = run_case(th_aligned, k_rho, 3.0, 8.0)
    rho_exact = rho0 * np.exp(-k_rho * t)

    err = np.max(np.abs(rho - rho_exact))
    print(f"aligned case: max |rho - rho0 e^-kt| = {err:.3e}")
    assert err < 1e-5, "distance must decay as an exact exponential when aligned"

    # straight line: positions are the same exponential projected on the bearing
    err_xy = np.max(np.abs(px - (gx / rho0) * (rho0 - rho_exact)))
    assert err_xy < 1e-5, "path must be a straight line when aligned"

    # ---- Case B: misaligned start => convergence (Lyapunov result) --------
    t2, px2, py2, rho2 = run_case(th_aligned + 2.0, k_rho, 3.0, 14.0)
    print(f"misaligned case: final distance = {rho2[-1]:.2e}")
    assert rho2[-1] < 1e-3 * rho0, "controller failed to reach the goal"

    _plot(px, py, px2, py2, gx, gy)
    print("ex07 OK -- all assertions passed")


def _plot(px, py, px2, py2, gx, gy):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(px, py, label="aligned start (straight line)")
    plt.plot(px2, py2, label="misaligned start (curved approach)")
    plt.plot([gx], [gy], "r*", ms=14, label="goal")
    plt.plot([0], [0], "ko", label="start")
    plt.axis("equal"); plt.xlabel("x [m]"); plt.ylabel("y [m]"); plt.legend()
    plt.title("Unicycle robot driving to a point")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex07_robot_drive_to_point.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
