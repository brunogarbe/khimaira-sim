"""
Example 02 -- Mobile robot driving to a point (unicycle model)
==============================================================

# THE MODEL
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

# WHY IT MATTERS
    This is the standard entry point to mobile robotics: a NONLINEAR,
    non-holonomic plant (the robot cannot move sideways) in closed loop
    with a nonlinear controller. It also demonstrates the block-diagram
    pattern for any plant/controller pair: the robot block's output map
    ignores u (pure state read-out), so the feedback loop is legal without
    any algebraic-loop machinery.

# HOW IT IS SOLVED
    Two custom blocks: Unicycle (3 states) and GoToPoint (stateless,
    direct feedthrough). Wiring: robot pose -> controller -> (v, omega)
    -> robot. solve_ivp integrates the smooth closed loop.

# VERIFICATION (analytic)
    Case A -- start aligned with the goal (alpha(0) = 0): then omega = 0
    forever, the motion is a straight line and

        d rho/dt = -k_rho * rho   =>   rho(t) = rho0 * e^(-k_rho t)

    an exact exponential asserted pointwise (and the straight-line
    positions x(t), y(t) with it).
    Case B -- start badly misaligned: Lyapunov theory guarantees
    convergence (rho -> 0); the final distance must be ~0.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import Block, System, Simulator
from khimsim.auxiliar import check_signal_similarity


class Unicycle(Block):
        def __init__(self, x0=0.0, y0=0.0, th0=0.0, name="robot"):
                super().__init__(num_inputs=2, num_outputs=3, num_states=3,
                                 name=name,
                                 inputs=[("v", "m/s"), ("omega", "rad/s")],
                                 outputs=[("x", "m"), ("y", "m"),
                                          ("theta", "rad")],
                                 states=[("x", "m"), ("y", "m"),
                                         ("theta", "rad")])
                self.x0 = np.array([x0, y0, th0])

        def derivative(self, t, x, u):
                v, w = u
                return np.array([v * np.cos(x[2]), v * np.sin(x[2]), w])

        def output(self, t, x):          # no u: breaks the feedthrough loop
                return x


class GoToPoint(Block):
        def __init__(self, gx, gy, k_rho=1.0, k_alpha=3.0, name="controller"):
                self.gx, self.gy = gx, gy
                self.k_rho, self.k_alpha = k_rho, k_alpha
                super().__init__(num_inputs=3, num_outputs=2, name=name,
                                 inputs=[("x", "m"), ("y", "m"),
                                         ("theta", "rad")],
                                 outputs=[("v", "m/s"), ("omega", "rad/s")])

        def output(self, t, u):
                dx, dy = self.gx - u[0], self.gy - u[1]
                rho = np.hypot(dx, dy)
                alpha = (np.arctan2(dy, dx) - u[2] + np.pi) % (2 * np.pi) - np.pi
                return np.array([self.k_rho * rho, self.k_alpha * alpha])


def run_case(th0, k_rho, k_alpha, t_final):
        # Define the blocks
        gx, gy = 3.0, 4.0
        robot = Unicycle(0.0, 0.0, th0)
        ctl = GoToPoint(gx, gy, k_rho, k_alpha)

        # Create the system
        sys = System()
        sys.add(robot)
        sys.add(ctl)

        # Connect the blocks (pose -> controller -> velocity commands)
        for i in range(3):
                sys.connect(robot, i, ctl, i)
        sys.connect(ctl, 0, robot, 0)
        sys.connect(ctl, 1, robot, 1)

        # Run the simulation
        result = Simulator(sys).run(t_start=0.0, t_final=t_final, dt_max=0.01)
        px = result[robot[0]]
        py = result[robot[1]]
        rho = np.hypot(gx - px, gy - py)
        return result.t, px, py, rho


def create_system_and_simulate(show_plot=False):
        # Simulation Parameters
        gx, gy = 3.0, 4.0
        rho0 = np.hypot(gx, gy)                 # = 5
        k_rho = 1.0

        # Case A: aligned start => exact exponential approach
        th_aligned = np.arctan2(gy, gx)
        t, px, py, rho = run_case(th_aligned, k_rho, 3.0, 8.0)
        rho_exact = rho0 * np.exp(-k_rho * t)

        assert check_signal_similarity(t, rho, t, rho_exact, atol=1e-5), \
                "distance must decay as an exact exponential when aligned."

        # straight line: positions are the exponential projected on the bearing
        px_exact = (gx / rho0) * (rho0 - rho_exact)
        assert check_signal_similarity(t, px, t, px_exact, atol=1e-5), \
                "path must be a straight line when aligned."

        # Case B: misaligned start => convergence (Lyapunov result)
        t2, px2, py2, rho2 = run_case(th_aligned + 2.0, k_rho, 3.0, 14.0)
        print(f"misaligned case: final distance = {rho2[-1]:.2e}")
        assert rho2[-1] < 1e-3 * rho0, "controller failed to reach the goal"

        _plot(px, py, px2, py2, gx, gy, show_plot)
        print("-- all assertions passed --")


def _plot(px, py, px2, py2, gx, gy, show_plot=False):
        try:
                import matplotlib
                if not show_plot:
                        matplotlib.use("Agg")
                import matplotlib.pyplot as plt

        except ImportError:
                return

        plt.figure()
        plt.plot(px, py, label="aligned start (straight line)")
        plt.plot(px2, py2, label="misaligned start (curved approach)")
        plt.plot([gx], [gy], "r*", ms=14, label="goal")
        plt.plot([0], [0], "ko", label="start")
        plt.axis("equal"); plt.xlabel("x [m]"); plt.ylabel("y [m]")
        plt.legend()
        plt.title("Unicycle robot driving to a point")

        if show_plot:
                plt.show()
        else:
                source_file = Path(__file__).resolve()
                image_file = source_file.with_suffix(".png")
                plt.savefig(image_file, dpi=110)
                print(f"plot saved: {image_file}")


if __name__ == "__main__":

        # Initialize the parser
        parser = argparse.ArgumentParser(description="Khimaira Simulator Example")

        # Enable the gui plot (default is to save plot in a png file)
        parser.add_argument("--show", action="store_true", help="Enable gui plot.")

        # Parse command line inputs
        args = parser.parse_args()

        # Simulate the system
        create_system_and_simulate(show_plot=args.show)
