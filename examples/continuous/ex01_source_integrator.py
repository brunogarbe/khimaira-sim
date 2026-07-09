"""
Example 01 -- Source -> Integrator: the smallest possible simulation
====================================================================

# THE MODEL
    A sinusoidal source drives a pure integrator:

        u(t) = A sin(w t)          (Sine block, w in rad/s)
        y(t) = int_0^t u ds        (Integrator block, y(0) = 0)

# WHY IT MATTERS
    This is the "hello world" of block-diagram simulation. It exercises the
    three fundamental steps every model goes through: adding blocks to a
    System, wiring an output port to an input port with connect(), and
    driving the compiled system through the Simulator. Because the answer
    is known in closed form, it also calibrates your trust in the solver's
    accuracy before you move on to models you *can't* check by hand.

# HOW IT IS SOLVED
    The Integrator contributes one continuous state, so Simulator.run()
    dispatches to the hybrid loop (simulate_scipy), which wraps
    scipy.integrate.solve_ivp (RK45, rtol=1e-8 by default). The Sine block
    is stateless: its output is evaluated exactly at whatever times the
    adaptive stepper requests.

# VERIFICATION (analytic)
    int_0^t A sin(w s) ds = A (1 - cos(w t)) / w
    The simulated trajectory must match this everywhere to ~1e-6.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import System, Simulator, Sine, Integrator
from khimsim.auxiliar import check_signal_similarity

def create_system_and_simulate(show_plot=False):
        # Simulation Parameters
        A = 2.0         # amplitude
        w = 3.0         # angular frequency [rad/s]

        # Define the blocks
        src = Sine(amplitude=A, frequency=w, name="source")
        integ = Integrator(initial_value=0.0, name="integrator")

        # Create the system
        sys = System()
        sys.add(src)
        sys.add(integ)

        # Connect the blocks (both commands can be used to connect the blocks)
        sys.connect(src, 0, integ, 0)
        # src[0] >> integ[0]

        # Run the simulation
        sim = Simulator(sys)
        result = sim.run(t_start=0.0, t_final=10.0, dt_max=0.01)

        # Assert and plot the results
        t = result.t
        y_sim = result[integ]
        y_exact = A * (1.0 - np.cos(w * t)) / w

        assert check_signal_similarity(t, y_sim, t, y_exact), \
                f"integrator output deviates from analytic result."

        _plot(t, result[src], y_sim, y_exact, show_plot)
        print("-- all assertions passed --")


def _plot(t, u, y_sim, y_exact, show_plot=False):
        try:
                import matplotlib
                if not show_plot:
                        matplotlib.use("Agg")
                import matplotlib.pyplot as plt

        except ImportError:
                return

        plt.figure()
        plt.plot(t, u, label="source  u(t)")
        plt.plot(t, y_sim, label="integrator output")
        plt.plot(t, y_exact, "k--", lw=1, label="analytic  A(1-cos wt)/w")
        plt.xlabel("t [s]"); plt.legend(); plt.title("Source -> Integrator")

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
