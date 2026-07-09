"""
Example 04 -- Van der Pol oscillator (nonlinear limit cycle)
============================================================

# THE MODEL
    The Van der Pol equation

        x'' - mu (1 - x^2) x' + x = 0

    has NEGATIVE damping for |x| < 1 (small oscillations grow) and
    positive damping for |x| > 1 (large oscillations shrink). The two
    effects balance on a unique attracting LIMIT CYCLE: every nonzero
    initial condition converges to the same self-sustained oscillation.

# WHY IT MATTERS
    Originally derived for vacuum-tube circuits, the Van der Pol equation
    is the prototype of every self-excited oscillator: heartbeats, laser
    cavities, flutter, clock circuits. Unlike a linear oscillator, whose
    amplitude is set by the initial condition, here the amplitude is a
    property of the SYSTEM -- something no linear analysis can produce.
    It is also a standard stiff-solver benchmark for large mu.

# HOW IT IS SOLVED
    A custom Block subclass with two continuous states; derivative()
    implements the nonlinear vector field directly, output() exposes both
    states. Nothing else is needed -- solve_ivp handles the smooth
    nonlinearity.

# VERIFICATION (analytic, perturbation theory for small mu)
    For mu << 1 averaging/Poincare-Lindstedt theory gives:
      * limit-cycle amplitude  a = 2 + O(mu^2)
      * period                 T = 2 pi (1 + mu^2 / 16) + O(mu^4)
    With mu = 0.1 both hold to a few parts in 10^4, well inside the
    tolerances asserted below.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import Block, System, Simulator


class VanDerPol(Block):
        def __init__(self, mu=0.1, x0=2.0, v0=0.0, name="vdp"):
                self.mu = mu
                super().__init__(num_outputs=2, num_states=2, name=name,
                                 states=[("x", None), ("v", None)],
                                 outputs=[("x", None), ("v", None)])
                self.x0 = np.array([x0, v0])

        def derivative(self, t, x):
                return np.array([x[1], self.mu * (1.0 - x[0]**2) * x[1] - x[0]])

        def output(self, t, x):
                return x


def create_system_and_simulate(show_plot=False):
        # Simulation Parameters
        mu = 0.1        # nonlinearity strength

        # Define the blocks (start ON the approximate limit cycle so
        # transients are negligible)
        vdp = VanDerPol(mu=mu, x0=2.0, v0=0.0)

        # Create the system
        sys = System()
        sys.add(vdp)

        # Run the simulation
        sim = Simulator(sys)
        result = sim.run(t_start=0.0, t_final=70.0, dt_max=0.02)
        t = result.t
        x = result[vdp[0]]

        # Assert: amplitude (max |x| over the second half of the run)
        late = t > 35.0
        amp = np.max(np.abs(x[late]))
        print(f"limit-cycle amplitude = {amp:.5f}  (theory: 2 + O(mu^2))")
        assert abs(amp - 2.0) < 0.02, \
                f"amplitude {amp} deviates from 2 by more than O(mu^2)"

        # Assert: period (average spacing of upward zero crossings, late cycles)
        xi, ti = x[late], t[late]
        up = np.where((xi[:-1] < 0) & (xi[1:] >= 0))[0]
        # linear interpolation of each crossing instant
        tc = ti[up] - xi[up] * (ti[up + 1] - ti[up]) / (xi[up + 1] - xi[up])
        T_meas = np.mean(np.diff(tc))
        T_theory = 2 * np.pi * (1 + mu**2 / 16.0)
        print(f"period = {T_meas:.5f}  (theory {T_theory:.5f})")
        assert abs(T_meas - T_theory) < 0.005, \
                f"period {T_meas} vs perturbation-theory value {T_theory}"

        # Assert: attraction (a trajectory started far inside spirals OUT
        # to the same amplitude-2 limit cycle)
        sys2 = System()
        vdp2 = sys2.add(VanDerPol(mu=mu, x0=0.1, v0=0.0))
        result2 = Simulator(sys2).run(t_start=0.0, t_final=200.0, dt_max=0.05)
        amp2 = np.max(np.abs(result2[vdp2[0]][result2.t > 150.0]))
        assert abs(amp2 - 2.0) < 0.03, \
                "small initial condition did not converge to the limit cycle"

        _plot(t, x, result[vdp[1]], show_plot)
        print("-- all assertions passed --")


def _plot(t, x, v, show_plot=False):
        try:
                import matplotlib
                if not show_plot:
                        matplotlib.use("Agg")
                import matplotlib.pyplot as plt

        except ImportError:
                return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.plot(t, x)
        ax1.set_xlabel("t [s]"); ax1.set_ylabel("x"); ax1.set_title("time series")
        ax2.plot(x, v, lw=0.7)
        ax2.set_xlabel("x"); ax2.set_ylabel("v")
        ax2.set_title("phase plane (limit cycle)")
        fig.suptitle("Van der Pol oscillator, mu = 0.1")

        if show_plot:
                plt.show()
        else:
                source_file = Path(__file__).resolve()
                image_file = source_file.with_suffix(".png")
                fig.savefig(image_file, dpi=110)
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
