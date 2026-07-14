"""
Example 03 -- Damped harmonic oscillator (spring-mass-damper)
=============================================================

# THE MODEL
    m x'' + c x' + k x = 0, written in the standard normalized form

        x'' + 2 zeta wn x' + wn^2 x = 0

    with natural frequency wn = sqrt(k/m) and damping ratio
    zeta = c / (2 sqrt(k m)). Here it is expressed as a linear state-space
    block with state [position, velocity]:

        d/dt [x, v] = [[0, 1], [-wn^2, -2 zeta wn]] [x, v]

# WHY IT MATTERS
    The second-order oscillator is THE reference dynamic system: every
    vibration mode, RLC circuit, servo loop and building sway reduces to
    it locally. Overshoot, ringing frequency and settling time of almost
    any system are quoted in terms of its (wn, zeta) pair. If a simulator
    gets this wrong, nothing downstream can be trusted.

# HOW IT IS SOLVED
    A single StateSpace block carries both states; its (unconnected) input
    reads as zero, so this is a free response from x(0) = x0, v(0) = 0.
    solve_ivp integrates the smooth linear ODE; no events, no clocks.

# VERIFICATION (analytic, underdamped 0 < zeta < 1)
    With wd = wn sqrt(1 - zeta^2) and initial conditions (x0, 0):

        x(t) = x0 e^(-zeta wn t) [cos(wd t) + (zeta wn / wd) sin(wd t)]
        v(t) = -x0 (wn^2 / wd) e^(-zeta wn t) sin(wd t)
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import System, Simulator
from khimsim.continuous import StateSpace
from khimsim.auxiliar import check_signal_similarity


def create_system_and_simulate(show_plot=False):
        # Simulation Parameters
        wn = 2.0        # natural frequency [rad/s]
        zeta = 0.1      # damping ratio
        x0 = 1.0        # initial position

        # Define the blocks (free response: the input port reads 0)
        A = [[0.0, 1.0], [-wn**2, -2.0 * zeta * wn]]
        B = [[0.0], [0.0]]
        C = [[1.0, 0.0], [0.0, 1.0]]
        D = [[0.0], [0.0]]
        osc = StateSpace(A, B, C, D, x0=[x0, 0.0], name="oscillator")

        # Create the system
        sys = System()
        sys.add(osc)

        # Run the simulation
        sim = Simulator(sys)
        result = sim.run(t_start=0.0, t_final=15.0, dt_max=0.01)

        # Assert and plot the results
        t = result.t
        pos = result[osc[0]]
        vel = result[osc[1]]

        wd = wn * np.sqrt(1.0 - zeta**2)
        env = x0 * np.exp(-zeta * wn * t)
        pos_exact = env * (np.cos(wd * t) + (zeta * wn / wd) * np.sin(wd * t))
        vel_exact = -x0 * (wn**2 / wd) * np.exp(-zeta * wn * t) * np.sin(wd * t)

        assert check_signal_similarity(t, pos, t, pos_exact), \
                "position deviates from the analytic solution."
        assert check_signal_similarity(t, vel, t, vel_exact), \
                "velocity deviates from the analytic solution."

        # logarithmic decrement between successive positive peaks:
        # ln(x_k / x_{k+1}) = 2 pi zeta / sqrt(1 - zeta^2)
        delta_theory = 2 * np.pi * zeta / np.sqrt(1 - zeta**2)
        period = 2 * np.pi / wd
        i1 = np.argmin(np.abs(t - period))       # peak near t = T (x ~ envelope)
        i2 = np.argmin(np.abs(t - 2 * period))
        delta_meas = np.log(pos[i1] / pos[i2])
        assert abs(delta_meas - delta_theory) < 1e-3

        _plot(sys, osc, t, pos_exact, env, show_plot)
        print("-- all assertions passed --")


def _plot(sys, osc, t, pos_exact, env, show_plot=False):
        try:
                import matplotlib
                if not show_plot:
                        matplotlib.use("Agg")
                import matplotlib.pyplot as plt

        except ImportError:
                return

        # plot the simulated position straight from the System (output port 0),
        # then overlay the analytic solution and decay envelope
        ax = sys.plot(osc[0])
        ax.plot(t, pos_exact, "k--", lw=1, label="analytic")
        ax.plot(t, env, "r:", lw=1, label="decay envelope")
        ax.plot(t, -env, "r:", lw=1)
        ax.set_xlabel("t [s]"); ax.set_title("Damped harmonic oscillator")
        ax.legend()

        if show_plot:
                plt.show()
        else:
                image_file = Path(__file__).resolve().with_suffix(".png")
                ax.figure.savefig(image_file, dpi=110)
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
