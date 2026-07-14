"""
Example 02 -- First-order step response (RC circuit / thermal lag)
==================================================================

# THE MODEL
    The canonical first-order lag

        tau * dy/dt + y = u,        G(s) = 1 / (tau s + 1)

    driven by a unit step applied at t0. Physically this is an RC circuit
    (tau = R*C, u = source voltage, y = capacitor voltage) or a thermal
    lag (tau = thermal capacitance / conductance).

# WHY IT MATTERS
    The first-order lag is the most common building block in process
    control: its step response defines the two numbers everyone quotes
    about a plant, the time constant (63.2% rise at t0 + tau) and the DC
    gain. It is also the first test of how a simulator treats an input
    DISCONTINUITY: the Step block schedules its jump time on a one-shot
    clock, so the integration is split exactly at t0 rather than letting
    the adaptive solver blur the corner.

# HOW IT IS SOLVED
    G(s) is realized as a state-space block (TransferFunction wraps
    scipy.signal.tf2ss). The Step block's internal ListClock forces a
    Region boundary at t0, so solve_ivp integrates [0, t0] (where nothing
    happens) and [t0, T] (the exponential rise) as two clean smooth
    segments.

# VERIFICATION (analytic)
        y(t) = 0                                for t <  t0
        y(t) = V (1 - exp(-(t - t0)/tau))       for t >= t0
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import System, Simulator, Step, TransferFunction
from khimsim.auxiliar import check_signal_similarity


def create_system_and_simulate(show_plot=False):
        # Simulation Parameters
        tau = 0.5       # time constant [s]
        V = 1.0         # step height
        t0 = 0.5        # step instant [s]

        # Define the blocks
        step = Step(step_time=t0, initial_value=0.0, step_value=V, name="step")
        plant = TransferFunction(num=[1.0], den=[tau, 1.0], name="lag")

        # Create the system
        sys = System()
        sys.add(step)
        sys.add(plant)

        # Connect the blocks
        sys.connect(step, 0, plant, 0)

        # Run the simulation
        sim = Simulator(sys)
        result = sim.run(t_start=0.0, t_final=4.0, dt_max=0.01)

        # Assert and plot the results
        t = result.t
        y_sim = result[plant]
        y_exact = np.where(t >= t0, V * (1.0 - np.exp(-(t - t0) / tau)), 0.0)

        assert check_signal_similarity(t, y_sim, t, y_exact), \
                "first-order step response deviates from the analytic result."

        # the step instant itself must be hit exactly (clock-scheduled split)
        assert np.any(np.abs(t - t0) < 1e-9), \
                "solver did not stop exactly at the step time"

        # 63.2% rule: at t0 + tau the response reached 1 - 1/e of the final value
        idx = np.argmin(np.abs(t - (t0 + tau)))
        assert abs(y_sim[idx] - V * (1 - np.exp(-1))) < 1e-3

        _plot(sys, step, plant, t, y_exact, t0, tau, V, show_plot)
        print("-- all assertions passed --")


def _plot(sys, step, plant, t, y_exact, t0, tau, V, show_plot=False):
        try:
                import matplotlib
                if not show_plot:
                        matplotlib.use("Agg")
                import matplotlib.pyplot as plt

        except ImportError:
                return

        # plot the recorded signals straight from the System, then overlay the
        # analytic reference and annotations on the returned Axes
        ax = sys.plot(step, plant)
        ax.plot(t, y_exact, "k--", lw=1, label="analytic")
        ax.axvline(t0 + tau, color="r", ls=":", lw=1, label="t0 + tau (63.2%)")
        ax.axhline(V * (1 - np.exp(-1)), color="r", ls=":", lw=1)
        ax.set_xlabel("t [s]"); ax.set_title("First-order step response")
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
