"""
Example 01 -- Feedforward parallel paths (signal routing / MIMO fan-out)
========================================================================

# THE MODEL
    One source fans out into two branches evaluated simultaneously and
    recombined downstream:

                    +--> Gain G ------------+
        step u(t) --|                       +--> Sum(+,+) --> y
                    +--> LPF 1/(tau s + 1) -+

    The gain branch is instantaneous (static feedforward); the filter
    branch responds with a first-order lag.

# WHY IT MATTERS
    Fan-out and recombination is the basic ROUTING pattern behind every
    real diagram: feedforward + feedback control, parallel PID paths,
    complementary filters (the low-pass + high-pass split used in sensor
    fusion is exactly this diagram). It also shows what connect() means:
    one output port may drive any number of input ports, and blocks are
    evaluated in dependency order so both branches see the same input at
    the same instant.

# HOW IT IS SOLVED
    compile() builds the dependency graph: Step -> {Gain, LPF} -> Sum.
    Gain and Sum are direct-feedthrough, the LPF is not; there is no
    cycle, so a topological order exists and each output pass evaluates
    the diagram once per solver time.

# VERIFICATION (analytic)
    For a step of height V at t0 (zero initial filter state):

        y(t) = 0                                        t <  t0
        y(t) = V [ G + 1 - e^(-(t - t0)/tau) ]          t >= t0

    i.e. an instantaneous jump of G*V (the static path) followed by the
    exponential catch-up of the filtered path. Asserted pointwise.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import System, Simulator, Step, Gain, Sum, TransferFunction
from khimsim.auxiliar import check_signal_similarity


def create_system_and_simulate(show_plot=False):
        # Simulation Parameters
        G = 0.5         # static branch gain
        tau = 0.4       # filtered branch time constant [s]
        V = 1.0         # step height
        t0 = 0.5        # step instant [s]

        # Define the blocks
        src = Step(step_time=t0, initial_value=0.0, step_value=V, name="step")
        gain = Gain(G, name="static_path")
        lpf = TransferFunction(num=[1.0], den=[tau, 1.0], name="filtered_path")
        add = Sum(signs="++", name="recombine")

        # Create the system
        sys = System()
        sys.add(src)
        sys.add(gain)
        sys.add(lpf)
        sys.add(add)

        # Connect the blocks (one output port fans out to two inputs)
        sys.connect(src, 0, gain, 0)
        sys.connect(src, 0, lpf, 0)
        sys.connect(gain, 0, add, 0)
        sys.connect(lpf, 0, add, 1)

        # Run the simulation (> 11 tau past t0: fully settled)
        sim = Simulator(sys)
        result = sim.run(t_start=0.0, t_final=5.0, dt_max=0.01)

        # Assert and plot the results
        t = result.t
        y_sum = result[add]
        y_exact = np.where(t >= t0,
                           V * (G + 1.0 - np.exp(-(t - t0) / tau)), 0.0)

        assert check_signal_similarity(t, y_sum, t, y_exact), \
                "recombined output deviates from the analytic response."

        # the static path makes y jump by exactly G*V at t0 ...
        i0 = np.where(np.abs(t - t0) < 1e-9)[0]
        assert len(i0) > 0, "solver did not stop exactly at the step instant"
        assert abs(y_sum[i0[-1]] - G * V) < 1e-6, \
                "instantaneous feedforward jump wrong"

        # ... and the total settles to (G + 1) V (both branches at DC gain)
        assert abs(y_sum[-1] - (G + 1.0) * V) < 1e-4

        _plot(t, result[gain], result[lpf], y_sum, y_exact, show_plot)
        print("-- all assertions passed --")


def _plot(t, y_g, y_f, y_sum, y_exact, show_plot=False):
        try:
                import matplotlib
                if not show_plot:
                        matplotlib.use("Agg")
                import matplotlib.pyplot as plt

        except ImportError:
                return

        plt.figure()
        plt.plot(t, y_g, label="static branch (Gain)")
        plt.plot(t, y_f, label="filtered branch (LPF)")
        plt.plot(t, y_sum, label="recombined sum")
        plt.plot(t, y_exact, "k--", lw=1, label="analytic")
        plt.xlabel("t [s]"); plt.legend(); plt.title("Feedforward parallel paths")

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
