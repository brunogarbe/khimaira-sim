"""
Example 03 -- System.feedback(): closing a loop with an auto-created junction
=============================================================================

# THE MODEL
    Two classical reference-tracking loops, each closed with ONE call that
    creates the summing junction automatically:

        input ->(+ -)--> forward ---+--> output
                  ^                 |
                  +--- backward <---+

    (a) unity negative feedback around an integrator:
            dy/dt = r - y      =>   y = 1 - e^(-t)          (r = 1)

    (b) first-order plant G(s) = K/(tau s + 1) with a sensor gain H in the
        feedback path:
            T(s) = K / (tau s + 1 + K H)
            y(t) = K/(1 + K H) * (1 - e^(-(1 + K H) t / tau))
        with K = 2, tau = 0.5, H = 3: gain 2/7, pole at -14.

# WHY IT MATTERS
    The error junction is pure ceremony -- every feedback loop has one,
    always wired the same way. sys.feedback(forward, backward) builds it
    for you (Sum '+-' for negative feedback, '++' for sign=+1; unity
    feedback when backward is None) and returns a FeedbackLoop handle
    whose .input and .output are PortRefs, so the loop composes with the
    rest of the diagram like a single component:

        loop = sys.feedback(plant, sensor)
        ref[0] >> loop.input
        y = res[loop.output]

# HOW IT IS SOLVED
    feedback() instantiates the Sum, registers the blocks that are not
    yet in the system and makes the three connections (two for unity
    feedback). Everything downstream -- compile, algebraic-loop analysis,
    solve_ivp -- sees ordinary blocks and wires.

# VERIFICATION (analytic)
    Both closed loops are first-order with hand-computable gain and pole;
    the full trajectories are asserted pointwise, and the auto-created
    junction is asserted to exist in the compiled system.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import (System, Simulator, Constant, Integrator, Gain,
                     TransferFunction, Sum)
from khimsim.auxiliar import check_signal_similarity


def create_system_and_simulate(show_plot=False):
        # ---- (a) unity negative feedback around an integrator -------------------
        # Define the blocks
        ref_a = Constant(1.0, name="ref")
        plant_a = Integrator(name="plant")

        # Create the system and close the loop in one call
        sys_a = System()
        sys_a.add(ref_a)
        loop_a = sys_a.feedback(plant_a)          # junction created, unity path
        ref_a[0] >> loop_a.input

        # Run the simulation
        result_a = Simulator(sys_a).run(t_start=0.0, t_final=6.0, dt_max=0.01)
        t_a = result_a.t
        y_a = result_a[loop_a.output]              # read the loop at its handle

        # Assert: y = 1 - e^-t, junction auto-created and registered
        assert check_signal_similarity(t_a, y_a, t_a, 1.0 - np.exp(-t_a)), \
                "unity feedback loop deviates from 1 - e^-t."
        assert isinstance(loop_a.junction, Sum)
        assert loop_a.junction in sys_a.blocks
        assert np.array_equal(y_a, result_a[plant_a])

        # ---- (b) plant + sensor in the feedback path ----------------------------
        # Simulation Parameters
        K, TAU, H = 2.0, 0.5, 3.0

        # Define the blocks
        ref_b = Constant(1.0, name="ref")
        plant_b = TransferFunction([K], [TAU, 1.0], name="plant")
        sensor = Gain(H, name="sensor")

        # Create the system and close the loop through the sensor
        sys_b = System()
        sys_b.add(ref_b)
        loop_b = sys_b.feedback(plant_b, sensor)
        ref_b[0] >> loop_b.input

        # Run the simulation
        result_b = Simulator(sys_b).run(t_start=0.0, t_final=1.0, dt_max=0.002)
        t_b = result_b.t

        # Assert: first-order closed loop with gain K/(1+KH), pole (1+KH)/tau
        gain_cl = K / (1.0 + K * H)                          # 2/7
        pole_cl = (1.0 + K * H) / TAU                        # 14
        y_exact = gain_cl * (1.0 - np.exp(-pole_cl * t_b))
        print(f"sensor loop: gain {gain_cl:.4f}, pole -{pole_cl:g}")
        assert check_signal_similarity(t_b, result_b[loop_b.output],
                                       t_b, y_exact), \
                "sensor feedback loop deviates from the analytic response."

        _plot(result_a, loop_a, result_b, loop_b, gain_cl, show_plot)
        print("-- all assertions passed --")


def _plot(result_a, loop_a, result_b, loop_b, gain_cl, show_plot=False):
        try:
                import matplotlib
                if not show_plot:
                        matplotlib.use("Agg")
                import matplotlib.pyplot as plt

        except ImportError:
                return

        fig, ax = plt.subplots()
        result_a.plot(loop_a.output, ax=ax)       # SimulationResult.plot reuse
        result_b.plot(loop_b.output, ax=ax)
        ax.axhline(1.0, color="k", ls="--", lw=1)
        ax.axhline(gain_cl, color="r", ls=":", lw=1, label="K/(1+KH)")
        ax.legend()
        ax.set_title("sys.feedback(): auto-created junction, loop handles")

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
