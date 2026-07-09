"""
Example 02 -- Algebraic loops: detection, resolution, and a negative test
=========================================================================

# THE MODEL
    An ALGEBRAIC loop is a cycle of blocks that all have direct
    feedthrough -- each output needs the others' CURRENT values, so there
    is no order in which they can be evaluated one at a time.

    Part 1 (solvable):    y = G * (c - y)         with c = 1, G = 2
        Constant(1) --> Sum(+,-) --> Gain(2) --+--> y
                             ^                 |
                             +-----------------+
        Unique fixed point: y = G c / (1 + G) = 2/3.

    Part 2 (unsolvable):  y = c + y               with c = 1
        The residual y - (c + y) = -c can never be zero: NO consistent
        signal exists. A correct simulator must refuse, not loop forever
        or return garbage.

# WHY IT MATTERS
    Algebraic loops appear whenever physics couples instantaneously:
    resistive circuit meshes, rigid mechanical couplings, ideal gear
    trains, a controller with direct feedthrough closed around a plant
    with D != 0. A simulator has three choices: reject them at compile
    time, break them with artificial delays (changing the model!), or do
    the honest thing -- solve the implicit equations at every evaluation.

# HOW IT IS SOLVED
    compile() builds the feedthrough dependency graph and condenses its
    strongly-connected components: any SCC bigger than one block (or a
    self-feeding block) becomes an AlgebraicGroup. During each output
    pass, the group's blocks are solved SIMULTANEOUSLY as a root-finding
    problem residual(y) = 0 by the pluggable AlgebraicSolver (default:
    scipy fsolve, warm-started from the previous solution). When no root
    exists, AlgebraicLoopError is raised.

# VERIFICATION (analytic)
    Part 1: compile() must report exactly one AlgebraicGroup, and every
    sample of the simulated signals must equal e = 1/3, y = 2/3.
    Part 2: the run must raise AlgebraicLoopError.
"""

import argparse
import numpy as np

from khimsim import (System, Simulator, Constant, Sum, Gain,
                     AlgebraicGroup, AlgebraicLoopError)
from khimsim.auxiliar import check_signal_similarity


def create_system_and_simulate(show_plot=False):
        # Simulation Parameters
        c, G = 1.0, 2.0

        # ---------------- Part 1: solvable loop --------------------------------
        # Define the blocks
        const = Constant(c, name="c")
        err = Sum(signs="+-", name="sum")
        gain = Gain(G, name="gain")

        # Create the system
        sys = System()
        sys.add(const)
        sys.add(err)
        sys.add(gain)

        # Connect the blocks (Sum -> Gain -> Sum closes the loop)
        sys.connect(const, 0, err, 0)
        sys.connect(gain, 0, err, 1)
        sys.connect(err, 0, gain, 0)

        # Compile and check the loop was detected and condensed
        sys.compile()
        loops = [s for s in sys.eval_plan if isinstance(s, AlgebraicGroup)]
        names = sorted(d.model.name for grp in loops for d in grp.blocks)
        print(f"detected {len(loops)} algebraic loop(s): {names}")
        assert len(loops) == 1, "compile() must condense the cycle into ONE group"
        assert names == ["gain", "sum"], "the loop must contain exactly Sum and Gain"

        # Run the simulation
        result = Simulator(sys).run(t_start=0.0, t_final=1.0, dt_max=0.1)

        # Assert: every sample sits at the analytic fixed point
        t = result.t
        y_expected = G * c / (1.0 + G)                     # 2/3
        print(f"resolved loop: y = {result[gain][0]:.9f} "
              f"(analytic {y_expected:.9f})")
        assert check_signal_similarity(t, result[gain], t,
                                       np.full_like(t, y_expected)), \
                "loop solution deviates from the analytic fixed point."
        assert check_signal_similarity(t, result[err], t,
                                       np.full_like(t, c / (1.0 + G))), \
                "error signal deviates from the analytic fixed point."

        # ---------------- Part 2: negative test (no solution) ------------------
        sys2 = System()
        const2 = sys2.add(Constant(c, name="c"))
        add2 = sys2.add(Sum(signs="++", name="sum"))
        unity = sys2.add(Gain(1.0, name="unity"))
        sys2.connect(const2, 0, add2, 0)
        sys2.connect(unity, 0, add2, 1)   # y = c + y: residual is always -c
        sys2.connect(add2, 0, unity, 0)

        raised = False
        try:
                Simulator(sys2).run(t_start=0.0, t_final=1.0, dt_max=0.1)
        except AlgebraicLoopError as exc:
                raised = True
                print(f"unsolvable loop correctly rejected: {exc}")
        assert raised, "y = y + 1 has no solution; AlgebraicLoopError expected"

        print("-- all assertions passed --")


if __name__ == "__main__":

        # Initialize the parser
        parser = argparse.ArgumentParser(description="Khimaira Simulator Example")

        # Enable the gui plot (default is to save plot in a png file)
        parser.add_argument("--show", action="store_true", help="Enable gui plot.")

        # Parse command line inputs
        args = parser.parse_args()

        # Simulate the system
        create_system_and_simulate(show_plot=args.show)
