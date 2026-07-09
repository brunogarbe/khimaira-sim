"""
Example 19 -- SubSystem: reusable composite blocks
==================================================

# THE MODEL
    A "stage" (a gain of 2 into a first-order lag, tau = 0.5) is packaged
    once as a SubSystem subclass and instantiated THREE times in cascade:

        step -> [Stage] -> [Stage] -> [Stage] -> y

    Each instance owns a fresh copy of its inner blocks, so the three
    stages are fully independent -- the whole point of reuse.

# WHY IT MATTERS
    Real models repeat structure: identical filter stages, one wheel model
    used four times, a sensor package on every joint. Copy-pasting wiring
    does not scale and drifts apart under maintenance. A SubSystem gives
    the group ONE definition, a clean boundary (declared input/output
    ports with map_input/map_output), and cheap instantiation -- while the
    engine pays nothing for the abstraction: at compile() every SubSystem
    is FLATTENED into its inner blocks, so the simulated system is exactly
    the hand-wired one.

# HOW IT IS SOLVED
    Subclass SubSystem; in __init__ add the inner blocks, wire them with
    connect(), and declare the boundary with map_input()/map_output().
    The outer System treats the instance like any Block (connect, '>>',
    result lookup). compile() splices the boundary ports away; result
    lookups on the subsystem still resolve through the recorded mapping.

# VERIFICATION (analytic)
    Three identical unity-pole stages in cascade give a triple pole at
    -1/tau with total DC gain 2^3 = 8:

        y(t) = 8 [ 1 - e^(-t/tau) (1 + t/tau + (t/tau)^2 / 2) ]

    Asserted pointwise. Flattening is asserted structurally: after run(),
    the subsystem objects are gone from sys.blocks, replaced by their
    2 inner blocks each.
"""
import argparse
from pathlib import Path
import numpy as np
from khimsim import (System, SubSystem, Simulator, Constant, Gain,
                     TransferFunction)
from khimsim.auxiliar import check_signal_similarity

TAU = 0.5


class Stage(SubSystem):
    """gain 2 into a first-order lag: G(s) = 2 / (tau s + 1)."""

    def __init__(self, name=None):
        super().__init__(num_inputs=1, num_outputs=1, name=name)
        g = self.add(Gain(2.0))
        f = self.add(TransferFunction([1.0], [TAU, 1.0]))
        self.connect(g, 0, f, 0)
        self.map_input(0, g, 0)        # subsystem u0 -> gain input
        self.map_output(0, f, 0)       # lag output   -> subsystem y0


def create_system_and_simulate(show_plot=False):
    sys = System()
    src = sys.add(Constant(1.0, name="src"))
    stages = [sys.add(Stage(name=f"stage{i+1}")) for i in range(3)]
    sys.connect(src, 0, stages[0], 0)
    sys.connect(stages[0], 0, stages[1], 0)
    sys.connect(stages[1], 0, stages[2], 0)

    res = Simulator(sys).run(0.0, 6.0, dt_max=0.01)

    # ---- analytic triple-pole step response --------------------------------
    s = res.t / TAU
    y_exact = 8.0 * (1.0 - np.exp(-s) * (1.0 + s + s**2 / 2.0))
    
    assert check_signal_similarity(res.t, res[stages[2]], res.t, y_exact, atol=1e-6), \
            "3-stage cascade output deviates from analytical result"

    # lookups work through the flattened boundary, by object or by name
    assert np.array_equal(res[stages[2]], res["stage3"])

    # ---- flattening is real -------------------------------------------------
    for st in stages:
        assert st not in sys.blocks, "subsystems must be flattened away"
    # 1 source + 3 stages x 2 inner blocks = 7 simulated blocks
    print(f"compiled system has {len(sys.blocks)} atomic blocks "
          f"(source + 3 x 2 inner)")
    assert len(sys.blocks) == 7

    # the three instances are INDEPENDENT: each stage's output differs
    y1, y2, y3 = res[stages[0]], res[stages[1]], res[stages[2]]
    assert not np.allclose(y1, y2) and not np.allclose(y2, y3)

    _plot(res, stages, y_exact, show_plot)
    print("-- all assertions passed --")


def _plot(res, stages, y_exact, show_plot=False):
    try:
        import matplotlib
        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    for i, st in enumerate(stages, 1):
        plt.plot(res.t, res[st], label=f"after stage {i}")
    plt.plot(res.t, y_exact, "k--", lw=1, label="analytic (triple pole)")
    plt.xlabel("t [s]"); plt.legend()
    plt.title("Three instances of one SubSystem in cascade")
    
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
