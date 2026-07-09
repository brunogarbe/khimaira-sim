"""
Example 20 -- Wiring with the '>>' operator (indices and named ports)
=====================================================================

# THE MODEL
    The same proportional speed loop (Kp = 4 on an integrator plant,
    closed-loop response y = 1 - e^(-4t)) is built THREE times:

        A. classic API:      sys.add(...) + sys.connect(out, i, in, j)
        B. indexed ports:    ref[0] >> err[0];  g[0] >> plant[0]; ...
        C. named ports:      ref.y0 >> err.u0;  g.y0 >> plant.u0; ...

# WHY IT MATTERS
    connect(src, 0, dst, 1) reads backwards from how engineers think --
    "this signal goes THERE". blk[i] and blk.<port-name> return PortRef
    handles, and '>>' declares the flow in reading order, source on the
    left. The wires are recorded on the blocks themselves and turned into
    real Connections when the System compiles, so no System handle is
    needed at the wiring site (that enables auto-discovery, example 21).
    Crucially this is sugar, not a new engine: all three builds must
    produce byte-identical trajectories.

# HOW IT IS SOLVED
    PortRef resolves its role by position around '>>' (left = output,
    right = input); block >> block defaults both sides to port 0. During
    compile() each wire becomes an ordinary Connection, deduplicated
    against explicit connect() calls, so the styles mix freely.

# VERIFICATION (analytic + cross-check)
    Each build is asserted against y = 1 - e^(-4t), and the three
    trajectories are asserted identical to each other (same compiled
    structure => same solver steps => same floats).
"""
import argparse
from pathlib import Path
import numpy as np
from khimsim import System, Simulator, Constant, Sum, Gain, Integrator
from khimsim.auxiliar import check_signal_similarity

KP = 4.0


def build_classic():
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    err = sys.add(Sum(signs="+-", name="err"))
    g = sys.add(Gain(KP, name="g"))
    plant = sys.add(Integrator(name="plant"))
    sys.connect(ref, 0, err, 0)
    sys.connect(plant, 0, err, 1)
    sys.connect(err, 0, g, 0)
    sys.connect(g, 0, plant, 0)
    return sys, plant


def build_indexed():
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    err = sys.add(Sum(signs="+-", name="err"))
    g = sys.add(Gain(KP, name="g"))
    plant = sys.add(Integrator(name="plant"))
    ref[0] >> err[0]
    plant[0] >> err[1]
    err[0] >> g[0]
    g[0] >> plant[0]
    return sys, plant


def build_named():
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    err = sys.add(Sum(signs="+-", name="err"))
    g = sys.add(Gain(KP, name="g"))
    plant = sys.add(Integrator(name="plant"))
    ref.y0 >> err.u0            # ports carry the auto-generated (or user)
    plant.y0 >> err.u1          # names from the block metadata
    err.y0 >> g.u0
    g.y0 >> plant.u0
    return sys, plant


def create_system_and_simulate(show_plot=False):
    results = {}
    for label, builder in [("classic connect()", build_classic),
                           ("indexed  blk[i] >>", build_indexed),
                           ("named    blk.y0 >>", build_named)]:
        sys, plant = builder()
        res = Simulator(sys).run(0.0, 2.0, dt_max=0.01)
        y = res[plant]
        
        assert check_signal_similarity(res.t, y, res.t, 1.0 - np.exp(-KP * res.t), atol=1e-6), \
                f"{label}: output deviates from analytical result"
        results[label] = (res.t, y)

    # all three builds are the SAME system: identical floats, not just close
    (t0, y0), (t1, y1), (t2, y2) = results.values()
    assert np.array_equal(t0, t1) and np.array_equal(t0, t2)
    assert np.array_equal(y0, y1) and np.array_equal(y0, y2)
    print("all three wiring styles produced bit-identical trajectories")

    # block >> block shorthand: single-port blocks connect port 0 to port 0
    sys4 = System()
    src = sys4.add(Constant(2.0, name="src"))
    g2 = sys4.add(Gain(3.0, name="g2"))
    src >> g2
    res4 = Simulator(sys4).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res4[g2], 6.0)

    _plot(t0, y0, show_plot)
    print("-- all assertions passed --")


def _plot(t, y, show_plot=False):
    try:
        import matplotlib
        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, y, label="closed loop (any wiring style)")
    plt.plot(t, 1 - np.exp(-KP * t), "k--", lw=1, label="analytic")
    plt.xlabel("t [s]"); plt.legend()
    plt.title("connect() == blk[i] >> == blk.name >> (same system)")
    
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
