"""
Example 20 -- Wiring with the '>>' operator (indices and named ports)
=====================================================================

THE MODEL
    The same proportional speed loop (Kp = 4 on an integrator plant,
    closed-loop response y = 1 - e^(-4t)) is built THREE times:

        A. classic API:      sys.add(...) + sys.connect(out, i, in, j)
        B. indexed ports:    ref[0] >> err[0];  g[0] >> plant[0]; ...
        C. named ports:      ref.y0 >> err.u0;  g.y0 >> plant.u0; ...

WHY IT MATTERS
    connect(src, 0, dst, 1) reads backwards from how engineers think --
    "this signal goes THERE". blk[i] and blk.<port-name> return PortRef
    handles, and '>>' declares the flow in reading order, source on the
    left. The wires are recorded on the blocks themselves and turned into
    real Connections when the System compiles, so no System handle is
    needed at the wiring site (that enables auto-discovery, example 21).
    Crucially this is sugar, not a new engine: all three builds must
    produce byte-identical trajectories.

HOW IT IS SOLVED
    PortRef resolves its role by position around '>>' (left = output,
    right = input); block >> block defaults both sides to port 0. During
    compile() each wire becomes an ordinary Connection, deduplicated
    against explicit connect() calls, so the styles mix freely.

VERIFICATION (analytic + cross-check)
    Each build is asserted against y = 1 - e^(-4t), and the three
    trajectories are asserted identical to each other (same compiled
    structure => same solver steps => same floats).
"""
import os
import numpy as np
from khimsim import System, Simulator, Constant, Sum, Gain, Integrator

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


def main():
    results = {}
    for label, builder in [("classic connect()", build_classic),
                           ("indexed  blk[i] >>", build_indexed),
                           ("named    blk.y0 >>", build_named)]:
        sys, plant = builder()
        res = Simulator(sys).run(0.0, 2.0, dt_max=0.01)
        y = res[plant]
        err = np.max(np.abs(y - (1.0 - np.exp(-KP * res.t))))
        print(f"{label}: max |sim - analytic| = {err:.3e}")
        assert err < 1e-6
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

    _plot(t0, y0)
    print("ex20 OK -- all assertions passed")


def _plot(t, y):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, y, label="closed loop (any wiring style)")
    plt.plot(t, 1 - np.exp(-KP * t), "k--", lw=1, label="analytic")
    plt.xlabel("t [s]"); plt.legend()
    plt.title("connect() == blk[i] >> == blk.name >> (same system)")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex20_operator_wiring.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
