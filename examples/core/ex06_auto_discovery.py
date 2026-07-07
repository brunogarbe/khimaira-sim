"""
Example 21 -- Auto-discovery of blocks and the System context manager
=====================================================================

THE MODEL
    The Kp = 4 proportional loop from example 20 again (analytic response
    y = 1 - e^(-4t)) -- built twice, with progressively less bookkeeping:

    A. seed + discovery: only ONE block is sys.add()-ed; every other
       block is found at compile() time by walking the '>>' wires
       outward from the registered seed.

    B. context manager: NO explicit add() at all --

           with System() as sys:
               ref = Constant(1.0)     # every block instantiated inside
               plant = Integrator()    # the with-block auto-registers
               ...

WHY IT MATTERS
    In the classic API every block appears twice: once at construction
    and once in sys.add(...) -- pure ceremony, and a real failure mode
    (forgetting the add() of a block that IS wired). Since '>>' wires are
    recorded on the blocks themselves, the connection graph already knows
    the full membership; compile() only needs one entry point into it.
    The context manager removes even that, scoping registration to a
    lexical block -- which also keeps two models in one script cleanly
    separated.

HOW IT IS SOLVED
    compile() step 0 repeatedly walks the wires of registered blocks,
    add()-ing every unregistered endpoint until a fixpoint, then converts
    the wires to Connections (deduplicated -- explicit connect() calls
    mix freely). `with System() as sys` pushes the system onto a stack
    that Block.__init__ consults.

VERIFICATION
    Both builds are asserted against the analytic response AND against
    each other (bit-identical trajectories); membership assertions prove
    the blocks really were registered implicitly.
"""
import os
import numpy as np
from khimsim import System, Simulator, Constant, Sum, Gain, Integrator

KP = 4.0


def main():
    # ---- A. one explicit seed, the rest discovered --------------------------
    sys_a = System()
    ref = sys_a.add(Constant(1.0, name="ref"))     # the only add() call
    err = Sum(signs="+-", name="err")
    g = Gain(KP, name="g")
    plant = Integrator(name="plant")
    ref[0] >> err[0]
    plant[0] >> err[1]
    err[0] >> g[0]
    g[0] >> plant[0]

    assert len(sys_a.blocks) == 1                  # before compile: just the seed
    res_a = Simulator(sys_a).run(0.0, 2.0, dt_max=0.01)
    assert all(b in sys_a.blocks for b in (err, g, plant)), \
        "compile() must discover every block reachable through the wires"
    print(f"A: discovered {len(sys_a.blocks) - 1} blocks from 1 seed")

    err_a = np.max(np.abs(res_a[plant] - (1 - np.exp(-KP * res_a.t))))
    print(f"A: max |sim - analytic| = {err_a:.3e}")
    assert err_a < 1e-6

    # ---- B. context manager: zero add() calls ------------------------------
    with System() as sys_b:
        ref_b = Constant(1.0, name="ref")
        err_b = Sum(signs="+-", name="err")
        g_b = Gain(KP, name="g")
        plant_b = Integrator(name="plant")
        ref_b[0] >> err_b[0]
        plant_b[0] >> err_b[1]
        err_b[0] >> g_b[0]
        g_b[0] >> plant_b[0]

    assert len(sys_b.blocks) == 4, "context manager must register on creation"
    # blocks created OUTSIDE the with-block do not leak in
    stray = Constant(9.9, name="stray")
    assert stray not in sys_b.blocks

    res_b = Simulator(sys_b).run(0.0, 2.0, dt_max=0.01)
    err_b_max = np.max(np.abs(res_b[plant_b] - (1 - np.exp(-KP * res_b.t))))
    print(f"B: max |sim - analytic| = {err_b_max:.3e}")
    assert err_b_max < 1e-6

    # same structure => bit-identical trajectories
    assert np.array_equal(res_a.t, res_b.t)
    assert np.array_equal(res_a[plant], res_b[plant_b])
    print("A and B produced bit-identical trajectories")

    _plot(res_a.t, res_a[plant])
    print("ex21 OK -- all assertions passed")


def _plot(t, y):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, y, label="auto-discovered loop")
    plt.plot(t, 1 - np.exp(-KP * t), "k--", lw=1, label="analytic")
    plt.xlabel("t [s]"); plt.legend()
    plt.title("Blocks registered implicitly (discovery / context manager)")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex21_auto_discovery.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
