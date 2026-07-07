"""
Example 18 -- System.feedback(): closing a loop with an auto-created junction
=============================================================================

THE MODEL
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

WHY IT MATTERS
    The error junction is pure ceremony -- every feedback loop has one,
    always wired the same way. sys.feedback(forward, backward) builds it
    for you (Sum '+-' for negative feedback, '++' for sign=+1; unity
    feedback when backward is None) and returns a FeedbackLoop handle
    whose .input and .output are PortRefs, so the loop composes with the
    rest of the diagram like a single component:

        loop = sys.feedback(plant, sensor)
        ref[0] >> loop.input
        y = res[loop.output]

HOW IT IS SOLVED
    feedback() instantiates the Sum, registers the blocks that are not
    yet in the system and makes the three connections (two for unity
    feedback). Everything downstream -- compile, algebraic-loop analysis,
    solve_ivp -- sees ordinary blocks and wires.

VERIFICATION (analytic)
    Both closed loops are first-order with hand-computable gain and pole;
    the full trajectories are asserted pointwise, and the auto-created
    junction is asserted to exist in the compiled system.
"""
import os
import numpy as np
from khimsim import (System, Simulator, Constant, Integrator, Gain,
                     TransferFunction, Sum)


def main():
    # ---- (a) unity negative feedback around an integrator -------------------
    sys_a = System()
    ref_a = sys_a.add(Constant(1.0, name="ref"))
    plant_a = Integrator(name="plant")
    loop_a = sys_a.feedback(plant_a)          # junction created, unity path
    ref_a[0] >> loop_a.input

    res_a = Simulator(sys_a).run(0.0, 6.0, dt_max=0.01)
    y_a = res_a[loop_a.output]                 # read the loop at its handle
    err_a = np.max(np.abs(y_a - (1.0 - np.exp(-res_a.t))))
    print(f"(a) unity loop: max |sim - (1 - e^-t)| = {err_a:.3e}")
    assert err_a < 1e-6

    # the auxiliary Sum was created and registered automatically
    assert isinstance(loop_a.junction, Sum)
    assert loop_a.junction in sys_a.blocks
    assert np.array_equal(y_a, res_a[plant_a])

    # ---- (b) plant + sensor in the feedback path ----------------------------
    K, TAU, H = 2.0, 0.5, 3.0
    sys_b = System()
    ref_b = sys_b.add(Constant(1.0, name="ref"))
    plant_b = TransferFunction([K], [TAU, 1.0], name="plant")
    sensor = Gain(H, name="sensor")
    loop_b = sys_b.feedback(plant_b, sensor)
    ref_b[0] >> loop_b.input

    res_b = Simulator(sys_b).run(0.0, 1.0, dt_max=0.002)
    gain_cl = K / (1.0 + K * H)                          # 2/7
    pole_cl = (1.0 + K * H) / TAU                        # 14
    y_exact = gain_cl * (1.0 - np.exp(-pole_cl * res_b.t))
    err_b = np.max(np.abs(res_b[loop_b.output] - y_exact))
    print(f"(b) sensor loop: gain {gain_cl:.4f}, pole -{pole_cl:g}, "
          f"max error = {err_b:.3e}")
    assert err_b < 1e-6

    _plot(res_a, loop_a, res_b, loop_b, gain_cl)
    print("ex18 OK -- all assertions passed")


def _plot(res_a, loop_a, res_b, loop_b, gain_cl):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots()
    res_a.plot(loop_a.output, ax=ax)          # SimulationResult.plot reuse
    res_b.plot(loop_b.output, ax=ax)
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.axhline(gain_cl, color="r", ls=":", lw=1, label="K/(1+KH)")
    ax.legend()
    ax.set_title("sys.feedback(): auto-created junction, loop handles")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex18_feedback_connection.png")
    fig.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
