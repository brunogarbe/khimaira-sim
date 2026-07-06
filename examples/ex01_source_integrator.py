"""
Example 01 -- Source -> Integrator: the smallest possible simulation
====================================================================

THE MODEL
    A sinusoidal source drives a pure integrator:

        u(t) = A sin(w t)          (Sine block, w in rad/s)
        y(t) = integral_0^t u ds   (Integrator block, y(0) = 0)

WHY IT MATTERS
    This is the "hello world" of block-diagram simulation. It exercises the
    three fundamental steps every model goes through: adding blocks to a
    System, wiring an output port to an input port with connect(), and
    driving the compiled system through the Simulator. Because the answer
    is known in closed form, it also calibrates your trust in the solver's
    accuracy before you move on to models you *can't* check by hand.

HOW IT IS SOLVED
    The Integrator contributes one continuous state, so Simulator.run()
    dispatches to the hybrid loop (simulate_scipy), which wraps
    scipy.integrate.solve_ivp (RK45, rtol=1e-8 by default). The Sine block
    is stateless: its output is evaluated exactly at whatever times the
    adaptive stepper requests.

VERIFICATION (analytic)
    integral_0^t A sin(w s) ds = A (1 - cos(w t)) / w
    The simulated trajectory must match this everywhere to ~1e-6.
"""
import os
import numpy as np
from khimsim import System, Simulator, Sine, Integrator


def out_idx(sys, blk, port=0):
    """Global row of y_array holding this block's output port."""
    return sys.blocks_spec[blk].output_index[port]


def main():
    A, w = 2.0, 3.0          # amplitude, angular frequency [rad/s]

    sys = System()
    src = sys.add(Sine(amplitude=A, frequency=w, name="source"))
    integ = sys.add(Integrator(initial_value=0.0, name="integrator"))
    sys.connect(src, 0, integ, 0)

    sim = Simulator(sys)
    t, y = sim.run(t_start=0.0, t_final=10.0, dt_max=0.01)

    y_sim = y[out_idx(sys, integ), :]
    y_exact = A * (1.0 - np.cos(w * t)) / w

    err = np.max(np.abs(y_sim - y_exact))
    print(f"max |simulated - analytic| = {err:.3e}")
    assert err < 1e-6, f"integrator output deviates from analytic result: {err:.3e}"

    _plot(t, y[out_idx(sys, src), :], y_sim, y_exact)
    print("ex01 OK -- all assertions passed")


def _plot(t, u, y_sim, y_exact):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, u, label="source  u(t)")
    plt.plot(t, y_sim, label="integrator output")
    plt.plot(t, y_exact, "k--", lw=1, label="analytic  A(1-cos wt)/w")
    plt.xlabel("t [s]"); plt.legend(); plt.title("Source -> Integrator")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex01_source_integrator.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
