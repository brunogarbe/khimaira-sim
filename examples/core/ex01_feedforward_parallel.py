"""
Example 08 -- Feedforward parallel paths (signal routing / MIMO fan-out)
========================================================================

THE MODEL
    One source fans out into two branches evaluated simultaneously and
    recombined downstream:

                    +--> Gain G ------------+
        step u(t) --|                       +--> Sum(+,+) --> y
                    +--> LPF 1/(tau s + 1) -+

    The gain branch is instantaneous (static feedforward); the filter
    branch responds with a first-order lag.

WHY IT MATTERS
    Fan-out and recombination is the basic ROUTING pattern behind every
    real diagram: feedforward + feedback control, parallel PID paths,
    complementary filters (the low-pass + high-pass split used in sensor
    fusion is exactly this diagram). It also shows what connect() means:
    one output port may drive any number of input ports, and blocks are
    evaluated in dependency order so both branches see the same input at
    the same instant.

HOW IT IS SOLVED
    compile() builds the dependency graph: Step -> {Gain, LPF} -> Sum.
    Gain and Sum are direct-feedthrough, the LPF is not; there is no
    cycle, so a topological order exists and each output pass evaluates
    the diagram once per solver time.

VERIFICATION (analytic)
    For a step of height V at t0 (zero initial filter state):

        y(t) = 0                                        t <  t0
        y(t) = V [ G + 1 - e^(-(t - t0)/tau) ]          t >= t0

    i.e. an instantaneous jump of G*V (the static path) followed by the
    exponential catch-up of the filtered path. Asserted pointwise.
"""
import os
import numpy as np
from khimsim import System, Simulator, Step, Gain, Sum, TransferFunction


def out_idx(sys, blk, port=0):
    return sys.blocks_spec[blk].output_index[port]


def main():
    G, tau, V, t0 = 0.5, 0.4, 1.0, 0.5

    sys = System()
    src = sys.add(Step(step_time=t0, initial_value=0.0, final_value=V, name="step"))
    gain = sys.add(Gain(G, name="static_path"))
    lpf = sys.add(TransferFunction(num=[1.0], den=[tau, 1.0], name="filtered_path"))
    add = sys.add(Sum(signs="++", name="recombine"))

    sys.connect(src, 0, gain, 0)       # one output port ...
    sys.connect(src, 0, lpf, 0)        # ... fans out to two inputs
    sys.connect(gain, 0, add, 0)
    sys.connect(lpf, 0, add, 1)

    sim = Simulator(sys)
    t, y = sim.run(0.0, 5.0, dt_max=0.01)   # > 11 tau past t0: fully settled

    y_sum = y[out_idx(sys, add), :]
    y_exact = np.where(t >= t0, V * (G + 1.0 - np.exp(-(t - t0) / tau)), 0.0)

    err = np.max(np.abs(y_sum - y_exact))
    print(f"max |sim - analytic| = {err:.3e}")
    assert err < 1e-6

    # the static path makes y jump by exactly G*V at t0 ...
    i0 = np.where(np.abs(t - t0) < 1e-9)[0]
    assert len(i0) > 0, "solver did not stop exactly at the step instant"
    assert abs(y_sum[i0[-1]] - G * V) < 1e-6, "instantaneous feedforward jump wrong"

    # ... and the total settles to (G + 1) V (both branches at DC gain)
    assert abs(y_sum[-1] - (G + 1.0) * V) < 1e-4

    _plot(t, y[out_idx(sys, gain), :], y[out_idx(sys, lpf), :], y_sum, y_exact)
    print("ex08 OK -- all assertions passed")


def _plot(t, y_g, y_f, y_sum, y_exact):
    try:
        import matplotlib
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
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex08_feedforward_parallel.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
