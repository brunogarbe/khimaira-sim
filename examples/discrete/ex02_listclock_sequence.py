"""
Example 12 -- Scheduled test sequence via ListClock
===================================================

# THE MODEL
    A source block whose value is CHANGED BY SCHEDULED HANDLERS at known
    instants, feeding an integrator:

        v(t) = 0   on [0, 1)      (initial)
        v(t) = 1   on [1, 2.5)    (handler at t = 1.0)
        v(t) = 3   on [2.5, 4)    (handler at t = 2.5)
        v(t) = 2   on [4, 6)      (handler at t = 4.0)
        STOP       at t = 6       (handler raises StopSimulation)

# WHY IT MATTERS
    Test sequences, setpoint schedules, fault injection ("open the valve
    at t=10, trip the breaker at t=25") are how real simulation studies
    are scripted. The ListClock is the right tool: it declares the exact
    instants AHEAD of time, so the engine splits the integration there --
    no event root-finding, no smearing of the jumps -- and each handler
    runs exactly once at its instant. It also demonstrates the clean-stop
    protocol: raising StopSimulation inside any handler ends the run
    gracefully (history is kept, finish() hooks still run).

# HOW IT IS SOLVED
    ListClock.at(time, handler) registers one-off callbacks; the clock is
    attached to the System with add_clock(). The Scheduler merges its
    ticks into the region boundaries, and the Simulator invokes the
    handlers at each region start before integrating.

# VERIFICATION (analytic)
    The integral of a piecewise-constant input is piecewise LINEAR with
    breakpoints exactly at the scheduled times:

        y(t) = sum_i v_i * max(0, min(t, t_{i+1}) - t_i)

    Asserted pointwise, plus the early-stop time t_end = 6 (not 10).
"""
import argparse
from pathlib import Path
import numpy as np
from khimsim import (System, Simulator, Constant, Integrator, ListClock,
                     StopSimulation)
from khimsim.auxiliar import check_signal_similarity


def out_idx(sys, blk, port=0):
    return sys.blocks_spec[blk].output_index[port]


# (start, value) schedule; last entry stops the run
SCHEDULE = [(1.0, 1.0), (2.5, 3.0), (4.0, 2.0)]
T_STOP = 6.0


def create_system_and_simulate(show_plot=False):
    sys = System()
    source = sys.add(Constant(0.0, name="setpoint"))
    integ = sys.add(Integrator(initial_value=0.0, name="integrator"))
    sys.connect(source, 0, integ, 0)

    seq = ListClock(name="sequence")
    for t_i, v_i in SCHEDULE:
        # default-arg trick captures v_i by value, not by reference
        seq.at(t_i, lambda t, v=v_i: setattr(source, "value",
                                             np.array([v], dtype=float)))

    def stop(t):
        raise StopSimulation
    seq.at(T_STOP, stop)

    sys.add_clock(seq)

    res = Simulator(sys).run(0.0, 10.0, dt_max=0.02)
    t = res.t
    y_sim = res[integ]

    # ---- the run must have stopped at t = 6, not 10 ------------------------
    print(f"simulation ended at t = {t[-1]}")
    assert abs(t[-1] - T_STOP) < 1e-9, "StopSimulation handler must end the run at 6"

    # ---- piecewise-linear analytic integral --------------------------------
    times = [s[0] for s in SCHEDULE] + [T_STOP]
    values = [0.0] + [s[1] for s in SCHEDULE]      # value active BEFORE each time
    breaks = [0.0] + times

    def y_exact_fn(tq):
        acc = 0.0
        for v, a, b in zip(values, breaks[:-1], breaks[1:]):
            acc += v * max(0.0, min(tq, b) - a)
        return acc

    y_exact = np.array([y_exact_fn(tq) for tq in t])
    
    assert check_signal_similarity(t, y_sim, t, y_exact, atol=1e-8), \
            "integrator output deviates from analytic piecewise-linear integral"

    # each scheduled instant appears exactly in the time grid (region split)
    for t_i, _ in SCHEDULE:
        assert np.any(np.abs(t - t_i) < 1e-9), f"no exact sample at t={t_i}"

    # final value: 0*1 + 1*1.5 + 3*1.5 + 2*2 = 10
    assert abs(y_sim[-1] - 10.0) < 1e-8

    _plot(t, y_sim, y_exact, show_plot)
    print("-- all assertions passed --")


def _plot(t, y_sim, y_exact, show_plot=False):
    try:
        import matplotlib
        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, y_sim, label="integrator output")
    plt.plot(t, y_exact, "k--", lw=1, label="analytic piecewise integral")
    for t_i, _ in SCHEDULE:
        plt.axvline(t_i, color="0.8", lw=1)
    plt.axvline(T_STOP, color="r", ls=":", lw=1, label="StopSimulation")
    plt.xlabel("t [s]"); plt.legend(); plt.title("Scheduled sequence via ListClock")
    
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
