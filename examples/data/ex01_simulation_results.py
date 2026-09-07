"""
Example 01 -- SimulationResult: ergonomic access to simulation data
===================================================================

# THE MODEL
    A relay (thresholds +-1, outputs +-2) driven by the sine 2 sin(t),
    feeding both a single integrator and a double integrator:

        sine --> relay --+--> integrator            (1 output)
                         +--> double integrator     (2 outputs: pos, vel)

    The relay switches at exactly known instants (2 sin t = +-1), so both
    the event log and every trajectory have closed forms.

# WHY IT MATTERS
    Getting numbers OUT of a simulation used to mean bookkeeping global
    row indices into the (num_outputs x N) output matrix -- fragile the
    moment a block is added. Simulator.run() returns a SimulationResult
    that resolves rows for you: index it with the block object, with a
    port (block[i]), or with the block's name string; the time base is
    res.t, located events are res.events, and to_pandas() exports a
    labelled DataFrame for the analysis stack. It stays a drop-in
    replacement: `t, y = sim.run(...)` still unpacks like the old tuple.

# HOW IT IS SOLVED
    The result object keeps the compiled System reference and translates
    every lookup through blocks_spec (following flattened SubSystem
    boundaries when needed). Nothing is copied -- lookups are views into
    the same output matrix.

# VERIFICATION (analytic)
    * relay switching instants: 2 sin t crosses +1 at t = pi/6 (ON) and
      -1 at t = 7 pi/6 (OFF), then ON again at 13 pi/6 -- asserted
      against res.events to 1e-6;
    * the integrator trajectory is the exact piecewise-linear integral of
      the +-2 square wave defined by those instants;
    * every access style (block / port / name / raw matrix) must return
      the same data; tuple unpacking must match res.t / res.y exactly.
"""

import argparse
from pathlib import Path
import numpy as np
from khimsim import System, Simulator, Sine, Relay, Integrator, SecondOrderIntegrator
from khimsim.auxiliar import check_signal_similarity


def create_system_and_simulate(show_plot=False):
    sys = System()
    src = sys.add(Sine(amplitude=2.0, frequency=1.0, name="src"))
    relay = sys.add(
        Relay(
            switch_on=1.0,
            switch_off=-1.0,
            on_output=2.0,
            off_output=-2.0,
            initial_state=False,
            name="relay",
        )
    )
    integ = sys.add(Integrator(name="integ"))
    soi = sys.add(SecondOrderIntegrator(name="soi"))
    sys.connect(src, 0, relay, 0)
    sys.connect(relay, 0, integ, 0)
    sys.connect(relay, 0, soi, 0)

    sim = Simulator(sys)
    res = sim.run(0.0, 8.0, dt_max=0.01)
    print(res)  # informative __repr__

    # ---- 1. backward compatibility: unpacks like the old (t, y) tuple ------
    t, y = res
    assert t is res.t and y is res.y
    assert y.shape == (sys.total_num_outputs, len(t))

    # ---- 2. every lookup style returns the same rows ------------------------
    assert np.array_equal(res[integ], res["integ"])  # object == name
    assert np.array_equal(res[integ], res[integ[0]])  # block == port
    assert res[soi].shape == (2, len(res.t))  # multi-output: 2-D
    assert np.array_equal(res[soi][1], res[soi[1]])  # row == port ref

    # the double integrator's velocity integrates the same signal as integ
    assert np.max(np.abs(res[soi[1]] - res[integ])) < 1e-9

    # ---- 3. events are logged with exact, analytic instants ----------------
    t_expected = [np.pi / 6, 7 * np.pi / 6, 13 * np.pi / 6]
    t_events = [te for te, blk, h in res.events]
    print(
        "relay switchings:",
        [f"{te:.6f}" for te in t_events],
        "(analytic:",
        [f"{te:.6f}" for te in t_expected],
        ")",
    )
    assert len(t_events) == len(t_expected)
    assert np.max(np.abs(np.array(t_events) - t_expected)) < 1e-6

    # ---- 4. trajectory against the closed-form piecewise integral ----------
    breaks = [0.0] + t_expected + [res.t[-1]]
    slopes = [-2.0, 2.0, -2.0, 2.0]  # relay output per segment
    y_exact = np.zeros_like(res.t)
    y0 = 0.0
    for a, b, s in zip(breaks[:-1], breaks[1:], slopes):
        seg = (res.t >= a - 1e-12) & (res.t <= b + 1e-12)
        y_exact[seg] = y0 + s * (res.t[seg] - a)
        y0 += s * (b - a)

    assert check_signal_similarity(res.t, res[integ], res.t, y_exact, atol=1e-5), (
        "integrator output deviates from piecewise-linear closed form"
    )

    # ---- 5. pandas export (optional dependency) -----------------------------
    try:
        df = res.to_pandas()
        assert list(df.columns) == [
            "src.y",
            "relay.y",
            "integ.y0",
            "soi.pos",
            "soi.vel",
        ]
        assert df.index.name == "t" and len(df) == len(res.t)
        assert np.array_equal(df["integ.y0"].to_numpy(), res[integ])
        print(f"to_pandas(): DataFrame {df.shape}, columns {list(df.columns)}")
    except ImportError:
        print("pandas not installed -- to_pandas() demo skipped")

    _plot(res, src, relay, integ, show_plot)
    print("-- all assertions passed --")


def _plot(res, src, relay, integ, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure(figsize=(9, 4))
    plt.plot(res.t, res[src], lw=0.8, label="sine")
    plt.step(res.t, res[relay], where="post", lw=0.8, label="relay")
    plt.plot(res.t, res[integ], label="integrator")
    for te, blk, h in res.events:
        plt.axvline(te, color="0.85", lw=0.8, zorder=0)
    plt.xlabel("t [s]")
    plt.legend()
    plt.title("SimulationResult: res[block], res.t, res.events")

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
