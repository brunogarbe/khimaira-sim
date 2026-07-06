"""
Example 24 -- 1-D and 2-D lookup tables
=======================================

THE MODEL
    Two table-driven nonlinearities:

    1-D: an NTC-thermistor-style calibration curve -- resistance sampled
         at a few temperatures, evaluated by piecewise-LINEAR
         interpolation, with the end values held outside the grid ('clip')
         or the end slopes extended ('linear').

    2-D: an engine torque map  T(rpm, throttle)  -- the classic use of a
         2-D table -- evaluated by BILINEAR interpolation over a
         rectangular grid.

WHY IT MATTERS
    Lookup tables are how measured reality enters a simulation: dyno maps,
    pump curves, sensor calibrations, aerodynamic coefficients. There is
    no formula -- only data -- and the interpolation scheme becomes part
    of the model. Two properties matter and are verified here: the table
    reproduces its own breakpoints exactly, and bilinear interpolation is
    EXACT for any function of the form a + bx + cy + dxy (so a table
    built from such a function is a closed-form reference everywhere in
    the grid, not just at the nodes).

HOW IT IS SOLVED
    LookupTable1D / LookupTable2D are ordinary direct-feedthrough blocks:
    output() interpolates whatever u the solver supplies at each instant,
    so they compose with any source or feedback loop.

VERIFICATION (analytic)
    * 1-D: driven by a ramp u = 10 t, the output must equal the exact
      piecewise-linear map at every sample, including the clipped region
      beyond the last breakpoint; the 'linear' variant must extend the
      end slope exactly.
    * 2-D: a table built from f(x,y) = 30 + 2x + 0.5y - 0.03xy, driven by
      two sines that roam the grid interior, must reproduce f(x(t), y(t))
      to machine precision at every sample (bilinear exactness).
"""
import os
import numpy as np
from khimsim import (System, Simulator, Ramp, Sine,
                     LookupTable1D, LookupTable2D)


def main():
    # ---------------- 1-D table --------------------------------------------
    bp = [0.0, 20.0, 40.0, 60.0]          # temperature [C]
    vals = [100.0, 80.0, 50.0, 10.0]      # resistance [kOhm]

    sys1 = System()
    temp = sys1.add(Ramp(slope=10.0, name="temp_sweep"))       # u = 10 t
    lut = sys1.add(LookupTable1D(bp, vals, name="thermistor"))
    sys1.connect(temp, 0, lut, 0)

    res1 = Simulator(sys1).run(0.0, 7.0, dt_max=0.01)          # sweeps past 60
    u = 10.0 * res1.t
    y_exact = np.interp(u, bp, vals)                            # clips at ends
    err = np.max(np.abs(res1[lut] - y_exact))
    print(f"1-D table: max |sim - exact piecewise-linear| = {err:.3e}")
    assert err < 1e-12

    # clipped region actually reached and held at the last value
    assert np.allclose(res1[lut][u > 60.0 + 1e-9], vals[-1])

    # 'linear' extrapolation extends the last segment's slope exactly
    lin = LookupTable1D(bp, vals, extrapolation="linear")
    slope_end = (vals[-1] - vals[-2]) / (bp[-1] - bp[-2])       # -2 kOhm/C
    assert np.allclose(lin.output(0.0, np.array([70.0])),
                       [vals[-1] + slope_end * 10.0])
    slope_0 = (vals[1] - vals[0]) / (bp[1] - bp[0])             # -1 kOhm/C
    assert np.allclose(lin.output(0.0, np.array([-10.0])),
                       [vals[0] - slope_0 * 10.0])

    # ---------------- 2-D table --------------------------------------------
    def torque(x, y):                     # bilinear-exact reference surface
        return 30.0 + 2.0 * x + 0.5 * y - 0.03 * x * y

    x_bp = np.linspace(0.0, 100.0, 5)     # throttle [%]
    y_bp = np.linspace(500.0, 3500.0, 7)  # speed [rpm]
    table = [[torque(x, y) for y in y_bp] for x in x_bp]

    sys2 = System()
    thr = sys2.add(Sine(amplitude=30.0, frequency=1.0, bias=50.0,
                        name="throttle"))
    rpm = sys2.add(Sine(amplitude=1000.0, frequency=0.7, phase=1.0,
                        bias=2000.0, name="speed"))
    tmap = sys2.add(LookupTable2D(x_bp, y_bp, table, name="torque_map"))
    sys2.connect(thr, 0, tmap, 0)
    sys2.connect(rpm, 0, tmap, 1)

    res2 = Simulator(sys2).run(0.0, 10.0, dt_max=0.01)
    x_t = 50.0 + 30.0 * np.sin(res2.t)
    y_t = 2000.0 + 1000.0 * np.sin(0.7 * res2.t + 1.0)
    z_exact = torque(x_t, y_t)
    err2 = np.max(np.abs(res2[tmap] - z_exact))
    print(f"2-D table: max |sim - analytic surface| = {err2:.3e}")
    assert err2 < 1e-9, "bilinear interpolation must be exact for a+bx+cy+dxy"

    _plot(res1, lut, u, res2, tmap, z_exact)
    print("ex24 OK -- all assertions passed")


def _plot(res1, lut, u, res2, tmap, z_exact):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(u, res1[lut], label="LookupTable1D output")
    ax1.set_xlabel("input u"); ax1.set_ylabel("y")
    ax1.set_title("1-D table (clip beyond the grid)")
    ax1.legend()
    ax2.plot(res2.t, res2[tmap], label="LookupTable2D output")
    ax2.plot(res2.t, z_exact, "k--", lw=1, label="analytic surface")
    ax2.set_xlabel("t [s]"); ax2.set_title("2-D torque map along a trajectory")
    ax2.legend()
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex24_lookup_tables.png")
    fig.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
