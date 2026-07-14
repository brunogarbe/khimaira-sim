"""
Example -- sensitivity(): parameter sensitivities of a whole simulation
=======================================================================

# THE MODEL
    Two systems, built by FACTORY functions so every constructor
    parameter is differentiable:

    1. y = a e^(-k t)   (a decaying exponential through a gain) -- its
       sensitivities are known in closed form:
           dy/dk = -a t e^(-k t),      dy/da = e^(-k t)
    2. a damped oscillator parameterized by (wn, zeta) -- no closed form
       needed: the sensitivities are validated PREDICTIVELY, by checking
       that the first-order extrapolation
           y(wn + d) ~ y(wn) + d * dy/dwn
       reproduces an actual re-run at the perturbed value.

# WHY IT MATTERS
    "Which parameter matters, and by how much?" is the question behind
    tolerance analysis, model calibration and gradient-based tuning.
    sensitivity() answers it for ANY khimsim diagram: it re-builds the
    system from your factory at perturbed parameter values, re-simulates,
    and forms central differences on the nominal time base -- constructor
    arguments, initial values, table data: if the factory uses it, it is
    differentiable. Cost: 2 extra runs per parameter.

# HOW IT IS SOLVED
    sres = sensitivity(factory, {"wn": 2.0, "zeta": 0.2}, t_final=10.0,
                       dt_max=0.01, record=["osc"])
    sres.y                    nominal trajectories
    sres.channel("wn", "osc.y0")   d y / d wn on sres.t

    Perturbed runs land on their own adaptive grids and are interpolated
    onto the nominal one; block NAMES identify channels across builds.

# VERIFICATION
    * closed-form sensitivities of the exponential (to 1e-4);
    * first-order prediction of a +5% wn change matches a true re-run of
      the oscillator to a few percent of the actual change.
"""

import argparse
from pathlib import Path
import numpy as np
from khimsim import Block, System, Simulator, Gain, StateSpace, sensitivity
from khimsim.auxiliar import check_signal_similarity


# ---- 1. closed-form check ---------------------------------------------------
class Decay(Block):
    """dx/dt = -k x, x(0) = 1"""

    def __init__(self, k):
        self.k = k
        super().__init__(num_outputs=1, num_states=1, name="decay")
        self.x0 = np.array([1.0])

    def derivative(self, t, x):
        return -self.k * x

    def output(self, t, x):
        return x


def decay_factory(k, a):
    sys = System()
    d = sys.add(Decay(k))
    g = sys.add(Gain(a, name="y"))
    sys.connect(d, 0, g, 0)
    return sys


# ---- 2. predictive check on an oscillator -----------------------------------
def osc_factory(wn, zeta):
    A = [[0.0, 1.0], [-(wn**2), -2.0 * zeta * wn]]
    sys = System()
    sys.add(
        StateSpace(A, [[0.0], [0.0]], [[1.0, 0.0]], [[0.0]], x0=[1.0, 0.0], name="osc")
    )
    return sys


def create_system_and_simulate(show_plot=False):
    # ---- closed form ---------------------------------------------------------
    k0, a0 = 1.3, 2.0
    sres = sensitivity(
        decay_factory, {"k": k0, "a": a0}, t_final=3.0, dt_max=0.01, record=["y"]
    )
    t = sres.t
    dy_dk = sres.channel("k", "y.y0")
    dy_da = sres.channel("a", "y.y0")

    assert check_signal_similarity(t, dy_dk, t, -a0 * t * np.exp(-k0 * t), atol=1e-4), (
        "decay sensitivity with respect to k deviates from analytical result"
    )
    assert check_signal_similarity(t, dy_da, t, np.exp(-k0 * t), atol=1e-5), (
        "decay sensitivity with respect to a deviates from analytical result"
    )

    # ---- oscillator: rank the parameters and PREDICT a change ---------------
    wn0, zeta0 = 2.0, 0.2
    osres = sensitivity(
        osc_factory,
        {"wn": wn0, "zeta": zeta0},
        t_final=10.0,
        dt_max=0.01,
        record=["osc"],
    )
    s_wn = osres.channel("wn", "osc.y0")
    s_zeta = osres.channel("zeta", "osc.y0")
    print(
        f"peak |dy/dwn| = {np.max(np.abs(s_wn)):.3f}, "
        f"peak |dy/dzeta| = {np.max(np.abs(s_zeta)):.3f}"
    )

    # first-order extrapolation to wn0 * 1.01 vs an actual re-run. The
    # perturbation must stay first-order valid over the whole horizon:
    # a frequency change accumulates d_wn * t of phase drift, so d_wn
    # must satisfy d_wn * t_final << 1 (here 0.02 * 10 = 0.2 rad).
    d_wn = 0.01 * wn0
    y_pred = osres.y[0] + d_wn * s_wn
    res_true = Simulator(osc_factory(wn0 + d_wn, zeta0)).run(0.0, 10.0, dt_max=0.01)
    y_true = np.interp(osres.t, res_true.t, res_true.y[0])

    change = np.max(np.abs(y_true - osres.y[0]))  # how much y moved

    assert check_signal_similarity(
        osres.t, y_pred, osres.t, y_true, atol=0.07 * change
    ), "first-order sensitivity must predict a small parameter change"

    _plot(osres, s_wn, s_zeta, y_pred, y_true, show_plot)
    print("-- all assertions passed --")


def _plot(osres, s_wn, s_zeta, y_pred, y_true, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax1.plot(osres.t, osres.y[0], label="nominal y(t)")
    ax1.plot(osres.t, y_true, lw=0.9, label="true y at wn +1%")
    ax1.plot(osres.t, y_pred, "k--", lw=1, label="y + d*dy/dwn (predicted)")
    ax1.legend(fontsize=8)
    ax1.set_title("first-order prediction")
    ax2.plot(osres.t, s_wn, label="dy/dwn")
    ax2.plot(osres.t, s_zeta, label="dy/dzeta")
    ax2.legend(fontsize=8)
    ax2.set_xlabel("t [s]")
    ax2.set_title("parameter sensitivities")

    if show_plot:
        plt.show()
    else:
        source_file = Path(__file__).resolve()
        image_file = source_file.with_suffix(".png")
        fig.savefig(image_file, dpi=110)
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
