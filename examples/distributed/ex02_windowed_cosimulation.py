"""
Example 02 -- Windowed co-simulation with state carried across macro-steps
==========================================================================

# THE MODEL
    The same two thermal zones sharing a wall as example 01,

        Ca dTa/dt = Qa + Kw (Tb - Ta) - La (Ta - T0)
        Cb dTb/dt = Qb + Kw (Ta - Tb) - Lb (Tb - T0)

    but advanced by WINDOWED co-simulation: the time axis is marched in
    macro-steps of size H, each partition is solved over one window, their
    boundary signals are exchanged, and each partition's continuous state is
    carried into the next window.

# WHY IT MATTERS
    Full-interval waveform relaxation (example 01) re-runs the whole horizon
    every sweep -- costly for long runs. Windowed co-simulation instead
    marches forward, exchanging boundary data every H seconds, which is how
    real co-simulation masters (and the FMI standard) work. The trade-off is
    explicit and controllable: with one relaxation pass per window the
    coupling error is O(H), so HALVING the macro-step roughly halves the
    error. Carrying state across windows needs each partition's final state,
    which the DistributedSimulator captures through a Solver wrapper WITHOUT
    the core Simulator/System ever exposing it -- and it restores the user's
    block x0 afterwards, so the systems are left untouched.

# HOW IT IS SOLVED
    DistributedSimulator(dsys, window=H, window_sweeps=k): the interval is
    split into H-windows; each window runs k relaxation passes; between
    windows the captured continuous state seeds the next window.

# VERIFICATION
    1. A fine macro-step (small H) reproduces the monolithic reference.
    2. The coupling error is shown to SHRINK as H shrinks (the O(H)
       trade-off), verified by comparing a coarse-H and a fine-H run against
       the monolithic solution -- the clean macro-step scaling that an
       adaptive full-interval grid cannot demonstrate.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import (
    Block,
    System,
    Simulator,
    BoundaryInput,
    DistributedSystem,
    DistributedSimulator,
    GaussSeidelCoupling,
)
from khimsim.auxiliar import check_signal_similarity

CA, CB = 2.0, 1.0
KW = 0.5
LA, LB = 0.10, 0.15
T0 = 15.0
QA, QB = 3.0, 0.0
TA0, TB0 = 15.0, 15.0
T_END = 20.0


class ThermalZone(Block):
    def __init__(self, C, L, Q, T_init, name):
        self.C, self.L, self.Q = C, L, Q
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            num_states=1,
            name=name,
            inputs=[("T_peer", "degC")],
            outputs=[("T", "degC")],
        )
        self.x0 = np.array([T_init])

    def derivative(self, t, x, u):
        T, T_peer = x[0], u[0]
        return np.array([(self.Q + KW * (T_peer - T) - self.L * (T - T0)) / self.C])

    def output(self, t, x):
        return x


def build_monolithic():
    sys = System()
    za = sys.add(ThermalZone(CA, LA, QA, TA0, "zoneA"))
    zb = sys.add(ThermalZone(CB, LB, QB, TB0, "zoneB"))
    za[0] >> zb[0]
    zb[0] >> za[0]
    return sys, za, zb


def build_distributed():
    sysA = System()
    za = sysA.add(ThermalZone(CA, LA, QA, TA0, "zoneA"))
    tb_in = sysA.add(BoundaryInput(initial_value=TB0, name="Tb_in"))
    tb_in[0] >> za[0]

    sysB = System()
    zb = sysB.add(ThermalZone(CB, LB, QB, TB0, "zoneB"))
    ta_in = sysB.add(BoundaryInput(initial_value=TA0, name="Ta_in"))
    ta_in[0] >> zb[0]

    dsys = DistributedSystem()
    dsys.add_partition("A", sysA)
    dsys.add_partition("B", sysB)
    dsys.link(za[0], ta_in)
    dsys.link(zb[0], tb_in)
    return dsys, za, zb


def _windowed_error(H, window_sweeps, ref, za_ref):
    dsys, za_d, _ = build_distributed()
    res = DistributedSimulator(
        dsys,
        coupling=GaussSeidelCoupling(),
        window=H,
        window_sweeps=window_sweeps,
        tol=1e-9,
    ).run(t_start=0.0, t_final=T_END, dt_max=0.02)
    rA = res["A"]
    ref_on_grid = np.interp(rA.t, ref.t, ref[za_ref])
    return res, rA, np.max(np.abs(rA[za_d] - ref_on_grid))


def create_system_and_simulate(show_plot=False):
    sys_mono, za_m, zb_m = build_monolithic()
    ref = Simulator(sys_mono).run(t_start=0.0, t_final=T_END, dt_max=0.02)

    # ---- 1. a fine macro-step reproduces the monolithic reference -----------
    res_fine, rA_fine, err_fine = _windowed_error(0.1, 4, ref, za_m)
    print(f"windowed H=0.1, 4 sweeps/window: max |T_A - monolithic| = {err_fine:.2e}")
    assert check_signal_similarity(
        rA_fine.t, rA_fine["zoneA"], ref.t, ref[za_m], atol=1e-3
    ), "windowed result deviates from the monolithic reference"
    # the merged trajectory spans the whole interval and starts at x0
    assert abs(rA_fine.t[0]) < 1e-9 and abs(rA_fine.t[-1] - T_END) < 1e-6
    assert abs(rA_fine["zoneA"][0] - TA0) < 1e-9

    # ---- 2. coupling error shrinks with the macro-step (the O(H) trade-off) -
    _, _, err_coarse = _windowed_error(0.5, 1, ref, za_m)
    _, _, err_half = _windowed_error(0.25, 1, ref, za_m)
    _, _, err_quart = _windowed_error(0.125, 1, ref, za_m)
    print(
        f"1 sweep/window: err(H=0.5)={err_coarse:.2e}, "
        f"err(H=0.25)={err_half:.2e}, err(H=0.125)={err_quart:.2e}"
    )
    assert err_half < err_coarse and err_quart < err_half, (
        "coupling error must shrink as the macro-step shrinks"
    )
    # roughly first-order: each halving of H cuts the error by ~2x
    assert err_quart < err_coarse / 3.0

    _plot(
        ref,
        za_m,
        zb_m,
        res_fine,
        show_plot,
        Hs=[0.5, 0.25, 0.125],
        errs=[err_coarse, err_half, err_quart],
    )
    print("-- all assertions passed --")


def _plot(ref, za_m, zb_m, res_fine, show_plot, Hs, errs):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    rA, rB = res_fine["A"], res_fine["B"]
    # left panel: plot the monolithic reference and the windowed partitions
    # straight from their results onto the shared subplot axes
    ref.plot(za_m, zb_m, ax=ax1)
    rA.plot("zoneA", ax=ax1)
    rB.plot("zoneB", ax=ax1)
    ax1.set_xlabel("t [s]")
    ax1.set_ylabel("temperature [degC]")
    ax1.legend(fontsize=8)
    ax1.set_title("windowed co-simulation (H=0.1)")

    ax2.loglog(Hs, errs, "o-", label="measured error")
    ax2.loglog(
        Hs, [errs[0] * (h / Hs[0]) for h in Hs], "k:", lw=1, label="O(H) reference"
    )
    ax2.set_xlabel("macro-step H")
    ax2.set_ylabel("max error vs monolithic")
    ax2.legend(fontsize=8)
    ax2.set_title("coupling error is O(H)")

    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
