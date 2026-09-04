"""
Example 01 -- Distributed co-simulation by waveform relaxation
==============================================================

# THE MODEL
    Two thermal zones sharing a wall -- the kind of model that in practice
    is owned by two different teams / tools and must be co-simulated:

        Ca dTa/dt = Qa + Kw (Tb - Ta) - La (Ta - T0)
        Cb dTb/dt = Qb + Kw (Ta - Tb) - Lb (Tb - T0)

    Zone A has a heater (Qa > 0); zone B is heated only through the wall
    (coupling Kw). Each zone knows the OTHER zone's temperature only as a
    boundary signal.

# WHY IT MATTERS
    A monolithic Simulator integrates one global state vector -- it cannot
    split a model across independently-solved partitions, nor let each part
    use its own integrator. The DistributedSimulator does exactly that,
    WITHOUT any change to the core classes: each zone is an ordinary System
    run by its own Simulator with its OWN Solver, and the two are coupled
    through BoundaryInput blocks by waveform relaxation (a Picard iteration
    over the whole interval) until their shared signals stop changing. Here
    zone A is integrated by the scipy-free ClaudeSolver and zone B by the
    default ScipySolver -- mixed-solver simulation, which is the whole point.

# HOW IT IS SOLVED
    - build each zone as a one-state Block with the peer temperature as its
      input; wrap it in a System together with a BoundaryInput standing in
      for the peer;
    - DistributedSystem registers both partitions (each with its solver) and
      the two links carrying each zone's temperature into the other's
      BoundaryInput;
    - DistributedSimulator sweeps until the boundary residual < tol.

# VERIFICATION
    The distributed result is compared to the MONOLITHIC run of the same two
    zones cross-wired in a single System. Waveform relaxation must converge
    (res.converged) and the per-zone trajectories must match the monolithic
    reference within the co-simulation coupling tolerance.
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
    ScipySolver,
)
from khimsim.simulator_claude import ClaudeSolver
from khimsim.auxiliar import check_signal_similarity

# ---- physical parameters ----------------------------------------------------
CA, CB = 2.0, 1.0  # thermal capacities
KW = 0.5  # wall coupling
LA, LB = 0.10, 0.15  # losses to ambient
T0 = 15.0  # ambient temperature
QA, QB = 3.0, 0.0  # heater powers
TA0, TB0 = 15.0, 15.0  # initial temperatures
T_END = 20.0


class ThermalZone(Block):
    """One thermal zone: dT/dt = (Q + Kw (T_peer - T) - L (T - T0)) / C.
    Input u[0] is the peer zone's temperature; output is this zone's T."""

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
    za[0] >> zb[0]  # A's temperature feeds B's peer input
    zb[0] >> za[0]  # B's temperature feeds A's peer input
    return sys, za, zb


def build_distributed():
    # ---- partition A : zone A + a stand-in for B's temperature ----
    sysA = System()
    za = sysA.add(ThermalZone(CA, LA, QA, TA0, "zoneA"))
    tb_in = sysA.add(BoundaryInput(initial_value=TB0, name="Tb_in"))
    tb_in[0] >> za[0]

    # ---- partition B : zone B + a stand-in for A's temperature ----
    sysB = System()
    zb = sysB.add(ThermalZone(CB, LB, QB, TB0, "zoneB"))
    ta_in = sysB.add(BoundaryInput(initial_value=TA0, name="Ta_in"))
    ta_in[0] >> zb[0]

    dsys = DistributedSystem()
    dsys.add_partition("A", sysA, solver=ClaudeSolver(method="RK45"))  # scipy-free
    dsys.add_partition("B", sysB, solver=ScipySolver(method="RK45"))  # scipy
    dsys.link(za[0], ta_in)  # zone A temperature -> B's boundary
    dsys.link(zb[0], tb_in)  # zone B temperature -> A's boundary
    return dsys, za, zb


def create_system_and_simulate(show_plot=False):
    # Monolithic reference
    sys_mono, za_m, zb_m = build_monolithic()
    ref = Simulator(sys_mono).run(t_start=0.0, t_final=T_END, dt_max=0.02)

    # Distributed co-simulation (mixed solvers, waveform relaxation)
    dsys, za_d, zb_d = build_distributed()
    dsim = DistributedSimulator(
        dsys, coupling=GaussSeidelCoupling(), max_sweeps=60, tol=1e-8
    )
    res = dsim.run(t_start=0.0, t_final=T_END, dt_max=0.02)

    print(
        f"relaxation: {res.sweeps} sweeps, boundary residual {res.residual:.2e}, "
        f"converged={res.converged}"
    )
    assert res.converged, "waveform relaxation did not converge"

    rA, rB = res["A"], res["B"]

    # each partition matches the monolithic reference (within coupling tol)
    assert check_signal_similarity(rA.t, rA[za_d], ref.t, ref[za_m], atol=1e-3), (
        "zone A distributed result deviates from the monolithic reference"
    )
    assert check_signal_similarity(rB.t, rB[zb_d], ref.t, ref[zb_m], atol=1e-3), (
        "zone B distributed result deviates from the monolithic reference"
    )

    _plot(ref, za_m, zb_m, rA, za_d, rB, zb_d, show_plot)
    print("-- all assertions passed --")


def _plot(ref, za_m, zb_m, rA, za_d, rB, zb_d, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    # the monolithic reference and each partition are SimulationResults, so
    # plot() straight from them and share one Axes
    ax = ref.plot(za_m, zb_m)  # monolithic zones A and B
    rA.plot(za_d, ax=ax)  # distributed zone A (Claude)
    rB.plot(zb_d, ax=ax)  # distributed zone B (scipy)
    ax.axhline(T0, color="0.7", ls=":", lw=1, label="ambient")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("temperature [degC]")
    ax.set_title("Co-simulation by waveform relaxation (two thermal zones)")
    ax.legend(fontsize=8)

    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        ax.figure.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
