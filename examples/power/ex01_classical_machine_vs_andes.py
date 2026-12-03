"""
Example -- the classical machine, against ANDES
===============================================

# THE MODEL
    One synchronous generator delivering 0.5 pu into an infinite bus
    through a 0.2 pu reactance. The machine is the CLASSICAL model:
    constant flux behind transient reactance, two states,

        d(delta)/dt = 2 pi f (omega - 1)
        2H d(omega)/dt = Pm - Pe - D (omega - 1)

    built twice. Once with `blocksim.power`, once with ANDES `GENCLS`.

# WHY IT MATTERS
    `blocksim.power` is the newest module in the library and the least
    corroborated: its tests are thorough but they were written against
    the same understanding that produced the code. Power system dynamics
    is a field where a per-unit slip or a rotation in the wrong direction
    produces a machine that swings smoothly at the wrong frequency, and
    nothing about the output looks wrong.

    ANDES is an independent transient-stability engine with the same
    model lineage. GENCLS and `SynchronousMachine(order=2)` are not
    similar models -- they are the same model, so they must agree, and
    where they do not the difference has to be explainable.

    This is deliberately the CLASSICAL machine and not the subtransient
    one. ANDES `GENROU` carries saturation and is written in flux-linkage
    form, so it and `order=6` would differ by a few percent for reasons
    that are modelling rather than error -- and then a real bug would
    have nowhere to show. Start where the two are provably identical.

# HOW IT IS SOLVED
    The two engines meet the network differently, and reconciling that is
    most of the work.

    ANDES has an infinite bus as a primitive. blocksim's network is a
    current-injection formulation, which has no ideal voltage sources at
    all, so the infinite bus goes in as its NORTON equivalent: a very
    small reactance `stiff` folded into the bus, and `1/(j*stiff)` amps
    injected into it. Thevenin and Norton are exactly equivalent, but
    only in the limit -- a finite `stiff` really is in series with the
    line, and really does change the answer.

    So it is swept. If blocksim is right, every quantity converges to the
    ANDES value linearly in `stiff`, and that convergence is the evidence
    -- much better evidence than one number matching one tolerance.

    The transient is compared the same way. Both machines are started
    from the power flow, delta is kicked by 0.05 rad, and both integrate
    freely. The remaining difference turns out to be first order in the
    step ANDES takes, which is the statement that the two models are the
    same and only their integrators differ.

# VERIFICATION
    * the rotor angle, internal voltage and electrical power converge to
      ANDES linearly as the Norton stiffness goes to zero
    * so does the swing eigenvalue
    * the free swing agrees to first order in ANDES's time step: halve
      the step, halve the difference
"""

import argparse
from pathlib import Path

import numpy as np

from blocksim import Constant, Simulator, System
from blocksim.power import PQ, SLACK, Grid, Network, SynchronousMachine, power_flow

H, DAMPING, XDP, RA = 5.0, 0.0, 0.30, 0.0
X_LINE, P_GEN, V_GEN = 0.20, 0.5, 1.0
SBASE, FREQ = 100.0, 60.0

KICK = 0.05  # rad added to delta at t = 0
T_END = 3.0
STIFFNESS = (1e-3, 1e-4, 1e-5, 1e-6)
STEPS = (2e-3, 1e-3, 5e-4)


def _reference():
    try:
        import andes
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example checks blocksim.power against ANDES, an independent "
            "transient stability engine: uv sync --extra validation"
        ) from exc
    andes.config_logger(stream_level=40)  # it is chatty by default
    return andes


def build_andes(andes):
    """Two buses, one line, one classical machine -- the ANDES way.

    `RATED` is per-unit bookkeeping every model repeats, and `FREE` lets
    the power flow put the reactive power wherever it needs to; pulling
    them out keeps the four lines that carry the actual model visible.
    """
    RATED = dict(u=1, Sn=SBASE, Vn=1.0)
    FREE = dict(pmax=99, pmin=-99, qmax=99, qmin=-99)

    ss = andes.System(default_config=True)
    ss.config.freq, ss.config.mva = FREQ, SBASE
    ss.add("Bus", dict(idx=1, Vn=1.0, v0=1.0, a0=0.0))  # the infinite bus
    ss.add("Bus", dict(idx=2, Vn=1.0, v0=V_GEN, a0=0.0))  # the machine
    ss.add("Slack", dict(idx=1, bus=1, v0=1.0, a0=0.0, p0=0.0, q0=0.0, **RATED, **FREE))
    ss.add("PV", dict(idx=2, bus=2, v0=V_GEN, p0=P_GEN, **RATED, **FREE))
    ss.add(
        "Line",
        dict(idx=1, bus1=2, bus2=1, Vn1=1.0, Vn2=1.0, r=0.0, x=X_LINE, b=0.0, **RATED),
    )
    # M is 2H, and xd1 is X'd -- the classical machine's only reactance
    ss.add(
        "GENCLS",
        dict(idx=1, bus=2, gen=2, D=DAMPING, M=2 * H, ra=RA, xl=0.0, xd1=XDP, **RATED),
    )
    ss.setup()
    ss.PFlow.run()
    return ss


def build_blocksim(stiff):
    """The same two buses, with the infinite bus as a Norton source.

    The power flow is run on the network that still has the source
    reactance drawn as a branch, and the dynamics on the one where it has
    been folded into the bus. Those are the same circuit exactly, so the
    machine starts precisely at its equilibrium.
    """
    ideal = Grid(base_mva=SBASE, frequency=FREQ)
    ideal.bus("source", kind=SLACK, v=1.0)
    ideal.bus("inf", kind=PQ)
    ideal.bus("gen", kind=PQ)
    ideal.line("source", "inf", r=0.0, x=stiff, b=0.0)
    ideal.line("gen", "inf", r=0.0, x=X_LINE, b=0.0)
    ideal.generator("gen", p=P_GEN, v=V_GEN)
    flow = power_flow(ideal)

    grid = Grid(base_mva=SBASE, frequency=FREQ)
    grid.bus("inf", kind=PQ)
    grid.bus("gen", kind=PQ)
    grid.line("gen", "inf", r=0.0, x=X_LINE, b=0.0)
    machine = SynchronousMachine(
        order=2, h=H, d=DAMPING, xdp=XDP, ra=RA, frequency=FREQ, name="G"
    )
    grid.machine("gen", ra=RA, x=machine.norton_reactance)
    grid.machine("inf", ra=0.0, x=stiff)

    terminal, delivered = flow.at("gen")
    field, mechanical = machine.initialise(terminal, delivered)

    system = System()
    network = system.add(Network(grid, name="net"))
    system.add(machine)
    efd = system.add(Constant(field, name="Efd"))
    p_mech = system.add(Constant(mechanical, name="Pm"))
    source = system.add(Constant([0.0, -1.0 / stiff], name="inf"))

    re, im = network.ports_of("gen")
    system.connect(network, re, machine, 0)
    system.connect(network, im, machine, 1)
    system.connect(machine, 0, network, re)
    system.connect(machine, 1, network, im)
    system.connect(efd, 0, machine, 2)
    system.connect(p_mech, 0, machine, 3)
    inf_re, inf_im = network.ports_of("inf")
    system.connect(source, 0, network, inf_re)
    system.connect(source, 1, network, inf_im)
    system.compile()
    return system, machine, flow


def swing_eigenvalue(system, x0, step=1e-7):
    """Central differences of the whole diagram, then its spectrum."""
    n = x0.size
    matrix = np.zeros((n, n))
    for i in range(n):
        up, down = x0.copy(), x0.copy()
        up[i] += step
        down[i] -= step
        matrix[:, i] = (system.derivative(0.0, up) - system.derivative(0.0, down)) / (
            2.0 * step
        )
    return np.max(np.abs(np.linalg.eigvals(matrix).imag))


def create_system_and_simulate(show_plot=False):
    andes = _reference()

    reference = build_andes(andes)
    reference.TDS.init()
    a_delta = float(reference.GENCLS.delta.v[0])
    a_internal = float(reference.GENCLS.vf.v[0])  # |E'| for a classical machine
    a_power = float(reference.GENCLS.Pe.v[0])
    reference.EIG.run()
    a_frequency = float(np.max(np.abs(reference.EIG.mu.imag)))

    print(
        f"ANDES {andes.__version__}: delta {a_delta:.9f} rad, "
        f"|E'| {a_internal:.8f}, Pe {a_power:.8f}, "
        f"swing {a_frequency:.9f} rad/s"
    )

    # ---- 1. the steady state, as the Norton source stiffens ---------------
    print(f"\n{'stiff':>9} {'d(delta)':>12} {'d|E1|':>12} {'d(swing)':>12}")
    errors = []
    for stiff in STIFFNESS:
        system, machine, flow = build_blocksim(stiff)
        x0 = system.initial()
        internal = float(np.hypot(*machine.e_const))
        frequency = swing_eigenvalue(system, x0)
        _, delivered = flow.at("gen")

        assert np.isclose(delivered.real, a_power, atol=1e-12), "same dispatch"
        errors.append(
            (
                abs(x0[0] - a_delta),
                abs(internal - a_internal),
                abs(frequency - a_frequency),
            )
        )
        print(
            f"{stiff:9.0e} {errors[-1][0]:12.3e} {errors[-1][1]:12.3e} "
            f"{errors[-1][2]:12.3e}"
        )

    errors = np.array(errors)
    # every column must shrink with the stiffness, and shrink LINEARLY:
    # a tenfold stiffer source is a tenfold smaller discrepancy
    for column, label in enumerate(("delta", "|E'|", "swing frequency")):
        ratios = errors[:-1, column] / errors[1:, column]
        assert np.all(ratios > 5.0), (
            f"{label} does not converge linearly in the Norton stiffness: "
            f"ratios {ratios}"
        )
    assert errors[-1, 0] < 1e-5, "rotor angle"
    assert errors[-1, 1] < 1e-6, "internal voltage"
    assert errors[-1, 2] / a_frequency < 1e-5, "swing frequency"
    print("  -> every quantity converges linearly to ANDES")

    # ---- 2. the free swing, as ANDES takes smaller steps -------------------
    system, machine, _ = build_blocksim(STIFFNESS[-1])
    machine.x0 = machine.x0.copy()
    machine.x0[0] += KICK
    ours = Simulator(system, method="BDF", rtol=1e-12, atol=1e-14).run(0.0, T_END)
    angle = ours.y[system.blocks_spec[machine].output_index[3], :]

    print(f"\n{'andes step':>11} {'max |d(delta)|':>16} {'% of swing':>12}")
    gaps, curves = [], []
    for step in STEPS:
        run = build_andes(andes)
        run.TDS.init()
        run.GENCLS.delta.v[0] += KICK
        run.TDS.config.tf = T_END
        run.TDS.config.tstep = step
        run.TDS.run()
        t = np.array(run.dae.ts.t)
        theirs = np.array(run.dae.ts.x)[:, run.GENCLS.delta.a[0]]
        gap = np.max(np.abs(np.interp(t, ours.t, angle) - theirs))
        gaps.append(gap)
        curves.append((t, theirs))
        print(f"{step:11.0e} {gap:16.3e} {100 * gap / np.ptp(theirs):12.3f}")

    # This is the real result. The two models are not "close to" each
    # other -- the difference IS ANDES's discretization, and it vanishes
    # with the step it takes. A modelling error would sit there unmoved.
    ratios = np.array(gaps[:-1]) / np.array(gaps[1:])
    print(f"  halving the step divides the gap by {ratios.round(3)}")
    assert np.all(ratios > 1.7), (
        "the transient difference does not shrink with ANDES's step, so it "
        "is a difference between the MODELS and not between the integrators"
    )

    _plot(ours.t, angle, curves, STEPS, gaps, show_plot)
    print("\n-- all assertions passed --")


def _plot(t, angle, curves, steps, gaps, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    axes[0].plot(t, np.degrees(angle), label="blocksim", lw=2)
    reference_t, reference_delta = curves[-1]
    axes[0].plot(
        reference_t,
        np.degrees(reference_delta),
        "k--",
        lw=1,
        label=f"ANDES GENCLS (step {steps[-1]:.0e})",
    )
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("rotor angle [deg]")
    axes[0].set_title(f"free swing after a {KICK} rad kick")
    axes[0].legend(fontsize=8)

    axes[1].loglog(steps, gaps, "o-", label="max |difference|")
    reference_line = np.array(steps) * gaps[0] / steps[0]
    axes[1].loglog(steps, reference_line, "k:", lw=1, label="first order in step")
    axes[1].set_xlabel("ANDES time step [s]")
    axes[1].set_ylabel("max |d(delta)| [rad]")
    axes[1].set_title("the gap is ANDES's integrator, not the model")
    axes[1].legend(fontsize=8)

    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        plt.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BlockSim Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
