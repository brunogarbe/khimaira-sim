"""
Example -- the subtransient machine against ANDES, and where they part
======================================================================

# THE MODEL
    The same generator on the same infinite bus as `ex01`, but with the
    full six-state machine: rotor angle, speed, both transient voltages
    and both subtransient ones. In blocksim that is
    `SynchronousMachine(order=6)`; in ANDES it is `GENROU`.

    Saturation is switched off (S10 = S12 = 0) and the leakage reactance
    is set to zero, so nothing is left between the two models except how
    they wire the damper windings.

# WHY IT MATTERS
    `ex01` showed the classical machines agree, and that the only
    residual was ANDES's time step. That was the easy half, and it had to
    come first: it proves the network interface, the per-unit system, the
    frame rotation and the initialisation are all right, so anything that
    disagrees HERE is the machine model and nothing else.

    And they do disagree -- by about 2% of the swing. The value of this
    example is that it does not stop there. An unexplained 2% is a bug
    you have decided to live with. This one is measured, located, and
    shown to be a modelling difference with a known form.

# HOW IT IS SOLVED
    GENROU carries the damper flux as `e2d` and interpolates the
    subtransient flux from it,

        psi2d = gd1 e1q + gd2 (X'd - xl) e2d
        T''do d(e2d)/dt = -e2d + e1q - (X'd - xl) Id

    with `gd1 = (X''d - xl)/(X'd - xl)` and
    `gd2 = (X'd - X''d)/(X'd - xl)^2`. blocksim carries the subtransient
    voltage directly, in the Anderson-Fouad form,

        T''do d(E''q)/dt = -E''q + E'q - (X'd - X''d) Id

    Set `xl = 0`, write `a = X''d/X'd`, differentiate GENROU's
    interpolation and substitute its own `e2d` equation, and the two
    reduce to the same thing apart from one term:

        T''do d(psi2d)/dt = -psi2d + E'q - (X'd - X''d) Id
                            + T''do a d(E'q)/dt
                              ^^^^^^^^^^^^^^^^^^ GENROU has this

    That predicts three things, and all three are checked below:

    1. at a steady state d(E'q)/dt is zero, so the models must agree
       EXACTLY where nothing is moving;
    2. in a transient they must not, and the difference must survive any
       amount of integrator refinement, because it is not numerical;
    3. the difference is proportional to T''do, so shrinking the
       subtransient time constants must make the two converge.

# VERIFICATION
    * every initialised quantity matches ANDES to about 1e-6, which is
      the floor set by the Norton infinite bus, not by the machine
    * the free-swing difference does NOT shrink when ANDES's step is cut
      twentyfold -- it sits at 1.9% and stays there
    * that same difference IS first order in the subtransient time
      constants, and both models converge to one answer as T'' -> 0

    The second and third together are the whole argument: a discrepancy
    that refuses to refine away but does vanish with T'' is the damper
    coupling, not an error.
"""

import argparse
from pathlib import Path

import numpy as np

from blocksim import Constant, Simulator, System
from blocksim.power import PQ, SLACK, Grid, Network, SynchronousMachine, power_flow

H, DAMPING, RA, XL = 5.0, 0.0, 0.0, 0.0
XD, XQ, XDP, XQP, XPP = 1.8, 1.7, 0.30, 0.55, 0.25
TDOP, TQOP = 8.0, 0.4
TDOPP, TQOPP = 0.03, 0.05
X_LINE, P_GEN, V_GEN = 0.20, 0.5, 1.0
SBASE, FREQ = 100.0, 60.0

STIFF = 1e-6  # the Norton infinite bus; ex01 shows what this costs
KICK = 0.05
T_END = 5.0
STEPS = (2e-3, 5e-4, 1e-4)
SCALES = (1.0, 0.1, 0.01)  # multipliers on T''do and T''qo

RATED = dict(u=1, Sn=SBASE, Vn=1.0)
FREE = dict(pmax=99, pmin=-99, qmax=99, qmin=-99)


def _reference():
    try:
        import andes
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example checks blocksim.power against ANDES: "
            "uv sync --extra validation"
        ) from exc
    andes.config_logger(stream_level=40)
    return andes


def build_andes(andes, tdopp=TDOPP, tqopp=TQOPP):
    """GENROU with saturation off and no leakage reactance, which is the
    only configuration in which it and an Anderson-Fouad machine are
    talking about the same rotor.

    `xd2 == xq2` because GENROU has one subtransient reactance for both
    axes; that is the model's own assumption, not a simplification made
    here, and blocksim is given the same.
    """
    ROTOR = dict(
        xd=XD,
        xq=XQ,
        xd1=XDP,
        xq1=XQP,
        xd2=XPP,
        xq2=XPP,
        Td10=TDOP,
        Tq10=TQOP,
        S10=0.0,
        S12=0.0,
    )

    ss = andes.System(default_config=True)
    ss.config.freq, ss.config.mva = FREQ, SBASE
    ss.add("Bus", dict(idx=1, Vn=1.0, v0=1.0, a0=0.0))
    ss.add("Bus", dict(idx=2, Vn=1.0, v0=V_GEN, a0=0.0))
    ss.add("Slack", dict(idx=1, bus=1, v0=1.0, a0=0.0, p0=0.0, q0=0.0, **RATED, **FREE))
    ss.add("PV", dict(idx=2, bus=2, v0=V_GEN, p0=P_GEN, **RATED, **FREE))
    ss.add(
        "Line",
        dict(idx=1, bus1=2, bus2=1, Vn1=1.0, Vn2=1.0, r=0.0, x=X_LINE, b=0.0, **RATED),
    )
    ss.add(
        "GENROU",
        dict(
            idx=1,
            bus=2,
            gen=2,
            D=DAMPING,
            M=2 * H,
            ra=RA,
            xl=XL,
            Td20=tdopp,
            Tq20=tqopp,
            **ROTOR,
            **RATED,
        ),
    )
    ss.setup()
    ss.PFlow.run()
    return ss


def build_blocksim(tdopp=TDOPP, tqopp=TQOPP):
    """Matching machine, matching network -- see ex01 for the infinite
    bus and why the power flow is run on a slightly different grid."""
    ideal = Grid(base_mva=SBASE, frequency=FREQ)
    ideal.bus("source", kind=SLACK, v=1.0)
    ideal.bus("inf", kind=PQ)
    ideal.bus("gen", kind=PQ)
    ideal.line("source", "inf", r=0.0, x=STIFF, b=0.0)
    ideal.line("gen", "inf", r=0.0, x=X_LINE, b=0.0)
    ideal.generator("gen", p=P_GEN, v=V_GEN)
    flow = power_flow(ideal)

    grid = Grid(base_mva=SBASE, frequency=FREQ)
    grid.bus("inf", kind=PQ)
    grid.bus("gen", kind=PQ)
    grid.line("gen", "inf", r=0.0, x=X_LINE, b=0.0)
    # xqpp == xdpp, matching GENROU: no subtransient saliency, so the
    # machine's injection is a pure state and no algebraic loop forms
    machine = SynchronousMachine(
        order=6,
        h=H,
        d=DAMPING,
        ra=RA,
        xd=XD,
        xq=XQ,
        xdp=XDP,
        xqp=XQP,
        xdpp=XPP,
        xqpp=XPP,
        tdop=TDOP,
        tqop=TQOP,
        tdopp=tdopp,
        tqopp=tqopp,
        frequency=FREQ,
        name="G",
    )
    grid.machine("gen", ra=RA, x=machine.norton_reactance)
    grid.machine("inf", ra=0.0, x=STIFF)

    terminal, delivered = flow.at("gen")
    field, mechanical = machine.initialise(terminal, delivered)

    system = System()
    network = system.add(Network(grid, name="net"))
    system.add(machine)
    efd = system.add(Constant(field, name="Efd"))
    p_mech = system.add(Constant(mechanical, name="Pm"))
    source = system.add(Constant([0.0, -1.0 / STIFF], name="inf"))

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
    return system, machine, field


def spectrum(system, x0, step=1e-7):
    n = x0.size
    matrix = np.zeros((n, n))
    for i in range(n):
        up, down = x0.copy(), x0.copy()
        up[i] += step
        down[i] -= step
        matrix[:, i] = (system.derivative(0.0, up) - system.derivative(0.0, down)) / (
            2.0 * step
        )
    return np.linalg.eigvals(matrix)


def electromechanical(eigenvalues):
    """The rotor swing: the oscillatory pair, well below the damper
    modes and well above the field mode."""
    candidates = [e for e in eigenvalues if 0.5 < abs(e.imag) < 20.0]
    assert candidates, "no electromechanical mode in the spectrum"
    return max(candidates, key=lambda e: e.imag)


def create_system_and_simulate(show_plot=False):
    andes = _reference()

    # ---- 1. where nothing is moving, they must agree ----------------------
    reference = build_andes(andes)
    reference.TDS.init()
    system, machine, field = build_blocksim()
    x0 = system.initial()
    outputs = system.output(0.0, x0)
    index = system.blocks_spec[machine].output_index

    pairs = (
        ("delta", float(reference.GENROU.delta.v[0]), x0[0]),
        ("E'q", float(reference.GENROU.e1q.v[0]), x0[2]),
        ("E'd", float(reference.GENROU.e1d.v[0]), x0[3]),
        # GENROU's subtransient FLUX is blocksim's subtransient VOLTAGE:
        # the same quantity, named from the two sides of the same equation
        ("E''q / psi2d", float(reference.GENROU.psi2d.v[0]), x0[4]),
        ("E''d / psi2q", float(reference.GENROU.psi2q.v[0]), x0[5]),
        ("Efd", float(reference.GENROU.vf.v[0]), field),
        ("Pe", float(reference.GENROU.Pe.v[0]), outputs[index[4]]),
        ("Id", float(reference.GENROU.Id.v[0]), outputs[index[6]]),
        ("Iq", float(reference.GENROU.Iq.v[0]), outputs[index[7]]),
    )
    print("at the operating point:")
    print(f"  {'quantity':<14}{'ANDES':>16}{'blocksim':>16}{'difference':>14}")
    for label, theirs, ours in pairs:
        print(f"  {label:<14}{theirs:16.9f}{ours:16.9f}{abs(ours - theirs):14.2e}")
        assert abs(ours - theirs) < 1e-5, f"{label} disagrees at the equilibrium"
    assert np.max(np.abs(system.derivative(0.0, x0))) < 1e-12

    # ---- 2. in a transient they must not, and refining will not help ------
    kicked, kicked_machine, _ = build_blocksim()
    kicked_machine.x0 = kicked_machine.x0.copy()
    kicked_machine.x0[0] += KICK
    ours_run = Simulator(kicked, method="BDF", rtol=1e-12, atol=1e-14).run(0.0, T_END)
    angle = ours_run.y[kicked.blocks_spec[kicked_machine].output_index[3], :]

    print(f"\nfree swing, delta kicked {KICK} rad:")
    print(f"  {'andes step':>11}{'max |d(delta)|':>17}{'% of swing':>13}")
    gaps, curves = [], []
    for step in STEPS:
        run = build_andes(andes)
        run.TDS.init()
        run.GENROU.delta.v[0] += KICK
        run.TDS.config.tf = T_END
        run.TDS.config.tstep = step
        run.TDS.run()
        t = np.array(run.dae.ts.t)
        theirs = np.array(run.dae.ts.x)[:, run.GENROU.delta.a[0]]
        gap = np.max(np.abs(np.interp(t, ours_run.t, angle) - theirs))
        gaps.append(gap)
        curves.append((t, theirs))
        print(f"  {step:11.0e}{gap:17.3e}{100 * gap / np.ptp(theirs):13.3f}")

    settled = np.array(gaps[1:]) / np.array(gaps[:-1])
    print(f"  refining the step multiplies the gap by {settled.round(4)}")
    # In ex01 this column was 0.5 -- halving the step halved the error.
    # Here it is 1, which is the signature of something the integrator
    # cannot fix.
    assert np.all(settled > 0.9), (
        "the gap shrank with the step, so it is integration error after all "
        "and the model difference argued for above is not what is being seen"
    )

    # ---- 3. and it is the damper coupling, because it scales with T'' -----
    print(
        f"\n{'T" scale':>10}{'ANDES swing mode':>28}{'blocksim swing mode':>28}"
        f"{'|gap|':>12}"
    )
    distances = []
    for scale in SCALES:
        run = build_andes(andes, tdopp=TDOPP * scale, tqopp=TQOPP * scale)
        run.TDS.init()
        run.EIG.run()
        theirs = electromechanical(run.EIG.mu)

        scaled, _, _ = build_blocksim(tdopp=TDOPP * scale, tqopp=TQOPP * scale)
        ours = electromechanical(spectrum(scaled, scaled.initial()))
        distances.append(abs(ours - theirs))
        print(
            f"{scale:10.2f}{str(np.round(theirs, 6)):>28}"
            f"{str(np.round(ours, 6)):>28}{distances[-1]:12.3e}"
        )

    ratios = np.array(distances[:-1]) / np.array(distances[1:])
    print(f"  a tenfold smaller T'' divides the gap by {ratios.round(2)}")
    assert np.all(ratios > 5.0), (
        "the difference does not scale with the subtransient time constants, "
        "so it is not the damper coupling term and needs another explanation"
    )
    assert distances[-1] < 1e-3

    _plot(ours_run.t, angle, curves, SCALES, distances, show_plot)
    print("\n-- all assertions passed --")


def _plot(t, angle, curves, scales, distances, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    reference_t, reference_delta = curves[-1]
    ours = np.interp(reference_t, t, angle)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), constrained_layout=True)
    axes[0].plot(t, np.degrees(angle), label="blocksim order 6", lw=2)
    axes[0].plot(
        reference_t, np.degrees(reference_delta), "k--", lw=1, label="ANDES GENROU"
    )
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("rotor angle [deg]")
    axes[0].set_title("the swing")
    axes[0].legend(fontsize=8)

    axes[1].plot(reference_t, np.degrees(ours - reference_delta))
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("difference [deg]")
    axes[1].set_title("what the integrator cannot remove")

    axes[2].loglog(scales, distances, "o-", label="swing mode |gap|")
    axes[2].loglog(
        scales,
        np.array(scales) * distances[0] / scales[0],
        "k:",
        lw=1,
        label="first order in T''",
    )
    axes[2].set_xlabel("multiplier on T''do, T''qo")
    axes[2].set_ylabel("|eigenvalue difference|")
    axes[2].set_title("and where it comes from")
    axes[2].legend(fontsize=8)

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
