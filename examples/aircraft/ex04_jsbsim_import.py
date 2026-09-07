"""
Example 04 -- Importing a JSBSim aircraft, and checking it against JSBSim
========================================================================

# THE MODEL
    JSBSim ships several dozen aircraft as XML. `load_jsbsim(name)` reads
    one and hands back a model whose aerodynamics is an ordinary khimsim
    expression tree: the `<table>` elements become `LookupTable1D` and
    `LookupTable2D`, the products and sums become blocks.

    Three aircraft here, deliberately unalike -- a Cessna 172, a 737 and
    an F-16 -- imported, checked, trimmed and flown.

# WHY IT MATTERS
    One importer yields the whole catalogue, instead of one
    hand-transcribed deck at a time. Hand transcription is where
    aerodynamic models go wrong: a sign convention, a reference area, a
    moment arm measured from the wrong datum. None of those can happen
    to a file that is read.

    The ports are DERIVED FROM THE DECK, not from a fixed aircraft
    template. An aeroplane whose file never mentions flaps has no flap
    port; the Cessna has a propeller-induced-velocity port because its
    deck reads one, and the F-16 has a leading-edge-flap port because its
    deck reads that. The block's interface tells you what the aeroplane
    actually is.

    What is NOT imported is as deliberate: no flight control system, no
    propulsion, no ground reactions, no atmosphere. Those are simulations
    in their own right and khimsim has its own. Control *positions* are
    therefore inputs -- you bring your own actuators, which is how a deck
    is normally used. `model.ignored` lists every section skipped, so
    nothing goes missing quietly.

# HOW IT IS SOLVED
    `JSBSimAircraft` flies an imported deck on 13-state quaternion
    equations of motion. `trim_level()` solves three unknowns -- angle of
    attack, pitch control, thrust -- against `u_dot`, `w_dot` and `q_dot`.

    Note what is not in that residual: the position rates. `north` and
    `east` change at hundreds of feet per second in trimmed flight, so a
    trim driving *every* derivative to zero would be asking the aeroplane
    to stop. That is why this is not a wrapper around `analysis.trim`.

    Needs JSBSim, for the aircraft data as much as the code:
    uv sync --extra validation

# VERIFICATION
    1. The imported forces and moments match a LIVE JSBSim at the same
       state, to machine precision -- checked at a deliberately
       asymmetric condition, with all three rates and all three controls
       nonzero, so no term can hide behind a zero.
    2. The trim residual is at round-off, not merely small.
    3. Hands-off from trim, altitude and airspeed hold for 60 s, and the
       quaternion norm does not drift.
    4. HALF A DEGREE of elevator away from that trim starts a phugoid --
       a slow exchange of height for speed. That is the other half of the
       claim: a model that merely sat still would also pass test 3.
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Constant, Simulator, System
from khimsim.jsbsim import JSBSimAircraft, list_aircraft, load_jsbsim

# aircraft, weight [lb], true airspeed [ft/s], altitude [ft]
FLEET = [
    ("c172p", 2300.0, 180.0, 5000.0),
    ("737", 90000.0, 450.0, 20000.0),
    ("f16", 20500.0, 600.0, 15000.0),
]

T_FINAL = 60.0  # long enough for the phugoid to show if trim were wrong
T_PHUGOID = 120.0  # the perturbed run: a phugoid period is tens of seconds
ELEVATOR_DEG = 0.5  # how far from trim the perturbed run sits
FORCE_TOL = 1e-6  # lbs; the forces themselves are 1e4 .. 1e5
TRIM_TOL = 1e-9
DRIFT_TOL = 1e-3  # ft and ft/s over the whole run

# output ports of JSBSimAircraft (see its docstring): 13 states, then the
# flight condition
O_H, O_VT, O_ALPHA, O_THETA, O_QNORM = 12, 13, 14, 19, 23


def _require_jsbsim():
    try:
        import jsbsim  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example imports JSBSim's own aircraft and checks the result "
            "against a live JSBSim: uv sync --extra validation"
        ) from exc


# ==============================================================================
# a live JSBSim, for assertion 1
# ==============================================================================
def flown(name, alpha=4.0, beta=3.0):
    """JSBSim at a deliberately asymmetric condition.

    Every rate and every control is nonzero on purpose: at a symmetric
    condition the lateral terms are all multiplied by zero, and an
    importer that dropped them entirely would still agree.
    """
    import jsbsim

    fdm = jsbsim.FGFDMExec(None)
    fdm.set_debug_level(0)
    fdm.load_model(name)
    # several decks declare an <output> section and would otherwise
    # scatter CSV files through the working directory
    fdm.disable_output()
    fdm["ic/h-sl-ft"] = 8000.0
    fdm["ic/vc-kts"] = 200.0
    fdm["ic/alpha-deg"] = alpha
    fdm["ic/beta-deg"] = beta
    fdm["ic/p-rad_sec"] = 0.05
    fdm["ic/q-rad_sec"] = 0.03
    fdm["ic/r-rad_sec"] = -0.02
    fdm.run_ic()
    fdm["fcs/elevator-cmd-norm"] = 0.15
    fdm["fcs/aileron-cmd-norm"] = -0.2
    fdm["fcs/rudder-cmd-norm"] = 0.1
    for _ in range(3):
        fdm.run()
    return fdm


def properties_from(fdm, model):
    """The deck's required properties, read out of the live model."""
    values = {}
    for prop in model.required_properties:
        try:
            values[prop] = fdm[prop]
        except Exception:  # a deck may read a property its own systems make
            pass
    for axis in "xyz":
        values[f"inertia/cg-{axis}-in"] = fdm[f"inertia/cg-{axis}-in"]
    return values


def compare_against_jsbsim(name):
    """Largest force and moment disagreement, and the scale they sit on."""
    fdm = flown(name)
    model = load_jsbsim(name)
    aero = model.aerodynamics(strict=False)
    force, moment = aero.forces_and_moments(properties_from(fdm, model))

    expected_force = np.array(
        [
            fdm["forces/fbx-aero-lbs"],
            fdm["forces/fby-aero-lbs"],
            fdm["forces/fbz-aero-lbs"],
        ]
    )
    expected_moment = np.array(
        [
            fdm["moments/l-aero-lbsft"],
            fdm["moments/m-aero-lbsft"],
            fdm["moments/n-aero-lbsft"],
        ]
    )
    assert not aero.missing, f"{name}: unsupplied properties {sorted(aero.missing)}"
    return (
        float(np.max(np.abs(force - expected_force))),
        float(np.max(np.abs(moment - expected_moment))),
        float(np.max(np.abs(expected_force))),
    )


# ==============================================================================
# flying it
# ==============================================================================
def held(block, u, bump_port=None, bump=0.0):
    """`block` with every input port pinned at its trimmed value -- the
    definition of hands-off -- optionally with one control offset."""
    system = System()
    system.add(block)
    for port in range(block.num_inputs):
        value = float(u[port]) + (bump if port == bump_port else 0.0)
        source = system.add(Constant(value, name=f"u{port}"))
        system.connect(source, 0, block, port)
    return system.compile()


def elevator_port(block):
    return block.control_ports.index(
        next(p for p in block.control_ports if "elevator-pos" in p)
    )


def create_system_and_simulate(show_plot=False):
    _require_jsbsim()
    installed = list_aircraft()
    print(f"JSBSim ships {len(installed)} aircraft in this install\n")

    # ---- 1. the interface comes from the file ------------------------------
    print("1. the ports are read off the deck, not assumed")
    for name, weight, _, _ in FLEET:
        if name not in installed:
            continue
        model = load_jsbsim(name)
        block = JSBSimAircraft(model, weight_lbs=weight, name=name)
        controls = [p.split("/")[-1] for p in block.control_ports]
        print(f"   {name:6} {len(model.terms):3} aero terms, {block.num_inputs} ports")
        print(f"          {', '.join(controls)}")
        print(f"          skipped: {', '.join(model.ignored[:4])}")

    # ---- 2. against the implementation that owns the format ----------------
    print("\n2. same state in, same six numbers out as a live JSBSim")
    checked = 0
    for name, _, _, _ in FLEET:
        if name not in installed:
            continue
        d_force, d_moment, scale = compare_against_jsbsim(name)
        print(
            f"   {name:6} max |dF| {d_force:.2e} lb, |dM| {d_moment:.2e} lb-ft"
            f"   (forces are ~{scale:.0f} lb)"
        )
        assert d_force < FORCE_TOL, f"{name}: forces differ by {d_force:.3g} lb"
        assert d_moment < FORCE_TOL, f"{name}: moments differ by {d_moment:.3g} lb-ft"
        checked += 1
    assert checked, "no aircraft from FLEET is installed"

    # ---- 3. trim, then let go ----------------------------------------------
    print(f"\n3. trimmed, then hands-off for {T_FINAL:.0f} s")
    runs = []
    for name, weight, vt, altitude in FLEET:
        if name not in installed:
            continue
        block = JSBSimAircraft(load_jsbsim(name), weight_lbs=weight, name=name)
        x, u = block.trim_level(vt=vt, altitude=altitude)

        residual = float(np.max(np.abs(block.derivative(0.0, x, u)[[0, 2, 8]])))
        block.x0 = x
        result = Simulator(held(block, u)).run(
            t_start=0.0, t_final=T_FINAL, dt_max=0.05
        )
        y = np.asarray(result[block])

        d_h = float(np.max(np.abs(y[O_H] - altitude)))
        d_vt = float(np.max(np.abs(y[O_VT] - vt)))
        d_q = float(np.max(np.abs(y[O_QNORM] - 1.0)))
        print(
            f"   {name:6} alpha {np.degrees(y[O_ALPHA][0]):+6.2f} deg   "
            f"residual {residual:.1e}   "
            f"drift: h {d_h:.1e} ft, vt {d_vt:.1e} ft/s, qnorm {d_q:.1e}"
        )
        assert residual < TRIM_TOL, f"{name}: trim residual {residual:.3g}"
        assert d_h < DRIFT_TOL, f"{name}: altitude drifted {d_h:.3g} ft"
        assert d_vt < DRIFT_TOL, f"{name}: airspeed drifted {d_vt:.3g} ft/s"
        # ---- 4. and now half a degree of elevator ----------------------
        # Test 3 alone would also be passed by a model that did nothing at
        # all. This is the control: a tiny, realistic input has to produce
        # a phugoid -- height traded for speed and back, over tens of
        # seconds -- or the aeroplane is not flying, merely sitting still.
        block.x0 = x
        bumped = Simulator(
            held(block, u, elevator_port(block), np.radians(-ELEVATOR_DEG))
        ).run(t_start=0.0, t_final=T_PHUGOID, dt_max=0.05)
        yb = np.asarray(bumped[block])
        climb = float(np.max(yb[O_H]) - altitude)
        slow = float(vt - np.min(yb[O_VT]))
        print(
            f"          {-ELEVATOR_DEG:+.1f} deg elevator -> climbs {climb:.0f} ft, "
            f"loses {slow:.1f} ft/s"
        )
        assert climb > 1.0 and slow > 0.1, (
            f"{name}: {ELEVATOR_DEG} deg of elevator moved nothing -- "
            f"climb {climb:.3g} ft, speed change {slow:.3g} ft/s"
        )
        runs.append((name, altitude, vt, result, y, bumped, yb))

    _plot(runs, show_plot=show_plot)
    return runs


def _plot(runs, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not available -- skipping the plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.suptitle("JSBSim decks imported, checked against JSBSim, trimmed and flown")

    for name, altitude, vt, result, y, bumped, yb in runs:
        (line,) = axes[0].plot(result.t, y[O_H] - altitude, lw=2.2, label=name)
        axes[0].plot(bumped.t, yb[O_H] - altitude, "--", lw=1.2, color=line.get_color())
        axes[1].plot(result.t, y[O_VT] - vt, lw=2.2, color=line.get_color(), label=name)
        axes[1].plot(bumped.t, yb[O_VT] - vt, "--", lw=1.2, color=line.get_color())
        axes[2].plot(yb[O_VT] - vt, yb[O_H] - altitude, lw=1.6, label=name)

    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("altitude - trim [ft]")
    axes[0].set_title(
        f"1. solid: hands-off holds exactly\ndashed: {ELEVATOR_DEG} deg elevator",
        fontsize=9,
    )
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("airspeed - trim [ft/s]")
    axes[1].set_title("2. the same, in airspeed", fontsize=9)
    axes[2].set_xlabel("airspeed - trim [ft/s]")
    axes[2].set_ylabel("altitude - trim [ft]")
    axes[2].set_title("3. the phugoid: height traded\nfor speed and back", fontsize=9)
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"\nplot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
