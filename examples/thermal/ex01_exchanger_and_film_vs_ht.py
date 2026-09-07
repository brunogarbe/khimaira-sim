"""
Example -- effectiveness-NTU against `ht`, and a film coefficient from it
=========================================================================

# THE MODEL
    Two halves, doing the two things `ht` is good for.

    `khimsim.thermal.exchanger_effectiveness` implements the three
    standard closed forms -- counterflow, parallel flow, and unmixed
    crossflow -- and is checked here against `ht`, which implements the
    same relations independently and a dozen more besides.

    `khimsim.thermal.Convection` deliberately does NOT contain a
    correlation. Its docstring says `variable=True` "is how a correlation
    is wired in: compute h from the flow somewhere else ... rather than
    burying one correlation in this block". This example is that
    sentence, executed: `ht`'s internal-flow Nusselt correlation supplies
    the film coefficient, and a pipe wall cools through it.

# WHY IT MATTERS
    A closed-form effectiveness relation is exactly the kind of thing
    that is easy to transcribe slightly wrong -- a sign in an exponent,
    `1 - Cr` where `1 + Cr` belongs -- and it will still produce a smooth
    curve between 0 and 1 that looks entirely plausible. There is no way
    to catch that by inspection; there is an easy way to catch it by
    comparison.

    The second half matters for a different reason. Leaving the
    correlation out of the block is a design choice that only pays off if
    wiring a real one in is genuinely easy. If it is awkward, people
    will hard-code `h = 500` and the choice was a mistake. So the example
    does it, with a real correlation, on a varying flow.

# HOW IT IS SOLVED
    The effectiveness relations are swept over the whole useful domain --
    NTU from 0.05 to 8, capacity ratio from 0 to 1, all three
    arrangements -- and differenced against `ht`. Nothing subtle: either
    they are the same function or they are not.

    The film half builds a small diagram. A hot pipe wall is a
    `ThermalMass`; `Convection(variable=True)` takes its temperature, the
    coolant temperature, and `h`; and `h` comes from
    `ht.Nu_conv_internal` evaluated on the Reynolds and Prandtl numbers
    of the flow, through a plain `Block` that does the correlation
    lookup. As the flow is ramped the film coefficient moves and the wall
    cools faster, which is the whole point of not fixing `h` at
    construction.

# VERIFICATION
    * all three effectiveness relations match `ht` to machine precision
      across the domain, including the Cr -> 0 limit where they must all
      collapse to `1 - exp(-NTU)`
    * the film coefficient follows the correlation's own Re^0.8 scaling
    * with `h` from the correlation the wall cools, monotonically, to the
      coolant temperature, and its final energy balance closes
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Block, Constant, Ramp, Simulator, System
from khimsim.thermal import Convection, ThermalMass, exchanger_effectiveness

#: the domain worth checking: below 0.05 nothing happens, above 8 an
#: exchanger is effectively infinite and every relation saturates
NTU_GRID = np.linspace(0.05, 8.0, 45)
RATIO_GRID = np.linspace(0.0, 1.0, 21)
ARRANGEMENTS = (
    ("counter", "counterflow"),
    ("parallel", "parallel"),
    ("crossflow", "crossflow approximate"),
)

#: water in a 20 mm tube
DIAMETER = 0.020
DENSITY, VISCOSITY, CONDUCTIVITY, HEAT_CAPACITY = 997.0, 8.9e-4, 0.606, 4180.0
PRANDTL = VISCOSITY * HEAT_CAPACITY / CONDUCTIVITY

WALL_CAPACITANCE = 80000.0  # J/K
WALL_AREA = 0.25  # m^2
T_WALL_0, T_COOLANT = 420.0, 300.0
#: the flow is ramped slowly enough that h moves on the same
#: timescale as the wall cools; ramp it faster and the wall has
#: settled before the film coefficient has done anything, which
#: would demonstrate nothing
RAMP_SLOPE, T_END = 0.02, 200.0


def _reference():
    try:
        import ht
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example checks khimsim.thermal against `ht`: "
            "uv sync --extra validation"
        ) from exc
    return ht


class _Negate(Block):
    """Heat leaving the surface is heat entering the wall, with a sign."""

    def __init__(self, name=None):
        super().__init__(name=name, inputs=[("Q_out", "W")], outputs=[("Q_in", "W")])

    def output(self, t, u):
        return np.array([-u[0]])


class FilmCoefficient(Block):
    """`h` from a correlation, as a block like any other.

    This is the piece `Convection` refuses to contain. It takes a
    velocity and returns `h = Nu k / D`, so swapping Gnielinski for
    Dittus-Boelter, or water for oil, is a change here and nowhere else.
    """

    def __init__(self, ht_module, name="film"):
        self.ht = ht_module
        super().__init__(
            name=name,
            inputs=[("velocity", "m/s")],
            outputs=[("h", "W/(m^2*K)"), ("Re", None)],
        )

    def coefficient(self, velocity):
        reynolds = DENSITY * max(float(velocity), 1e-9) * DIAMETER / VISCOSITY
        nusselt = self.ht.Nu_conv_internal(Re=reynolds, Pr=PRANDTL)
        return nusselt * CONDUCTIVITY / DIAMETER, reynolds

    def output(self, t, u):
        return np.array(self.coefficient(u[0]))


def result_index(result, block, port):
    """The row of `result.y` carrying one output port of one block."""
    return result.system.blocks_spec[block].output_index[port]


def cool_a_wall(ht, dt_max):
    """A hot pipe wall losing heat through a film whose coefficient comes
    from `ht`, into a coolant, while the flow past it is ramped up."""
    system = System()
    wall = system.add(
        ThermalMass(capacitance=WALL_CAPACITANCE, T0=T_WALL_0, name="wall")
    )
    flow = system.add(
        Ramp(slope=RAMP_SLOPE, start_time=0.0, initial_value=0.5, name="v")
    )
    coefficient = system.add(FilmCoefficient(ht))
    coolant = system.add(Constant(T_COOLANT, name="Tf"))
    surface = system.add(Convection(area=WALL_AREA, variable=True, name="film"))
    losses = system.add(_Negate(name="into_wall"))

    system.connect(flow, 0, coefficient, 0)
    system.connect(wall, 0, surface, 0)
    system.connect(coolant, 0, surface, 1)
    system.connect(coefficient, 0, surface, 2)
    system.connect(surface, 0, losses, 0)
    system.connect(losses, 0, wall, 0)
    system.compile()

    result = Simulator(system, rtol=1e-10, atol=1e-12).run(0.0, T_END, dt_max=dt_max)
    result.system = system
    return result, wall, surface


def create_system_and_simulate(show_plot=False):
    ht = _reference()
    print(f"ht {ht.__version__}; water at Pr = {PRANDTL:.3f}\n")

    # ---- 1. the effectiveness relations ------------------------------------
    print("effectiveness-NTU, max |khimsim - ht| over NTU 0.05-8, Cr 0-1:")
    for ours, theirs in ARRANGEMENTS:
        worst = 0.0
        for ntu in NTU_GRID:
            for ratio in RATIO_GRID:
                mine = exchanger_effectiveness(ntu, ratio, ours)
                reference = ht.effectiveness_from_NTU(ntu, ratio, subtype=theirs)
                worst = max(worst, abs(mine - reference))
        print(f"  {ours:<10} vs ht {theirs!r:<24} {worst:.3e}")
        assert worst < 1e-12, f"{ours} is not the same function as ht's {theirs}"

    # the limit all three share: one side changing phase, so Cr = 0
    for ours, _ in ARRANGEMENTS:
        for ntu in (0.5, 2.0, 6.0):
            assert np.isclose(
                exchanger_effectiveness(ntu, 0.0, ours), 1.0 - np.exp(-ntu), rtol=1e-12
            )
    print("  all three collapse to 1 - exp(-NTU) at Cr = 0, as they must")

    # ---- 2. a film coefficient that is not a constant ----------------------
    film = FilmCoefficient(ht)
    print(f"\n{'v [m/s]':>9}{'Re':>10}{'h [W/m2K]':>12}{'h / h(1 m/s)':>14}")
    reference_h, _ = film.coefficient(1.0)
    velocities = (0.5, 1.0, 2.0, 4.0)
    for velocity in velocities:
        coefficient, reynolds = film.coefficient(velocity)
        print(
            f"{velocity:9.2f}{reynolds:10.0f}{coefficient:12.1f}"
            f"{coefficient / reference_h:14.3f}"
        )

    # a turbulent internal correlation goes as Re^0.8; doubling the speed
    # should multiply h by about 2^0.8 = 1.74
    fast = film.coefficient(4.0)[0] / film.coefficient(2.0)[0]
    assert 1.6 < fast < 1.9, (
        f"h scaled by {fast:.3f} when the velocity doubled, which is not the "
        f"Re^0.8 a turbulent internal flow correlation should give"
    )
    print(f"  doubling the velocity multiplies h by {fast:.3f} (Re^0.8 is 1.741)")

    # ---- 3. wire it up and cool the wall -----------------------------------
    result, wall, surface = cool_a_wall(ht, dt_max=0.1)
    temperature = result.y[result_index(result, wall, 0)]
    heat = result.y[result_index(result, surface, 0)]

    print("")
    print(
        f"wall from {temperature[0]:.1f} K to {temperature[-1]:.3f} K in {T_END:.0f} s"
    )
    # once it is AT the coolant temperature the samples differ only by
    # round-off, so the claim is that it never warms -- not that every
    # single step is strictly downhill
    assert np.max(np.diff(temperature)) < 1e-9, "it must not warm up"
    assert temperature[-1] > T_COOLANT, "and never overshoot the coolant"
    assert temperature[-1] < T_COOLANT + 1.0, "but get there"

    early = film.coefficient(0.5)[0]
    late = film.coefficient(0.5 + RAMP_SLOPE * T_END)[0]
    print(
        f"h rose {early:.0f} -> {late:.0f} W/(m^2 K), so the wall time "
        f"constant fell {WALL_CAPACITANCE / (early * WALL_AREA):.0f} s "
        f"-> {WALL_CAPACITANCE / (late * WALL_AREA):.0f} s"
    )
    assert late > 2.0 * early, "the ramp should move h substantially"

    # ---- 4. and the energy balance closes ----------------------------------
    # Energy out of the wall must equal energy through the film. Comparing
    # them needs an integral, and the integral is the inaccurate part: the
    # trapezoidal rule on the recorded samples is second order, so the
    # residual has to fall as the output grid is refined. Asserting THAT
    # is a statement about the model; asserting one tolerance would be a
    # statement about the output grid.
    print("")
    print(f"{'dt_max':>8}{'samples':>10}{'relative residual':>20}")
    residuals = []
    for step in (0.5, 0.1, 0.02):
        run, run_wall, run_surface = cool_a_wall(ht, dt_max=step)
        profile = run.y[result_index(run, run_wall, 0)]
        through = run.y[result_index(run, run_surface, 0)]
        removed = WALL_CAPACITANCE * (profile[0] - profile[-1])
        crossed = np.trapezoid(through, run.t)
        residuals.append(abs(removed - crossed) / removed)
        print(f"{step:8.2f}{run.t.size:10d}{residuals[-1]:20.3e}")

    ratios = np.array(residuals[:-1]) / np.array(residuals[1:])
    print(f"  refining the grid divides the residual by {ratios.round(1)}")
    assert np.all(ratios > 10.0), (
        "the energy residual does not shrink with the output grid, so it is "
        "a real imbalance and not the trapezoidal rule"
    )
    assert residuals[-1] < 1e-7

    _plot(result.t, temperature, heat, film, show_plot)
    print("\n-- all assertions passed --")


def _plot(t, temperature, heat, film, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    span = np.logspace(-0.6, 0.8, 60)
    coefficients = [film.coefficient(v)[0] for v in span]
    reynolds = [film.coefficient(v)[1] for v in span]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    axes[0].loglog(reynolds, coefficients)
    axes[0].set_xlabel("Reynolds number")
    axes[0].set_ylabel("h [W/(m^2 K)]")
    axes[0].set_title("film coefficient from ht")

    axes[1].plot(t, temperature)
    axes[1].axhline(T_COOLANT, color="grey", ls=":", lw=1, label="coolant")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("wall temperature [K]")
    axes[1].legend(fontsize=8)

    axes[2].plot(t, heat / 1e3)
    axes[2].set_xlabel("t [s]")
    axes[2].set_ylabel("heat through the film [kW]")
    axes[2].set_title("h rising, dT falling")

    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        plt.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
