"""
Example -- where the hydraulic line model stops being true
==========================================================

# THE MODEL
    `khimsim.hydraulics.Line` is Hagen-Poiseuille and says so:

        R = 128 mu L / (pi d^4),   Q = dp / R

    `orifice_flow` is the turbulent square-root law with a discharge
    coefficient, defaulting to `cd = 0.61`.

    Neither number is checked anywhere in this library, because both are
    definitions here. `fluids` is where the measurements live: Colebrook
    friction factors for pipe flow, and the ISO 5167 discharge
    coefficient correlation for orifice plates.

# WHY IT MATTERS
    "Laminar resistance" in a docstring is a true statement that tells
    you nothing about whether you may use it. Hydraulic oil is viscous
    enough that a great many real lines ARE laminar, which is why the
    model is worth having -- and the moment velocity climbs it stops
    being even approximately right, without warning and without looking
    wrong. A flow that is 2.4 times too high still plots as a smooth
    curve.

    So the useful thing is not "is the model right" but "over what
    range", and that is a number this example produces.

# HOW IT IS SOLVED
    In the laminar regime the two are the same equation. Darcy-Weisbach
    with `f = 64/Re` reduces, algebraically, to exactly Hagen-Poiseuille:

        dp = f (L/d) rho v^2 / 2,  f = 64/Re,  Re = rho v d / mu
           = 32 mu L v / d^2  =  128 mu L Q / (pi d^4)

    so agreement there is a check on the arithmetic, not on the physics.
    The physics is in what `fluids` does differently once the flow trips
    to turbulent around Re 2300: `f` stops falling as 1/Re and flattens
    out, and the real pressure drop runs away from the model.

    The orifice is checked the other way round -- not "is 0.61 right"
    but "what does ISO 5167 say the coefficient is here", which is a
    number the default can be compared against and, if need be, replaced
    with.

# VERIFICATION
    * laminar: khimsim and Darcy-Weisbach agree to round-off, which is
      the algebraic identity above
    * the Reynolds number reaches 2300 at a definite pressure drop for a
      given line, and that pressure is reported as the model's ceiling
    * beyond it the error is quantified rather than described
    * the default discharge coefficient is compared against ISO 5167
      over a range of beta ratios and Reynolds numbers
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim.hydraulics import OIL, Line, orifice_flow

LENGTH, DIAMETER = 2.0, 0.008
ROUGHNESS = 0.0  # drawn tubing
LAMINAR_LIMIT = 2300.0
PRESSURES = np.array([1e4, 3e4, 1e5, 2e5, 3e5, 5e5, 1e6, 2e6, 5e6, 1e7])


def _reference():
    try:
        import fluids
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example checks khimsim's line and orifice against `fluids`: "
            "uv sync --extra validation"
        ) from exc
    return fluids


def darcy_weisbach(fluids, line, flow):
    """(pressure drop, Reynolds number) for a flow through `line`, with
    the friction factor `fluids` computes rather than one assumed."""
    velocity = flow / line.area
    reynolds = line.fluid.density * velocity * line.diameter / line.fluid.viscosity
    if reynolds <= 0.0:
        return 0.0, 0.0
    friction = fluids.friction_factor(reynolds, eD=ROUGHNESS / line.diameter)
    drop = (
        friction
        * (line.length / line.diameter)
        * line.fluid.density
        * velocity**2
        / 2.0
    )
    return drop, reynolds


def create_system_and_simulate(show_plot=False):
    fluids = _reference()
    line = Line(length=LENGTH, diameter=DIAMETER, fluid=OIL, name="line")

    print(
        f"fluids {fluids.__version__}: a {LENGTH} m x {DIAMETER * 1000:.0f} mm "
        f"line in oil (rho {OIL.density:.0f}, mu {OIL.viscosity})"
    )
    print(f"Hagen-Poiseuille resistance {line.resistance:.4e} Pa s/m^3\n")

    # ---- 1. the two models, over a pressure sweep --------------------------
    print(
        f"{'dp [bar]':>9}{'Q [L/min]':>11}{'v [m/s]':>9}{'Re':>10}"
        f"{'f':>9}{'64/Re':>9}{'real dp/dp':>12}"
    )
    rows = []
    for drop in PRESSURES:
        flow = line.output(0.0, np.zeros(0), [drop, 0.0])[0]
        real, reynolds = darcy_weisbach(fluids, line, flow)
        friction = fluids.friction_factor(reynolds, eD=ROUGHNESS / line.diameter)
        rows.append((drop, flow, reynolds, real))
        print(
            f"{drop / 1e5:9.2f}{flow * 6e4:11.4f}{flow / line.area:9.3f}"
            f"{reynolds:10.1f}{friction:9.5f}{64.0 / reynolds:9.5f}"
            f"{real / drop:12.4f}"
        )

    rows = np.array(rows)
    drops, flows, reynolds, real = rows.T
    laminar = reynolds < LAMINAR_LIMIT

    # where the flow really is laminar the two are the SAME equation
    assert np.allclose(real[laminar], drops[laminar], rtol=1e-9), (
        "Darcy-Weisbach with f = 64/Re must reduce to Hagen-Poiseuille exactly"
    )
    print(
        f"\nlaminar points agree to "
        f"{np.max(np.abs(real[laminar] / drops[laminar] - 1.0)):.2e} relative "
        f"-- the same equation, as it must be"
    )

    # ---- 2. the ceiling, as a pressure a user can check against ------------
    velocity_limit = LAMINAR_LIMIT * OIL.viscosity / (OIL.density * DIAMETER)
    ceiling = line.resistance * velocity_limit * line.area
    print(
        f"Re = {LAMINAR_LIMIT:.0f} at {velocity_limit:.3f} m/s, which this line "
        f"reaches at dp = {ceiling / 1e5:.2f} bar"
    )
    assert 0.5e5 < ceiling < 10e5, "sanity: a hydraulic line, not a straw"

    worst = np.max(real / drops)
    print(
        f"above it the model over-predicts flow: the real pressure drop is up "
        f"to {worst:.1f}x what it assumes over this sweep"
    )
    assert worst > 5.0, (
        "turbulent friction should run away from the laminar law; if it does "
        "not, the sweep never left the laminar regime and proves nothing"
    )
    assert np.all(np.diff(real / drops) > -1e-9), "the error must grow with flow"

    # ---- 3. the orifice coefficient, against ISO 5167 ----------------------
    print(f"\ndischarge coefficient, ISO 5167 vs the {0.61} default:")
    print(f"{'beta':>7}{'Re_D':>10}{'C (ISO)':>10}{'error':>9}")
    coefficients = []
    pipe = 0.05
    for beta in (0.3, 0.5, 0.7):
        for reynolds_d in (1e4, 1e5, 1e6):
            throat = beta * pipe
            velocity = reynolds_d * OIL.viscosity / (OIL.density * pipe)
            mass = OIL.density * velocity * np.pi * pipe**2 / 4.0
            coefficient = fluids.C_Reader_Harris_Gallagher(
                D=pipe,
                Do=throat,
                rho=OIL.density,
                mu=OIL.viscosity,
                m=mass,
                taps="D",
            )
            coefficients.append(coefficient)
            print(
                f"{beta:7.2f}{reynolds_d:10.0e}{coefficient:10.4f}"
                f"{coefficient / 0.61 - 1.0:9.2%}"
            )

    coefficients = np.array(coefficients)
    assert np.all((coefficients > 0.55) & (coefficients < 0.68)), (
        "ISO 5167 should land near the textbook 0.6 for these geometries"
    )
    print(
        f"  0.61 is within {np.max(np.abs(coefficients / 0.61 - 1.0)):.1%} of "
        f"ISO 5167 across this range -- a fair default, and `orifice_flow` "
        f"takes cd= when it is not"
    )

    # ---- 4. and what the regularization costs ------------------------------
    # `orifice_flow` is not the square-root law, it is a smoothed version
    # of it -- the raw sqrt has infinite slope at zero and stalls a Newton
    # solve. The smoothing is worth a number too: it makes the flow LOW,
    # by a factor (1 + (p_crit/dp)^2)^(-1/4), which is 0.25% one decade
    # above p_crit and negligible two decades above.
    area = np.pi * (0.5 * 0.05) ** 2 / 4.0
    ideal = 0.61 * area * np.sqrt(2.0 / OIL.density)
    print("")
    print("  the regularization, against the raw square-root law:")
    for decades, drop in ((1, 1e6), (2, 1e7), (3, 1e8)):
        actual = orifice_flow(drop, area, fluid=OIL, cd=0.61)
        shortfall = 1.0 - actual / (ideal * np.sqrt(drop))
        predicted = 1.0 - (1.0 + (1e5 / drop) ** 2) ** -0.25
        print(
            f"    dp = 1e{int(np.log10(drop))} Pa ({decades} decade(s) above "
            f"p_crit): {100 * shortfall:.4f}% low"
        )
        assert np.isclose(shortfall, predicted, rtol=1e-9)
    assert (
        1.0 - orifice_flow(1e7, area, fluid=OIL, cd=0.61) / (ideal * np.sqrt(1e7))
        < 1e-4
    )

    _plot(drops, real, reynolds, show_plot)
    print("\n-- all assertions passed --")


def _plot(drops, real, reynolds, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    axes[0].loglog(reynolds, drops / 1e5, "o-", label="khimsim Line (laminar law)")
    axes[0].loglog(reynolds, real / 1e5, "s--", label="Darcy-Weisbach (fluids)")
    axes[0].axvline(LAMINAR_LIMIT, color="grey", ls=":", lw=1, label="Re = 2300")
    axes[0].set_xlabel("Reynolds number")
    axes[0].set_ylabel("pressure drop [bar]")
    axes[0].legend(fontsize=8)

    axes[1].semilogx(reynolds, real / drops, "o-")
    axes[1].axvline(LAMINAR_LIMIT, color="grey", ls=":", lw=1)
    axes[1].axhline(1.0, color="grey", ls="-", lw=0.8)
    axes[1].set_xlabel("Reynolds number")
    axes[1].set_ylabel("real dp / modelled dp")
    axes[1].set_title("the model's validity, as a number")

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
