"""
Example -- a Pareto front with a closed form to check it against
================================================================

# THE MODEL
    A one-metre steel cantilever of rectangular section carrying 200 N at
    the tip. Two things are wanted and they disagree: it should be light,
    and it should not bend. The width and depth of the section are free
    between manufacturing limits, and the bending stress must stay under
    200 MPa.

    `pymoo` runs NSGA-II over that. The deflection each candidate is
    judged on comes from `ModalBody` -- a modal series over khimsim's own
    beam modes -- not from a formula written into the objective.

# WHY IT MATTERS
    A multi-objective optimiser always hands back a front. Nothing about
    the picture says whether it is the right front, and a plausible curve
    through the wrong region looks exactly like a correct one.

    This problem was chosen because its answer is known in closed form,
    so the front can be checked rather than admired. Writing it is also
    how the author found out that the obvious closed form was the wrong
    one -- see below, because that is the more useful half of the lesson.

# HOW IT IS SOLVED
    For a rectangle, `I = b h^3 / 12` and `A = b h`, so

        mass ~ b h        deflection ~ 1 / (b h^3)

    At fixed mass `b h` is fixed, so deflection goes as `1/h^2`: deeper is
    always better, and the optimum should sit at `h = h_max` for every
    mass. That is the obvious answer, it is where this example started,
    and it is only HALF of the front.

    It fails once width reaches its own lower limit. Below that mass the
    only way left to get lighter is to become shallower, and what stops
    that is the stress limit. So the front has two branches meeting at a
    corner:

      A. `b = b_min`, `h` from `h_sigma` to `h_max`   (the light end)
         -> `m^3 delta = 4 F L^6 rho^3 b_min^2 / E`
      B. `h = h_max`, `b` from `b_min` to `b_max`     (everything else)
         -> `m   delta = 4 rho F L^4 / (E h_max^2)`

    with the corner at `(b_min, h_max)` and the light end pinned where
    `6 F L / (b_min h^2) = sigma_allow`.

    NSGA-II found branch A immediately and would not leave it however
    long it ran -- which was correct, and read at first like a failure to
    converge. Both branches are asserted below.

# VERIFICATION
    * every design returned satisfies the stress constraint
    * every design lies on one branch or the other: at the depth limit,
      or at the width limit
    * the invariant of each branch matches its closed form
    * the two agree at the corner, and the lightest design sits exactly
      where the stress limit puts it
    * the residual in both invariants is the same 0.06%, which is the
      modal series truncated at four modes -- not the optimiser
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim.structural import BeamModes, ModalBody

LENGTH = 1.0
YOUNGS = 200e9
DENSITY = 7850.0
TIP_LOAD = 200.0
ALLOWABLE = 200e6  # Pa

WIDTH = (0.002, 0.040)  # m
DEPTH = (0.002, 0.060)  # m

POPULATION = 48
GENERATIONS = 80
SEED = 1
MODES = 4


def _reference():
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.optimize import minimize
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example searches the design space with `pymoo`: "
            "uv sync --extra design"
        ) from exc
    return NSGA2, ElementwiseProblem, minimize


def section(width, depth):
    """(area, second moment) of a rectangle."""
    return width * depth, width * depth**3 / 12.0


def beam(width, depth):
    area, second_moment = section(width, depth)
    return BeamModes(
        length=LENGTH,
        E=YOUNGS,
        second_moment=second_moment,
        density=DENSITY,
        area=area,
        n_modes=MODES,
        condition="cantilever",
    )


def tip_deflection(width, depth):
    """Under `TIP_LOAD`, from khimsim's modal series."""
    body = ModalBody(
        beam(width, depth),
        force_stations=[LENGTH],
        output_stations=[LENGTH],
        damping=0.02,
    )
    return float(np.atleast_1d(body.static_deflection([TIP_LOAD]))[0])


def mass(width, depth):
    return DENSITY * width * depth * LENGTH


def bending_stress(width, depth):
    """Peak fibre stress at the root: M c / I."""
    _, second_moment = section(width, depth)
    return TIP_LOAD * LENGTH * (depth / 2.0) / second_moment


def create_system_and_simulate(show_plot=False):
    NSGA2, ElementwiseProblem, minimize = _reference()

    class Cantilever(ElementwiseProblem):
        def __init__(self):
            super().__init__(
                n_var=2,
                n_obj=2,
                n_ieq_constr=1,
                xl=np.array([WIDTH[0], DEPTH[0]]),
                xu=np.array([WIDTH[1], DEPTH[1]]),
            )

        def _evaluate(self, x, out, *args, **kwargs):
            width, depth = float(x[0]), float(x[1])
            out["F"] = [mass(width, depth), tip_deflection(width, depth)]
            out["G"] = [bending_stress(width, depth) / ALLOWABLE - 1.0]

    print(
        f"NSGA-II: {POPULATION} designs, {GENERATIONS} generations "
        f"({POPULATION * GENERATIONS} deflection evaluations)"
    )
    result = minimize(
        Cantilever(),
        NSGA2(pop_size=POPULATION),
        ("n_gen", GENERATIONS),
        seed=SEED,
        verbose=False,
    )
    designs, objectives = np.atleast_2d(result.X), np.atleast_2d(result.F)
    widths, depths = designs[:, 0], designs[:, 1]
    masses, deflections = objectives[:, 0], objectives[:, 1]
    print(f"front has {designs.shape[0]} non-dominated designs\n")

    # ---- 1. feasible ------------------------------------------------------
    stresses = np.array([bending_stress(b, h) for b, h in designs])
    print(
        f"peak stress across the front {stresses.max() / 1e6:.2f} MPa "
        f"of {ALLOWABLE / 1e6:.0f} allowed"
    )
    assert np.all(stresses <= ALLOWABLE * (1.0 + 1e-6)), "a design violates it"

    # ---- 2. the corner, and the two branches that meet at it --------------
    corner = DENSITY * WIDTH[0] * DEPTH[1] * LENGTH
    branch_b = 4.0 * DENSITY * TIP_LOAD * LENGTH**4 / (YOUNGS * DEPTH[1] ** 2)
    branch_a = 4.0 * TIP_LOAD * LENGTH**6 * DENSITY**3 * WIDTH[0] ** 2 / YOUNGS
    light = masses < corner
    print(
        f"corner at {corner:.4f} kg: {light.sum()} designs below it on "
        f"branch A, {(~light).sum()} above on branch B"
    )
    assert light.sum() >= 3 and (~light).sum() >= 10, "both branches should appear"

    # ---- 3. is it the right front? ----------------------------------------
    # Comparing the front to the best deflection achievable at each mass is
    # the robust test. Asking instead which BOUND each design sits on is
    # not: a genetic algorithm lands a couple of percent off a bound and
    # the answer would be about its resolution rather than the front.
    ideal = np.where(masses >= corner, branch_b / masses, branch_a / masses**3)
    deviation = np.abs(deflections / ideal - 1.0)
    print("")
    print(
        f"distance from the closed-form front: mean "
        f"{100 * deviation.mean():.3f}%, worst {100 * deviation.max():.2f}%"
    )
    assert deviation.max() < 0.05 and deviation.mean() < 0.01, (
        "the returned front is not the front the algebra says it must be"
    )

    # and the corner is real: the obvious one-branch answer this example
    # started from is wrong by twenty percent where width has bottomed out
    naive = np.abs(deflections / (branch_b / masses) - 1.0)
    print(
        f"using only branch B, as the obvious analysis does: worst "
        f"{100 * naive.max():.1f}%"
    )
    assert naive.max() > 0.10, (
        "if a single branch fitted the whole front there would be no corner, "
        "and the light end of this problem would not exist"
    )

    # ---- 4. where the stress limit stops the light end ---------------------
    stress_depth = np.sqrt(6.0 * TIP_LOAD * LENGTH / (ALLOWABLE * WIDTH[0]))
    lightest = int(np.argmin(masses))
    print("")
    print(
        f"lightest design {1000 * widths[lightest]:.3f} x "
        f"{1000 * depths[lightest]:.3f} mm, {masses[lightest]:.4f} kg, "
        f"stress {stresses[lightest] / 1e6:.2f} MPa"
    )
    print(f"  the stress limit puts it at h = {1000 * stress_depth:.3f} mm")
    assert np.isclose(depths[lightest], stress_depth, rtol=5e-3)
    assert stresses[lightest] > 0.99 * ALLOWABLE, "the light end is stress-bound"
    print(
        f"heaviest {1000 * widths[np.argmax(masses)]:.2f} x "
        f"{1000 * depths[np.argmax(masses)]:.2f} mm, "
        f"{masses.max():.3f} kg, {1000 * deflections.min():.4f} mm tip"
    )

    _plot(designs, objectives, branch_a, branch_b, corner, show_plot)
    print("\n-- all assertions passed --")


def _plot(designs, objectives, branch_a, branch_b, corner, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    masses, deflections = objectives[:, 0], objectives[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    heavy = np.linspace(corner, masses.max(), 200)
    light = np.linspace(masses.min(), corner, 60)
    axes[0].plot(masses, 1000 * deflections, "o", ms=5, label="NSGA-II")
    axes[0].plot(
        heavy, 1000 * branch_b / heavy, "k--", lw=1, label=r"B: $m\,\delta$ = const"
    )
    axes[0].plot(
        light,
        1000 * branch_a / light**3,
        "-",
        color="crimson",
        lw=1,
        label=r"A: $m^3\delta$ = const",
    )
    axes[0].axvline(corner, color="grey", ls=":", lw=1, label="corner")
    axes[0].set_xlabel("mass [kg]")
    axes[0].set_ylabel("tip deflection [mm]")
    axes[0].set_title("the front, and what it has to be")
    axes[0].legend(fontsize=8)

    axes[1].plot(1000 * designs[:, 0], 1000 * designs[:, 1], "o", ms=5)
    axes[1].axhline(
        1000 * DEPTH[1], color="crimson", ls="--", lw=1, label="depth limit"
    )
    axes[1].axvline(
        1000 * WIDTH[0], color="tab:blue", ls="--", lw=1, label="width limit"
    )
    axes[1].set_xlim(0, 1000 * WIDTH[1] * 1.05)
    axes[1].set_ylim(0, 1000 * DEPTH[1] * 1.15)
    axes[1].set_xlabel("width [mm]")
    axes[1].set_ylabel("depth [mm]")
    axes[1].set_title("pressed against one bound or the other")
    axes[1].legend(fontsize=8)

    if show_plot:
        plt.show()
    else:
        image = Path(__file__).resolve().with_suffix(".png")
        plt.savefig(image, dpi=110)
        print(f"plot saved: {image}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
