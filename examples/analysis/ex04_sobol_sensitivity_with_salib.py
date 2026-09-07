"""
Example -- which parameter matters, and to which question
=========================================================

# THE MODEL
    The steel cantilever from `examples/structural/ex01`, with all five
    of its properties uncertain by +-10%: Young's modulus, second moment
    of area, density, cross-sectional area, and length.

    `SALib` performs a Sobol variance decomposition -- how much of the
    variance in an answer each input is responsible for, on its own (S1)
    and including everything it interacts with (ST).

# WHY IT MATTERS
    "Which parameter should I measure more carefully" has no answer until
    somebody says what is being computed. This example asks two questions
    of the SAME beam with the SAME uncertainties and gets two different
    lists, one of which contains a hard zero.

    For the natural frequency, all five matter and length dominates. For
    the static tip deflection, density and area do not matter AT ALL --
    not "a little", not "less than the others". Mass sets when a beam
    arrives somewhere, never how far it bends. Anyone who spent a
    fortnight weighing a beam to predict its sag was answering the wrong
    question, and a variance decomposition says so in one run.

# HOW IT IS SOLVED
    Both answers are power laws in the inputs:

        omega_1 ~ E^(1/2) I^(1/2) rho^(-1/2) A^(-1/2) L^(-2)
        tip     ~ E^(-1)   I^(-1)   rho^0     A^0     L^(3)

    Over a small relative spread, a product of powers is nearly additive
    in the logs, so the first-order Sobol index of each input should come
    out as its exponent SQUARED over the sum of the squares. That turns
    this from a demonstration into a test: the indices are predicted
    before they are computed, and the example asserts them.

    The two quantities come from different parts of the library --
    `FiniteElementBeam` solves an eigenproblem, `ModalBody` sums a modal
    series -- so neither is the closed form being checked against.

    A caveat worth stating: Sobol assumes the inputs vary INDEPENDENTLY,
    and `second_moment` and `area` are not independent for a real
    cross-section (scale a section and I grows as A squared). Treating
    them as independent is a modelling choice here, made to keep the
    exponents separable; a real study would sample the section dimension
    instead.

# VERIFICATION
    * every first-order index matches its exponent-squared prediction
    * the indices sum to one and ST matches S1, which is what "nearly
      additive" means -- if they did not, the power-law reasoning the
      predictions rest on would not apply
    * density and area come out at exactly zero for deflection, and
      clearly non-zero for frequency
    * a handful of the sampled beams are actually simulated, and settle
      on the deflection the cheap surrogate reported
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Simulator, Step, System
from khimsim.structural import BeamModes, FiniteElementBeam, ModalBody

BASE = dict(length=1.0, E=200e9, second_moment=8.33e-10, density=7850.0, area=1e-4)
NAMES = ("E", "second_moment", "density", "area", "length")
SPREAD = 0.10
SAMPLES = 512
TIP_FORCE = 2.0
#: about eighteen decay time constants at zeta = 0.02
SETTLE = 20.0

#: the exponent of each input in each answer, in NAMES order
EXPONENTS = {
    "first natural frequency": np.array([0.5, 0.5, -0.5, -0.5, -2.0]),
    "static tip deflection": np.array([-1.0, -1.0, 0.0, 0.0, 3.0]),
}


def _reference():
    try:
        from SALib.analyze import sobol as analyse
        from SALib.sample import sobol as draw
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example decomposes the variance with `SALib`: uv sync --extra design"
        ) from exc
    return draw, analyse


def frequency(**properties):
    """First natural frequency, from the finite element eigenproblem."""
    return FiniteElementBeam(
        elements=8, condition="cantilever", **properties
    ).frequencies[0]


def modal_body(**properties):
    modes = BeamModes(n_modes=4, condition="cantilever", **properties)
    return ModalBody(
        modes,
        force_stations=[properties["length"]],
        output_stations=[properties["length"]],
        damping=0.02,
    )


def deflection(**properties):
    """Static tip deflection under `TIP_FORCE`, from the modal series."""
    body = modal_body(**properties)
    return float(np.atleast_1d(body.static_deflection([TIP_FORCE]))[0])


def predicted(question):
    """The Sobol indices a product of powers must have."""
    powers = EXPONENTS[question] ** 2
    return powers / powers.sum()


def create_system_and_simulate(show_plot=False):
    draw, analyse = _reference()

    problem = {
        "num_vars": len(NAMES),
        "names": list(NAMES),
        "bounds": [
            [BASE[name] * (1 - SPREAD), BASE[name] * (1 + SPREAD)] for name in NAMES
        ],
    }
    samples = draw.sample(problem, SAMPLES)
    print(f"{samples.shape[0]} beams, each property within +-{100 * SPREAD:.0f}%\n")

    results = {}
    for question, model in (
        ("first natural frequency", frequency),
        ("static tip deflection", deflection),
    ):
        answers = np.array([model(**dict(zip(NAMES, row))) for row in samples])
        indices = analyse.analyze(problem, answers, print_to_console=False)
        expected = predicted(question)
        results[question] = (indices, expected)

        print(f"{question}:")
        print(f"  {'parameter':>16}{'S1':>10}{'ST':>10}{'predicted':>12}{'error':>10}")
        for k, name in enumerate(NAMES):
            print(
                f"  {name:>16}{indices['S1'][k]:10.4f}{indices['ST'][k]:10.4f}"
                f"{expected[k]:12.4f}{indices['S1'][k] - expected[k]:+10.4f}"
            )

        # ---- the prediction, which is what makes this a test ---------------
        assert np.allclose(indices["S1"], expected, atol=0.01), (
            f"{question}: the first-order indices should be the squared "
            f"exponents of the power law, normalised"
        )
        # a product of powers over a small spread is additive in the logs:
        # the first-order indices account for everything, and the total
        # indices add nothing. If this failed, the prediction above would
        # not be the right prediction.
        total = float(indices["S1"].sum())
        interaction = float(np.max(indices["ST"] - indices["S1"]))
        print(f"  sum of S1 {total:.4f}, largest ST - S1 {interaction:.4f}")
        assert 0.98 < total < 1.02, "the model should be nearly additive"
        assert interaction < 0.01, "and its interactions negligible"
        print("")

    # ---- the contrast, which is the point ---------------------------------
    frequency_indices = results["first natural frequency"][0]["S1"]
    deflection_indices = results["static tip deflection"][0]["S1"]
    mass_like = [NAMES.index("density"), NAMES.index("area")]
    print("density and area, in the two questions:")
    for k in mass_like:
        print(
            f"  {NAMES[k]:>16}  frequency {frequency_indices[k]:.4f}   "
            f"deflection {deflection_indices[k]:.4f}"
        )
    assert np.all(frequency_indices[mass_like] > 0.03), (
        "mass properties set the frequency and must show up in it"
    )
    assert np.all(np.abs(deflection_indices[mass_like]) < 1e-3), (
        "a static deflection is F L^3 / 3EI: no mass appears in it, so the "
        "index is not small, it is zero"
    )

    # ---- and the cheap answer is the simulator's answer --------------------
    # `static_deflection` is a closed form over the modal series, and the
    # sensitivity ran on it because 6144 simulations would not have been
    # cheap. Checking a few against a real run is what earns that.
    print("\nsimulated settling vs the surrogate the analysis used:")
    for row in samples[:: samples.shape[0] // 4][:4]:
        properties = dict(zip(NAMES, row))
        body = modal_body(**properties)
        system = System()
        beam = system.add(body)
        force = system.add(
            Step(step_time=0.0, initial_value=0.0, step_value=TIP_FORCE, name="F")
        )
        system.connect(force, 0, beam, 0)
        system.compile()
        # long enough to be settled: the envelope decays as
        # exp(-zeta w1 t), so 6 s would still be ringing at the 0.4%
        # level and this comparison would be measuring that
        run = Simulator(system, rtol=1e-10, atol=1e-14).run(0.0, SETTLE)
        settled = float(run.y[system.blocks_spec[beam].output_index[0], -1])
        surrogate = deflection(**properties)
        print(
            f"  L = {properties['length']:.4f} m: simulated "
            f"{1000 * settled:.6f} mm, surrogate {1000 * surrogate:.6f} mm"
        )
        assert np.isclose(settled, surrogate, rtol=1e-4)

    # and the modal series itself, against the textbook cantilever
    exact = TIP_FORCE * BASE["length"] ** 3 / (3.0 * BASE["E"] * BASE["second_moment"])
    modal = deflection(**BASE)
    print(
        f"\nmodal series (4 modes) {1000 * modal:.6f} mm vs F L^3 / 3EI "
        f"{1000 * exact:.6f} mm  ({abs(modal / exact - 1):.2e})"
    )
    assert abs(modal / exact - 1.0) < 2e-3, "four modes should be within 0.2%"

    _plot(results, show_plot)
    print("\n-- all assertions passed --")


def _plot(results, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    position = np.arange(len(NAMES))
    for axis, (question, (indices, expected)) in zip(axes, results.items()):
        axis.bar(position - 0.2, indices["S1"], 0.4, label="S1 (SALib)")
        axis.bar(position + 0.2, expected, 0.4, label="squared exponent")
        axis.set_xticks(position)
        axis.set_xticklabels(
            [n.replace("second_moment", "I") for n in NAMES], rotation=20
        )
        axis.set_ylabel("share of the variance")
        axis.set_title(question)
        axis.legend(fontsize=8)
    fig.suptitle(
        "same beam, same uncertainties, two questions "
        "-- density and area vanish on the right"
    )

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
