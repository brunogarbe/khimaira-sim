"""
Example -- the analysis suite, checked against python-control
=============================================================

# THE MODEL
    Two plants and nothing else: `G = 1/(s(s+1))` and a lead-ish
    `H = (2s+1)/(s+5)`. What is under test is not a system, it is
    `khimsim.analysis` -- the interconnection algebra, the stability
    margins, the Gramians and the model reduction built on them.

# WHY IT MATTERS
    Block algebra that is subtly transposed passes every shape check and
    produces a model that analyses beautifully and describes nothing.
    `series(g, h)` is h AFTER g; get that backwards and the closed loop
    you design is for a plant you do not have. The library's own tests
    check these against the frequency response, which is the definition
    -- but the definition and the implementation were written by the same
    hand on the same afternoon.

    `python-control` is thirty years of other people's scar tissue, and
    with `slycot` it reaches the SLICOT Fortran that the reference
    implementations of balanced truncation and the Lyapunov solvers
    actually are. Agreeing with it is a different kind of evidence.

# HOW IT IS SOLVED
    Build the same object both ways and difference it. The frequency
    response is the common currency: two state-space realizations of the
    same system need not have the same A, B, C, D -- similarity
    transforms are free -- but they must have the same G(jw) at every
    frequency, so that is what is compared.

    The exception is `lqr`, where the gain itself is unique, and the
    Gramians, where the realization is fixed by construction.

# VERIFICATION
    * series / parallel / feedback / negate == python-control, to 1e-13
    * margins == ct.margin, gain and phase, and both crossings
    * controllability and observability Gramians == ct.gram (SLICOT)
    * Hankel singular values == ct.hsvd
    * balanced_reduction == ct.balred
    * lqr == ct.lqr
    * and the balanced-truncation THEOREM: the true reduction error is
      bounded by twice the sum of the discarded Hankel values. That one
      is checked against mathematics rather than against a library.
"""

import argparse
from pathlib import Path

import numpy as np

import khimsim.analysis as ka

W = np.logspace(-2.0, 2.0, 200)


def _reference():
    try:
        import control as ct
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example checks khimsim.analysis against `python-control`: "
            "uv sync --extra validation"
        ) from exc
    return ct


def _as_model(state_space):
    """python-control state space -> khimsim LinearModel, same matrices."""
    return ka.LinearModel(state_space.A, state_space.B, state_space.C, state_space.D)


def _ours(model):
    return ka.frequency_response(model, W, input=0, output=0)


def _theirs(ct, system):
    response = ct.frequency_response(system, W)
    # `.fresp` is deprecated in favour of `.frdata`; take whichever exists
    grid = getattr(response, "frdata", None)
    if grid is None:  # pragma: no cover - older python-control
        grid = response.fresp
    return grid[0, 0]


def create_system_and_simulate(show_plot=False):
    ct = _reference()
    print(f"python-control {ct.__version__}, slycot available: {ct.slycot_check()}")

    plant = ct.tf2ss(ct.tf([1.0], [1.0, 1.0, 0.0]))  # 1 / (s (s+1))
    sensor = ct.tf2ss(ct.tf([2.0, 1.0], [1.0, 5.0]))  # (2s + 1) / (s + 5)
    g, h = _as_model(plant), _as_model(sensor)

    # ---- 1. the interconnection algebra ------------------------------------
    comparisons = (
        ("series", ka.series(g, h), ct.series(plant, sensor)),
        ("parallel", ka.parallel(g, h), ct.parallel(plant, sensor)),
        ("feedback", ka.feedback(g, h), ct.feedback(plant, sensor, sign=-1)),
        ("negate", ka.negate(g), -plant),
        ("loop_gain", ka.loop_gain(g, h), ct.series(sensor, plant)),
    )
    print("\ninterconnection, max |G_khimsim(jw) - G_control(jw)| over 200 points:")
    for name, ours, theirs in comparisons:
        error = np.max(np.abs(_ours(ours) - _theirs(ct, theirs)))
        print(f"  {name:<10} {error:.3e}")
        assert error < 1e-12, f"{name} disagrees with python-control"

    # `loop_gain(plant, controller)` is P*C -- the order everyone gets
    # wrong, and the reason the function exists at all
    assert np.max(np.abs(_ours(ka.loop_gain(g, h)) - _ours(ka.series(h, g)))) < 1e-12

    # ---- 2. margins --------------------------------------------------------
    loop = ct.tf([1.0], [1.0, 3.0, 2.0, 0.0])  # 1 / (s (s+1) (s+2))
    ours = ka.margins(_as_model(ct.tf2ss(loop)))
    gain_margin, phase_margin, w_phase, w_gain = ct.margin(loop)
    print(
        f"\nmargins of 1/(s(s+1)(s+2)):\n"
        f"  gain margin  {ours.gain_margin:.9f} vs {gain_margin:.9f} "
        f"(exactly 6 by hand)\n"
        f"  phase margin {ours.phase_margin:.6f} vs {phase_margin:.6f} deg\n"
        f"  crossings    {ours.w_phase_crossover:.9f}, {ours.w_gain_crossover:.9f} "
        f"vs {w_phase:.9f}, {w_gain:.9f}"
    )
    assert np.isclose(ours.gain_margin, gain_margin, rtol=1e-9)
    assert np.isclose(ours.phase_margin, phase_margin, rtol=1e-9)
    assert np.isclose(ours.w_phase_crossover, w_phase, rtol=1e-9)
    assert np.isclose(ours.w_gain_crossover, w_gain, rtol=1e-9)
    assert np.isclose(ours.gain_margin, 6.0, rtol=1e-9)  # and the hand answer
    assert np.isclose(ours.w_phase_crossover, np.sqrt(2.0), rtol=1e-9)

    # ---- 3. Gramians and model reduction, where slycot is the reference ----
    fourth = ct.tf2ss(ct.tf([1.0, 2.0], [1.0, 4.0, 6.0, 4.0, 1.0]))
    model = _as_model(fourth)

    controllability, observability = ka.gramians(model)
    d_c = np.max(np.abs(controllability - ct.gram(fourth, "c")))
    d_o = np.max(np.abs(observability - ct.gram(fourth, "o")))
    hankel = ka.hankel_singular_values(model)
    d_h = np.max(np.abs(np.sort(hankel)[::-1] - np.sort(ct.hsvd(fourth))[::-1]))
    print(
        f"\nGramians and Hankel values (SLICOT is the reference):\n"
        f"  controllability {d_c:.3e}\n  observability   {d_o:.3e}\n"
        f"  hankel values   {d_h:.3e}"
    )
    assert d_c < 1e-10 and d_o < 1e-10 and d_h < 1e-12

    reduced, values = ka.balanced_reduction(model, 2)
    d_r = np.max(np.abs(_ours(reduced) - _theirs(ct, ct.balred(fourth, 2))))
    print(f"  balred (4 -> 2) {d_r:.3e}")
    assert d_r < 1e-10

    # the theorem, not the library: ||G - Gr||_inf <= 2 * sum of the
    # Hankel values thrown away. A reduction that violated this would be
    # wrong however well it matched another implementation of the same
    # wrongness.
    discarded = np.sort(values)[::-1][2:]
    bound = 2.0 * np.sum(discarded)
    actual = np.max(np.abs(_ours(model) - _ours(reduced)))
    print(
        f"\n  truncation error {actual:.6f} <= bound {bound:.6f} "
        f"({100 * actual / bound:.1f}% of it)"
    )
    assert actual <= bound

    # ---- 4. lqr, where the gain itself is unique ---------------------------
    weight_state, weight_input = np.eye(4), np.eye(1)
    gain = np.atleast_2d(ka.lqr(model, weight_state, weight_input)[0])
    reference_gain, _, _ = ct.lqr(fourth, weight_state, weight_input)
    print(f"\nlqr gain max |dK| = {np.max(np.abs(gain - reference_gain)):.3e}")
    assert np.max(np.abs(gain - reference_gain)) < 1e-10

    _plot(ct, model, reduced, g, h, show_plot)
    print("\n-- all assertions passed --")


def _plot(ct, model, reduced, g, h, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    closed = ka.feedback(g, h)
    ours = _ours(closed)
    theirs = _theirs(
        ct,
        ct.feedback(
            ct.tf2ss(ct.tf([1.0], [1.0, 1.0, 0.0])),
            ct.tf2ss(ct.tf([2.0, 1.0], [1.0, 5.0])),
            sign=-1,
        ),
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    axes[0].loglog(W, np.abs(ours), label="khimsim feedback(g, h)")
    axes[0].loglog(W, np.abs(theirs), "k--", lw=1, label="control.feedback")
    axes[0].set_xlabel("w [rad/s]")
    axes[0].set_ylabel("|G|")
    axes[0].legend(fontsize=8)

    axes[1].semilogx(W, np.abs(ours - theirs))
    axes[1].set_xlabel("w [rad/s]")
    axes[1].set_ylabel("|difference|")
    axes[1].set_title("the two agree to round-off")

    axes[2].loglog(W, np.abs(_ours(model)), label="4-state model")
    axes[2].loglog(W, np.abs(_ours(reduced)), "--", label="balanced, 2 states")
    axes[2].set_xlabel("w [rad/s]")
    axes[2].legend(fontsize=8)
    axes[2].set_title("balanced truncation")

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
