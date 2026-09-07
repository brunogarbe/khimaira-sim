"""
Example -- a one-line diagram drawn from the grid that is solved
================================================================

# THE MODEL
    A four-bus radial feeder: a slack bus, a transmission line, a
    generator bus, a step-down transformer with an off-nominal tap, and a
    load at the far end. Built as a `khimsim.power.Grid`, solved by
    `power_flow`, and drawn by `schemdraw`.

    Like the circuit schematic in `examples/electrical/ex01`, the picture
    is generated from the object that is solved. Nothing in the figure is
    positioned by hand.

# WHY IT MATTERS
    A one-line is how power engineers read a network, and it is
    conventionally maintained separately from the case file -- in a
    drawing package, by somebody else, at a different time. Everyone who
    has worked on a real system has met a one-line that disagreed with
    the model, and there is no way to tell which is right by looking.

    Generating it from the `Grid` makes the question meaningless, and
    makes the figure a place to put the answer: bus voltages, angles, and
    the power flowing in each branch, all annotated onto the topology
    they belong to.

# HOW IT IS SOLVED
    A radial feeder lays out left to right, one bus after another, which
    is the same restriction as the ladder in the electrical example and
    for the same reason: schemdraw places by direction, and a meshed
    network needs a graph-layout pass this does not attempt.

    Branch flows are not read off the result -- `PowerFlowResult` reports
    bus injections -- so they are rebuilt from the admittance matrix the
    same way the injections were:

        I_ij = (y + y_from) V_i / |a|^2  -  y V_j / conj(a)
        S_ij = V_i conj(I_ij)

    with `a` the complex tap. Computing them independently is what makes
    the loss check below mean something.

# VERIFICATION
    * every bus and every branch in the grid appears in the figure
      exactly once
    * the sum of `S_ij + S_ji` over the branches -- the loss in each
      one -- equals the total real power the buses inject, which the
      power flow computed a completely different way
    * the transformer's tap really does step the voltage, so the drawing
      is showing a transformer and not a line
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim.power import PQ, PV, SLACK, Grid, power_flow


def _reference():
    try:
        import schemdraw
        import schemdraw.elements as elm
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example draws the one-line with `schemdraw`: uv sync --extra examples"
        ) from exc
    return schemdraw, elm


def build():
    """A radial feeder: slack, line, generator, transformer, load."""
    grid = Grid(base_mva=100.0, frequency=60.0)
    grid.bus("SLACK", kind=SLACK, v=1.04)
    grid.bus("MID", kind=PV, v=1.02)
    grid.bus("LV", kind=PQ)
    grid.bus("LOAD", kind=PQ)

    grid.line("SLACK", "MID", r=0.012, x=0.090, b=0.030)
    grid.transformer("MID", "LV", r=0.002, x=0.055, tap=1.025)
    grid.line("LV", "LOAD", r=0.020, x=0.075, b=0.010)

    grid.generator("MID", p=0.40, v=1.02)
    grid.load("LOAD", p=1.10, q=0.35)
    return grid


def branch_flows(grid, voltage):
    """Complex power entering each branch from each end.

    Rebuilt from the branch data rather than taken from the solution, so
    that summing them is an independent computation.
    """
    flows = []
    for frm, to, series, from_shunt, to_shunt, ratio in grid.branches:
        i, j = grid.index(frm), grid.index(to)
        squared = (ratio * ratio.conjugate()).real
        current_from = (series + from_shunt) * voltage[i] / squared - (
            series / ratio.conjugate()
        ) * voltage[j]
        current_to = (series + to_shunt) * voltage[j] - (series / ratio) * voltage[i]
        flows.append(
            (
                frm,
                to,
                voltage[i] * np.conj(current_from),
                voltage[j] * np.conj(current_to),
            )
        )
    return flows


def draw_one_line(schemdraw, elm, grid, result, flows):
    """Buses down the page as vertical bars, branches between them."""
    drawn_buses, drawn_branches = [], []
    drawing = schemdraw.Drawing(show=False)

    spacing = 5.8
    positions = {}
    for order, name in enumerate(grid.names):
        index = grid.index(name)
        anchor = (order * spacing, 0)
        drawing += (
            elm.Line()
            .at((anchor[0], -1.1))
            .to((anchor[0], 1.1))
            .linewidth(4)
            .color("#22456b")
        )
        drawing += (
            elm.Label()
            .at((anchor[0], 1.5))
            .label(
                name
                if grid.kind[name].upper() == name
                else f"{name}" + chr(10) + grid.kind[name].upper(),
                halign="center",
            )
        )
        drawing += (
            elm.Label()
            .at((anchor[0], -1.75))
            .label(
                f"{abs(result.voltage[index]):.4f} pu\n"
                f"{np.degrees(np.angle(result.voltage[index])):+.2f} deg",
                halign="center",
                color="#1f6fb4",
            )
        )
        positions[name] = anchor
        drawn_buses.append(name)

    for frm, to, sending, _ in flows:
        start, end = positions[frm][0], positions[to][0]
        middle = 0.5 * (start + end)
        series = next(b for b in grid.branches if b[0] == frm and b[1] == to)
        is_transformer = series[5] != 1.0 + 0.0j

        drawing += elm.Line().at((start, 0.3)).to((middle - 0.55, 0.3))
        if is_transformer:
            drawing += (
                elm.Transformer()
                .at((middle - 0.55, 0.3))
                .right()
                .label(f"tap {abs(series[5]):.3f}", loc="top", ofst=0.5)
            )
            drawing += elm.Line().at((middle + 0.55, 0.3)).to((end, 0.3))
        else:
            drawing += elm.Line().at((middle - 0.55, 0.3)).to((middle + 0.55, 0.3))
            drawing += elm.Line().at((middle + 0.55, 0.3)).to((end, 0.3))
            drawing += elm.Label().at((middle, 0.75)).label("line", halign="center")
        drawing += (
            elm.Label()
            .at((middle, -0.65))
            .label(
                # `+.3f` on both halves prints "+0.7 + j+0.1";
                # the sign of the imaginary part belongs to the
                # operator, not to the number
                f"{sending.real:.3f} "
                f"{'+' if sending.imag >= 0 else '-'} "
                f"j{abs(sending.imag):.3f}",
                halign="center",
                color="#8b1a1a",
            )
        )
        drawn_branches.append((frm, to))

    return drawing, drawn_buses, drawn_branches


def create_system_and_simulate(show_plot=False):
    schemdraw, elm = _reference()
    grid = build()
    result = power_flow(grid)

    print(
        f"power flow converged in {result.iterations} iterations, "
        f"mismatch {result.mismatch:.2e}"
    )
    print(result.summary())

    flows = branch_flows(grid, result.voltage)
    print(f"\n{'branch':>16}{'sending':>22}{'receiving':>22}{'loss [pu]':>12}")
    for frm, to, sending, receiving in flows:
        loss = (sending + receiving).real
        print(
            f"{f'{frm}-{to}':>16}"
            f"{f'{sending.real:+.4f}{sending.imag:+.4f}j':>22}"
            f"{f'{receiving.real:+.4f}{receiving.imag:+.4f}j':>22}"
            f"{loss:12.6f}"
        )

    # ---- 1. the losses, decomposed two different ways ----------------------
    branch_loss = sum((s + r).real for _, _, s, r in flows)
    shunt_loss = sum(
        (abs(result.voltage[grid.index(bus)]) ** 2 * value.conjugate()).real
        for bus, value in grid.shunts.items()
    )
    print(
        f"\nloss in the branches {branch_loss:.8f} pu"
        f"\nloss in bus shunts   {shunt_loss:.8f} pu"
        f"\nsum of injections    {result.losses:.8f} pu"
    )
    assert np.isclose(branch_loss + shunt_loss, result.losses, atol=1e-10), (
        "the power the buses inject must be the power the network dissipates; "
        "these are computed from the branch list and from the bus injections "
        "and they have to be the same number"
    )

    # ---- 2. the transformer is doing something a line would not ------------
    tap = next(b[5] for b in grid.branches if b[0] == "MID" and b[1] == "LV")
    ratio = abs(result.voltage[grid.index("MID")]) / abs(
        result.voltage[grid.index("LV")]
    )
    print(f"\nMID/LV voltage ratio {ratio:.4f} with a tap of {abs(tap):.3f}")
    assert abs(tap) != 1.0 and ratio > 1.0, "the tap should step the voltage down"

    # ---- 3. the figure is the grid -----------------------------------------
    drawing, buses, branches = draw_one_line(schemdraw, elm, grid, result, flows)
    assert sorted(buses) == sorted(grid.names), (
        f"drew buses {sorted(buses)}, grid has {sorted(grid.names)}"
    )
    assert branches == [(b[0], b[1]) for b in grid.branches], (
        "every branch must be drawn, once, in order"
    )
    print(
        f"\ndrew {len(buses)} buses and {len(branches)} branches, "
        f"matching the grid exactly"
    )

    _plot(drawing, show_plot)
    print("\n-- all assertions passed --")


def _plot(drawing, show_plot=False):
    source = Path(__file__).resolve()
    if show_plot:
        drawing.draw()
        return
    image = source.with_suffix(".png")
    drawing.save(str(image), dpi=130)
    print(f"one-line saved: {image}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
