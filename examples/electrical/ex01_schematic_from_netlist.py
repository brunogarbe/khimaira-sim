"""
Example -- the schematic drawn from the netlist that is simulated
=================================================================

# THE MODEL
    A three-stage RC ladder into a load: a source, series resistors, a
    capacitor shunting each intermediate node, and a resistor to ground
    at the end. Written as a `khimsim.electrical.Netlist`, solved by
    `Circuit`, and drawn by `schemdraw`.

    The drawing is GENERATED from the netlist. No coordinate in the
    figure is written by hand -- the renderer walks the same element list
    the modified nodal analysis stamps, and places a symbol for each one.

# WHY IT MATTERS
    A schematic in a document and a netlist in a script are the same
    circuit right up until somebody edits one of them. After that they
    are two circuits, the picture is the one people trust, and the
    simulation is the one that runs. That divergence is silent and it can
    last for years.

    Deriving the picture from the netlist removes the possibility rather
    than the likelihood. And because it is derived, it can be CHECKED:
    the renderer counts what it drew, and the example asserts that every
    element in the netlist appears in the figure exactly once. A drawing
    that quietly omitted a component would fail the run.

# HOW IT IS SOLVED
    schemdraw places symbols by direction, not by coordinate, so a
    generic netlist would need a graph-layout pass this example does not
    attempt. What it does instead is recognise one very common shape --
    a ladder -- and lay that out mechanically:

      * an element touching ground is a SHUNT, drawn downward
      * anything else is a SERIES element, drawn rightward
      * start at the source's positive node and walk the series chain,
        dropping each shunt as its node is reached

    The walk is what makes it general within that shape: change a value,
    add a stage, reorder the netlist, and the figure follows.

    The solved node voltages are then written onto the same figure, so
    the schematic carries the answer rather than just the topology.

# VERIFICATION
    * every element in the netlist is drawn exactly once -- counted, not
      assumed
    * at DC the capacitors are open, so the ladder is a plain resistive
      divider and the settled node voltages must equal the hand formula
    * the slowest time constant of the settling matches the one the
      circuit's own state matrix reports
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Simulator, System
from khimsim.electrical import GROUND, Circuit, Netlist

SUPPLY = 10.0
SERIES = (1000.0, 2200.0, 4700.0)  # R1, R2, R3
SHUNT = (2.2e-6, 4.7e-6)  # C1, C2
LOAD = 3300.0

SYMBOLS = {
    "R": "Resistor",
    "C": "Capacitor",
    "L": "Inductor2",
    "V": "SourceV",
    "I": "SourceI",
    "D": "Diode",
    "SW": "Switch",
}


def _reference():
    try:
        import schemdraw
        import schemdraw.elements as elm
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example draws the netlist with `schemdraw`: uv sync --extra examples"
        ) from exc
    return schemdraw, elm


def build():
    """The ladder, as the thing that gets simulated."""
    net = Netlist()
    net.voltage_source("in", GROUND, SUPPLY, name="Vs")
    net.resistor("in", "a", SERIES[0], name="R1")
    net.capacitor("a", GROUND, SHUNT[0], name="C1")
    net.resistor("a", "b", SERIES[1], name="R2")
    net.capacitor("b", GROUND, SHUNT[1], name="C2")
    net.resistor("b", "out", SERIES[2], name="R3")
    net.resistor("out", GROUND, LOAD, name="Rload")
    for node in ("in", "a", "b", "out"):
        net.probe_voltage(node, label=node)
    return net


def _pretty(element):
    """A label a human reads, from the value the solver uses."""
    value = element.value
    if element.kind == "R":
        return (
            f"{element.name}\n{value / 1e3:g}k"
            if value >= 1e3
            else (f"{element.name}\n{value:g}")
        )
    if element.kind == "C":
        return f"{element.name}\n{value * 1e6:g}u"
    if element.kind == "L":
        return f"{element.name}\n{value * 1e3:g}m"
    if element.kind == "V":
        return f"{element.name}\n{value:g} V"
    return element.name


def draw_ladder(schemdraw, elm, net, source, voltages=None):
    """Walk the netlist and place a symbol per element.

    Returns (drawing, names drawn) so the caller can check that the
    figure and the netlist are the same circuit.
    """
    grounded = [e for e in net.elements if GROUND in (e.p, e.n)]
    source_element = next(e for e in net.elements if e.name == source)
    shunts = {}
    for element in grounded:
        if element is source_element:
            continue
        shunts[element.p if element.n == GROUND else element.n] = element
    series = [
        e for e in net.elements if e is not source_element and e not in shunts.values()
    ]

    drawn = []
    drawing = schemdraw.Drawing(show=False)

    drawing += (
        getattr(elm, SYMBOLS[source_element.kind])()
        .up()
        .label(_pretty(source_element), loc="left")
    )
    drawn.append(source_element.name)
    top = drawing.here
    drawing += elm.Line().right().length(1.2)

    node = source_element.p
    positions = {node: drawing.here}
    remaining = list(series)
    while True:
        step = next((e for e in remaining if node in (e.p, e.n)), None)
        if step is None:
            break
        remaining.remove(step)
        drawing += getattr(elm, SYMBOLS[step.kind])().right().label(_pretty(step))
        drawn.append(step.name)
        node = step.n if step.p == node else step.p
        positions[node] = drawing.here

        if node in shunts:
            shunt = shunts.pop(node)
            here = drawing.here
            drawing += (
                getattr(elm, SYMBOLS[shunt.kind])()
                .down()
                .label(_pretty(shunt), loc="bottom")
            )
            drawn.append(shunt.name)
            drawing += elm.Ground()
            drawing.here = here

    # the source's own return leg, drawn last so the walk stays simple
    drawing.here = top
    drawing += elm.Line().down().length(0.6)
    drawing += elm.Ground()

    if voltages:
        for name, position in positions.items():
            if name in voltages:
                drawing += (
                    elm.Dot()
                    .at(position)
                    .label(
                        f"{name}  {voltages[name]:.2f} V",
                        loc="top",
                        ofst=1.05,
                        color="#1f6fb4",
                    )
                )
    return drawing, drawn


def create_system_and_simulate(show_plot=False):
    schemdraw, elm = _reference()
    net = build()

    # ---- 1. simulate it ----------------------------------------------------
    system = System()
    circuit = system.add(Circuit(net, name="ladder"))
    system.compile()
    result = Simulator(system, method="BDF", rtol=1e-10, atol=1e-12).run(0.0, 0.2)

    index = system.blocks_spec[circuit].output_index
    nodes = ["in", "a", "b", "out"]
    settled = {name: float(result.y[index[k], -1]) for k, name in enumerate(nodes)}
    print("settled node voltages:")
    for name in nodes:
        print(f"  {name:>4} = {settled[name]:8.5f} V")

    # ---- 2. against the divider they must become at DC ---------------------
    # capacitors are open circuits at DC, so the ladder collapses to
    # R1 + R2 + R3 + Rload in series across the supply
    total = sum(SERIES) + LOAD
    current = SUPPLY / total
    exact = {
        "in": SUPPLY,
        "a": SUPPLY - current * SERIES[0],
        "b": SUPPLY - current * (SERIES[0] + SERIES[1]),
        "out": current * LOAD,
    }
    print("\nagainst the DC divider:")
    for name in nodes:
        print(
            f"  {name:>4} {settled[name]:10.6f} vs {exact[name]:10.6f} V"
            f"   {abs(settled[name] - exact[name]):.2e}"
        )
        assert np.isclose(settled[name], exact[name], atol=1e-6), name

    # ---- 3. and the settling time constant the circuit itself reports ------
    # the poles of the whole diagram, by central differences -- `Circuit`
    # keeps its own matrices private, and asking the assembled system is
    # the answer that stays true if the circuit is later wired to more
    x0 = system.initial()
    jacobian = np.zeros((x0.size, x0.size))
    for k in range(x0.size):
        up, down = x0.copy(), x0.copy()
        up[k] += 1e-7
        down[k] -= 1e-7
        jacobian[:, k] = (
            system.derivative(0.0, up) - system.derivative(0.0, down)
        ) / 2e-7
    poles = np.linalg.eigvals(jacobian).real
    slowest = -1.0 / np.max(poles)
    print("")
    print(f"circuit poles [1/s]: {np.round(np.sort(poles), 3)}")
    envelope = np.abs(result.y[index[nodes.index("b")], :] - exact["b"])
    early = envelope[np.argmin(np.abs(result.t - 0.2 * slowest))]
    late = envelope[np.argmin(np.abs(result.t - 1.2 * slowest))]
    measured = 1.0 / np.log(early / late)
    print(
        f"\nslowest pole {1000 * slowest:.4f} ms; the approach to DC decays "
        f"with {1000 * slowest * measured:.4f} ms"
    )
    assert np.isclose(measured, 1.0, rtol=0.15), (
        "the settling should be governed by the slowest eigenvalue of the "
        "circuit's own state matrix"
    )

    # ---- 4. draw it, and check the drawing is the circuit ------------------
    drawing, drawn = draw_ladder(schemdraw, elm, net, "Vs", voltages=settled)
    expected = [e.name for e in net.elements]
    print(f"\ndrew {len(drawn)} symbols for {len(expected)} elements")
    assert sorted(drawn) == sorted(expected), (
        f"the figure is not the netlist: drawn {sorted(drawn)}, "
        f"netlist {sorted(expected)}"
    )
    assert len(drawn) == len(set(drawn)), "an element was drawn twice"

    _plot(drawing, result, index, nodes, exact, show_plot)
    print("\n-- all assertions passed --")


def _plot(drawing, result, index, nodes, exact, show_plot=False):
    source = Path(__file__).resolve()
    schematic = source.with_name(source.stem + "_schematic.png")
    if show_plot:
        drawing.draw()
    else:
        drawing.save(str(schematic), dpi=130)
        print(f"schematic saved: {schematic}")

    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure(figsize=(8, 4))
    for k, name in enumerate(nodes):
        plt.plot(1e3 * result.t, result.y[index[k], :], label=name)
        plt.axhline(exact[name], color="grey", ls=":", lw=0.8)
    plt.xlabel("t [ms]")
    plt.ylabel("node voltage [V]")
    plt.title("the ladder charging; dotted = the DC divider it settles on")
    plt.legend(fontsize=8)
    if show_plot:
        plt.show()
    else:
        plt.savefig(source.with_suffix(".png"), dpi=110)
        print(f"plot saved: {source.with_suffix('.png')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
