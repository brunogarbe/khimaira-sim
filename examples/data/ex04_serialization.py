"""
Example -- System.to_dict() / save_json(): serializing a diagram
================================================================

# THE MODEL
    The proportional speed loop used throughout the examples (reference,
    error junction, gain, integrator plant), exported to a plain-Python
    dictionary and to a JSON file.

# WHY IT MATTERS
    A model that only exists as live Python objects cannot be diffed,
    versioned, sent to a colleague, or loaded by another tool. to_dict()
    captures the NETLIST -- every block's class, name, initial state and
    constructor-visible parameters, plus every connection as
    (block, port) -> (block, port) by name -- which is the foundation
    for model exchange, GUI editors, and experiment logging (dump the
    exact system next to its results). Note the current scope honestly:
    this is EXPORT only; a from_dict() reconstructor is the natural next
    step and blocks with callable parameters (Equation, MathFunction)
    serialize their structure but not the callable itself.

# HOW IT IS SOLVED
    Block.get_config() collects the public, JSON-compatible attributes of
    each block (skipping engine internals); System.to_dict() adds the
    connection list; save_json() writes the whole thing to a file.

# VERIFICATION
    The dictionary is checked block by block and connection by
    connection against the wired system, and the JSON file is read back
    and compared to the in-memory dictionary.
"""

import argparse
import json
from pathlib import Path
import tempfile
from khimsim import System, Constant, Sum, Gain, Integrator


def create_system_and_simulate(show_plot=False):
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    err = sys.add(Sum(signs="+-", name="err"))
    ctl = sys.add(Gain(4.0, name="ctl"))
    plant = sys.add(Integrator(initial_value=0.5, name="plant"))
    ref[0] >> err[0]
    plant[0] >> err[1]
    err[0] >> ctl[0]
    ctl[0] >> plant[0]

    # ---- export to a dictionary ---------------------------------------------
    cfg = sys.to_dict()

    blocks = {b["name"]: b for b in cfg["blocks"]}
    print("blocks:", ", ".join(f"{b['name']}({b['class']})" for b in cfg["blocks"]))
    assert set(blocks) == {"ref", "err", "ctl", "plant"}
    assert blocks["ctl"]["class"] == "Gain"
    assert blocks["ctl"]["params"]["K"] == 4.0
    assert blocks["err"]["params"]["signs"] == ["+", "-"]
    assert blocks["plant"]["x0"] == [0.5]  # initial state kept

    conns = {
        (c["output_block"], c["output_index"], c["input_block"], c["input_index"])
        for c in cfg["connections"]
    }
    print(f"{len(conns)} connections")
    assert conns == {
        ("ref", 0, "err", 0),
        ("plant", 0, "err", 1),
        ("err", 0, "ctl", 0),
        ("ctl", 0, "plant", 1 - 1),
    }

    # ---- write JSON and read it back ----------------------------------------
    temp_dir = Path(tempfile.gettempdir())
    path = temp_dir / "khimsim_loop.json"
    sys.save_json(path)
    with open(path) as fh:
        loaded = json.load(fh)
    assert loaded == json.loads(json.dumps(cfg))  # identical round trip
    print(f"JSON written and re-read: {path} ({path.stat().st_size} bytes)")

    print("-- all assertions passed --")


if __name__ == "__main__":
    # Initialize the parser
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")

    # Enable the gui plot (default is to save plot in a png file)
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")

    # Parse command line inputs
    args = parser.parse_args()

    # Simulate the system
    create_system_and_simulate(show_plot=args.show)
