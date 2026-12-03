"""
Example 02 -- SVG Block Diagram Generation
===================================================

This example demonstrates how to use the `sys.svg()` feature of the `System` class
to generate a clean, vector-based SVG block diagram of your compiled system diagram.

The layout engine automatically:
  1. Computes layout columns (levels) via topological sorting.
  2. Places blocks in rows to avoid overlap.
  3. Formats Sum blocks as textbook circles with summing signs (+/-).
  4. Routes connection signals orthogonally (including bottom-routed feedback paths).
"""

import os
from blocksim import System, Step, Sum, Gain, Integrator


def main():
    # 1. Instantiate the blocks of a cascade feedback loop
    outer_ref = Step(
        step_time=1.0, initial_value=0.0, step_value=2.0, name="OuterReference"
    )
    outer_error = Sum(signs="+-", name="OuterError")
    outer_ctrl = Gain(K=2.0, name="OuterController")

    inner_error = Sum(signs="+-", name="InnerError")
    inner_ctrl = Gain(K=4.0, name="InnerController")

    plant_inner = Integrator(initial_value=0.0, name="PlantInner")
    plant_outer = Integrator(initial_value=0.0, name="PlantOuter")

    inner_sensor = Gain(K=1.0, name="InnerSensor")
    outer_sensor = Gain(K=1.0, name="OuterSensor")

    # 2. Add them to the system
    sys = System()
    sys.add(outer_ref)
    sys.add(outer_error)
    sys.add(outer_ctrl)
    sys.add(inner_error)
    sys.add(inner_ctrl)
    sys.add(plant_inner)
    sys.add(plant_outer)
    sys.add(inner_sensor)
    sys.add(outer_sensor)

    # 3. Connect the ports
    sys.connect(outer_ref, 0, outer_error, 0)
    sys.connect(outer_error, 0, outer_ctrl, 0)
    sys.connect(outer_ctrl, 0, inner_error, 0)

    sys.connect(inner_error, 0, inner_ctrl, 0)
    sys.connect(inner_ctrl, 0, plant_inner, 0)
    sys.connect(plant_inner, 0, plant_outer, 0)

    sys.connect(plant_inner, 0, inner_sensor, 0)
    sys.connect(inner_sensor, 0, inner_error, 1)  # Inner Feedback Loop

    sys.connect(plant_outer, 0, outer_sensor, 0)
    sys.connect(outer_sensor, 0, outer_error, 1)  # Outer Feedback Loop

    # 4. Compile the system
    sys.compile()

    # Name the output port for clear labeling
    plant_outer.outputs[0].name = "y"

    # 5. Generate the SVG block diagram specifying outputs and custom style options
    custom_style = {
        "stroke_width_block": 3,
        "col_spacing": 40,
        "colors": {
            "OuterController": "#10b981",  # Green
            "InnerController": "#06b6d4",  # Cyan
            "PlantInner": "#8b5cf6",  # Violet
            "PlantOuter": "#d946ef",  # Fuchsia
        },
    }
    svg_content = sys.svg(outputs=[plant_outer], style=custom_style)

    # 6. Save the SVG file
    output_filename = "block_diagram.svg"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(svg_content)

    print("Successfully generated block diagram!")
    print(f"Saved SVG output to: {os.path.abspath(output_filename)}")
    print(
        "Open this file in a web browser to view the clean, vector-based textbook layout."
    )


if __name__ == "__main__":
    main()
