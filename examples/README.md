# Examples

The 70 scripts are standalone demonstrations, grouped by subject. The Sphinx
site generates a complete catalog from `manifest.json`, including dependencies,
approximate runtimes and verification type; eight fast examples execute in its gallery.

```bash
uv run --no-sync python examples/continuous/ex01_source_integrator.py
```

Figures (`.png`, `.html`, `.svg`) are written next to the script and are not
committed — each run rewrites them.

## What you need installed

| Group | Install | Needed by |
|---|---|---|
| nothing extra | `uv sync` | most of `core/`, `continuous/`, `discrete/`, `discontinuous/`, `analysis/ex01–02` |
| drawing | `uv sync --extra examples` | anything that plots — matplotlib, plotly, pyvista, schemdraw |
| symbolic capability | `uv sync --inexact --extra symbolic` | symbolic equations and fusion |
| FMU capability | `uv sync --inexact --extra fmu` | FMU import example |
| result export | `uv sync --inexact --extra export` | pandas, Excel and xarray outputs |
| design tools | `uv sync --extra design` | `control/ex03` (do-mpc), `analysis/ex04` (SALib), `structural/ex02` (pymoo) |
| other people's solvers | `uv sync --extra validation` | every script below marked *checked against* |

A script that needs a library it cannot find says which extra to install and
exits, rather than failing on the import.

## Start here

`core/` first if the question is how to *build* a diagram; `continuous/` first
if it is what a diagram can *do*.

| | |
|---|---|
| [`core/`](core) | Wiring, and what `compile()` makes of it: fan-out, algebraic loops, `feedback()`, `SubSystem`, the `>>` operator, auto-discovery, expressions in wires. |
| [`continuous/`](continuous) | The smallest possible simulation, then first-order, oscillator, Van der Pol, Lorenz. |
| [`discrete/`](discrete) | Sampled control: ZOH, `ListClock` sequences, multi-rate inner/outer loops, digital filtering. |
| [`discontinuous/`](discontinuous) | Events: bouncing ball, thermostat hysteresis, stick-slip friction. |
| [`data/`](data) | Getting results out — `SimulationResult`, lookup tables, SVG diagrams, `to_dict()` / `save_json()`. |

## Analysis and design

| | |
|---|---|
| [`analysis/`](analysis) | `trim()`, `steady_state()`, `linearize()`, `sensitivity()`. `ex03` is *checked against* python-control; `ex04` does a Sobol decomposition with SALib. |
| [`control/`](control) | P vs PI cruise control, driving a unicycle to a point, an MPC designed in do-mpc against a blocksim plant, and a Kalman filter recovering a state no sensor measures. |
| [`symbolic/`](symbolic) | A model written as sympy equations rather than as a `Block` subclass, blocks declared from plain callables, and `System.fuse()` — the measured speedup, the exact Jacobian, and the diagrams it refuses. |
| [`simulator/`](simulator) | The same model through the two alternate simulators, neither of which uses scipy. |
| [`distributed/`](distributed) | Co-simulation by waveform relaxation, and windowed co-simulation carrying state across macro-steps. |
| [`fmu/`](fmu) | The same FMU imported as Model Exchange and as Co-Simulation, and why the choice decides your accuracy. |

## Physical domains

| | |
|---|---|
| [`aircraft/`](aircraft) | F-16 trim and flight modes, an elevator doublet, and the high-fidelity Nguyen-table version linearized and stabilized. Plus importing JSBSim's own decks, *checked against* a live JSBSim. |
| [`atmosphere/`](atmosphere) | The ISA, *checked against* `ambiance` — including what feeding it geometric altitude costs. |
| [`rotation/`](rotation) | Attitude conventions, *checked against* `pytransform3d`. |
| [`astro/`](astro) | A sun-synchronous ground track, and why it is sun-synchronous. |
| [`power/`](power) | Classical and subtransient machines, *checked against* ANDES — including exactly where they part — and a one-line diagram drawn from the grid that is solved. |
| [`electrical/`](electrical) | The schematic drawn from the netlist that is simulated. |
| [`propulsion/`](propulsion) | A two-spool turbofan sized at the JT9D design point, and what the burner's missing dissociation actually costs, *checked against* Cantera. |
| [`thermal/`](thermal) | Effectiveness-NTU and a film coefficient, *checked against* `ht`. |
| [`hydraulics/`](hydraulics) | Where the line model stops being true, *checked against* `fluids`. |
| [`structural/`](structural) | Mode shapes rendered in pyvista, and a Pareto front from pymoo with a closed form to check it against. |
| [`mechanism/`](mechanism) | Constrained multibody: pendulum in Cartesian coordinates, bead on a wire, double pendulum. |
| [`vehicle/`](vehicle) | Handling against bicycle-model theory, and lateral load transfer. |
| [`driveline/`](driveline) | An automatic powertrain launching: why inertia–compliance–inertia is causal, what a torque converter does, and what a small inertia next to a stiff shaft costs in solver steps. |
| [`process/`](process) | Tank level control — the clamp that stops a negative level becoming a NaN, and the three valve characteristics. Then a CSTR with three steady states, where half a degree at the start decides between 320 K and 430 K. |
| [`robotics/`](robotics) | An arm from URDF, and why the loop belongs in the model. Then pure-pursuit path tracking: one tuning knob buying two things, and the standing offset geometry cannot remove. |
| [`avionics/`](avionics) | What an ARINC 429 bus costs a control loop, and whether a MIL-STD-1553B frame schedule fits. |
| [`comm/`](comm) | A 16-QAM link whose error rate matches the closed form, and what flat fading does to it when nothing estimates the channel. |
| [`radar/`](radar) | The range equation and the fourth-root price of detection range — plus a measurement of why the carrier is not simulated literally. |

## Conventions

Scripts are named `exNN_topic.py`, numbered within their directory. The number
in the module docstring matches the filename.

The ones marked *checked against* above are the reason the `validation` extra
exists: rather than asserting a recorded value, they run somebody else's
implementation alongside and print the discrepancy — and where a discrepancy
is real, they characterise how it scales rather than explaining it away.

## Documentation metadata

Update `manifest.json` when adding or renaming a script. The documentation build
checks that every script appears exactly once. Gallery entries must run with only
the core and docs dependencies; other examples are published as source with their
required extras. Runtime figures are approximate measurements, not time limits.
