# 🎭 BlockSim

[![PyPI](https://img.shields.io/pypi/v/blocksim.svg)](https://pypi.org/project/blocksim/)
[![Python Version](https://img.shields.io/badge/python-3.13+-blue.svg)](https://python.org)
[![Documentation](https://github.com/brunogarbe/python-blocksim/actions/workflows/docs.yml/badge.svg)](https://github.com/brunogarbe/python-blocksim/actions/workflows/docs.yml)
[![License: LGPL v3](https://img.shields.io/badge/License-LGPLv3-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0)

`blocksim` is a high-performance Python library for compiling and simulating hybrid dynamical systems (block diagrams). It supports continuous-time ODE dynamics, multi-rate discrete-time clocks, event-driven state transitions (zero-crossings), and simultaneous resolution of algebraic loops.

## Features

- **Continuous-Time Simulation**: Native support for ODE models integrated using adaptive-step solvers (via SciPy `solve_ivp`).
- **Discrete-Time Simulation**: Clock-bound execution (via `PeriodicClock` and `ListClock`) with Zero-Order Hold (ZOH) semantics.
- **Event-Driven Transitions**: High-precision zero-crossing locator that stops integration to apply discrete updates (e.g., bouncing ball, relays) and handles state jumps.
- **Algebraic Loop Solver**: Detects strongly-connected cycles of direct-feedthrough blocks and solves them simultaneously at runtime. The default `ScaledAlgebraicSolver` propagates a seeded operating point along the loop with Picard sweeps before handing over to Newton, and solves in relative terms -- so one residual vector can carry pressures near 1e6 and efficiencies near 1 without the step seeing only the pascals. Blocks declare their own warm start through `Block.initial_output()`.
- **Stiff Detection**: `method="auto"` (the default) linearizes the model at its initial point and compares the fastest decaying mode against the run's time span before choosing between explicit `RK45` and implicit `BDF`. Oscillation is not mistaken for stiffness. Naming a method explicitly skips the probe.
- **Implicit Dynamics (Mass Matrices)**: a block may override `mass_matrix()` and return the right-hand side of `M(t, x, u) dx/dt = rhs` from `derivative()`, instead of forming `M^-1` by hand. Blocks own disjoint states, so the assembled `M` is block diagonal and each solve is local; a constant `M` is factorized once. A *singular* `M` is a DAE, which is reported by name rather than integrated -- model the algebraic part as a feedthrough loop.
- **Sparse Jacobians**: For the implicit solvers (`BDF`, `Radau`) the wiring itself gives the structure of `df/dx`, so scipy finite-differences the Jacobian in a handful of grouped columns instead of one per state, and factors it sparsely. Blocks that know their own structure (`StateSpace`, `Integrator`) sharpen it further; `ScipySolver(use_sparsity=False)` turns it off.
- **Run statistics**: every `SimulationResult` carries a `.stats` record of what the run actually cost -- `nfev`/`njev`/`nlu` summed across every `solve_ivp` call, the number of solver invocations, timeline regions and event restarts, plus the engine's own `output_passes` and algebraic-loop iterations. The ratios are the diagnosis: an implicit method whose `nlu` approaches its call count is refactorizing on nearly every restart, and an explicit one with a large `nfev` over a short span is being held to its step size by stability rather than accuracy -- a stiff problem on the wrong solver. `print(result.stats)` is one line.
- **Symbolic Fusion**: `system.fuse()` walks the compiled evaluation order substituting each block's equations into whatever it feeds, ending with one sympy expression per state and per output, lambdified to numpy. A step then costs one call instead of one per block (2-28x faster per derivative evaluation, growing with block count), and the expressions differentiate, so the implicit solvers get an *exact* Jacobian. Diagrams it cannot write down -- algebraic loops, clocked updates, events, table lookups -- are refused by name rather than silently mis-fused. Needs `blocksim[symbolic]`.
- **Linear Analysis**: everything downstream of `linearize()`, taking its `(A, B, C, D)` tuple straight back -- `poles`/`zeros`/`damp`/`dcgain`, `frequency_response`/`bode`, `margins` (crossings refined by root-finding, not read off a grid), `step_response`/`step_info`, controllability and observability, gramians and `balanced_reduction`, and `lqr`/`lqe`.
- **Pythonic & Flexible Block API**: Leverages method signature inspection so blocks only request the parameters they need (`t`, `x`, `xd`, `u`).
- **Electrical, Power Electronics & Machines**: `Circuit` takes a `Netlist` (R, C, L, sources, gated switches, diodes) and solves the acausal part once, at construction, into an ordinary state-space -- modified nodal analysis reduced through an SVD of the capacitance matrix, which handles the singular `C` a real circuit always has. Switches only change `G`, so every topology shares one state vector and the states carry across a switching instant. Plus `DCMachine`, `PMSM`, `InductionMachine` (dq0), `ClarkePark`/`InverseClarkePark`, and a Thevenin `Battery`.
- **Hydraulics & Fluid Power**: `Volume`, `Orifice`, `Line`, `Pump`, `HydraulicMotor`, `Cylinder`, `Accumulator`, `ReliefValve`, `DirectionalValve`, with an entrained-air `Fluid` model. Pressures are states and flows are outputs, so a hydraulic circuit is causal by construction and needs no loop solver at all. Orifices are regularized so the square-root law is smooth through zero.
- **Thermal Networks**: `ThermalMass` holds a temperature; `Conduction`, `Convection`, `Radiation` and `Advection` report the watts between two of them, kept as separate blocks because they are not the same kind of law. `HeatExchanger` is effectiveness-NTU, with counter, parallel and crossflow arrangements.
- **Driveline & Powertrain**: `RotationalInertia` (speed state) and `TorsionalSpring` (wind-up state) alternate to make a driveline causal; `Gear` is a stateless transformer, torque one way and speed the other. Plus `Clutch`, `Differential` (open or limited-slip), `TorqueConverter` and a lagged `EngineMap`.
- **Astrodynamics & Spacecraft**: `TwoBody` takes perturbations on an input port, so `J2Gravity`, `ExponentialAtmosphere` and `AtmosphericDrag` are separate blocks and what is being modelled is visible in the diagram. `SpacecraftAttitude` integrates a quaternion under Euler's equations, `ReactionWheel` trades body momentum for wheel speed, and `state_to_elements`/`elements_to_state`/`kepler_equation` handle the classical elements.
- **Process & Chemical Plant**: `Tank` (level state, clamped at empty and full), `Reactor` (Arrhenius kinetics with an energy balance and a jacket), `Valve` (linear, equal-percentage or quick-opening, with choked flow), a binary `DistillationColumn` written tray by tray at constant molar overflow, and `StreamMixer`/`StreamSplitter`.
- **Structural & Flexible Bodies**: `BeamModes` gives exact Euler-Bernoulli mode shapes and frequencies from the transcendental roots; `ModalBody` integrates a handful of them as damped oscillators (two states per mode, whatever the geometry). `FiniteElementBeam` assembles consistent mass and stiffness matrices as an independent check, and `LumpedChain` is the blunt mass-and-spring alternative.
- **JSBSim Importer**: `load_jsbsim("737")` reads a [JSBSim](https://github.com/JSBSim-Team/jsbsim) aircraft XML and hands back a block whose ports are derived from the file -- an aircraft whose deck never mentions flaps has no flap port. Tables become `LookupTable1D`/`LookupTable2D`; the function trees become expressions. 53 of the 60 aircraft JSBSim ships import -- 1490 aerodynamic terms -- and 46 of the 47 that can be driven to a flight condition reproduce a live JSBSim's body forces and moments to machine precision. The remaining seven are refused by name (an empty deck, a 4-D table, a moving reference point), never partially imported. `JSBSimAircraft` then flies a deck on 13-state quaternion equations of motion, with `trim_level()` solving straight-and-level or climbing flight -- a trimmed 737, B747, C172, F-16 and X-15 all hold altitude and airspeed exactly over a hands-off run.
- **Comprehensive Blocks Library**:
  - **Continuous**: Integrator, Filtered Derivative, PID, State-Space, Transfer Function, Zero-Pole, Transport Delay.
  - **Discrete**: Delay, ZOH, Discrete PID, Discrete Transfer Function, Filters, Tapped Delay, Variable Delay.
  - **Discontinuities**: Relay (with hysteresis events), Saturation, Dead Zone, PWM, Coulomb & Viscous Friction.
  - **Math**: Abs, Gain (scalar, vector, and matrix), Math Functions, Sign, Sum.
  - **Sources**: Constant, Step, Ramp, Sine, Pulse, Repeating Sequence, File Reader, Random Noise, Equation.

---

## Installation

Python 3.13+:

```bash
pip install blocksim
```

or, with [uv](https://docs.astral.sh/uv/):

```bash
uv add blocksim
```

That is the whole engine. `import blocksim` needs only `networkx`, `numpy` and
`scipy`, and it stays that way on purpose -- every other library in
`pyproject.toml` is behind a lazy import that raises with the install line if
it is missing.

| Extra | Brings in | What it turns on |
|---|---|---|
| `symbolic` | sympy | `System.fuse()` |
| `fmu` | fmpy | importing and co-simulating FMUs |
| `export` | pandas, xarray, openpyxl | `to_pandas` / `to_xarray` / `to_excel` |
| `viz` | matplotlib, plotly, pyvista | `SimulationResult.plot()` and the 3D examples |
| `examples` | `viz` + schemdraw | everything under `examples/` that draws |
| `design` | casadi, do-mpc, cvxpy, pymoo, SALib | designing a controller against a blocksim plant |
| `validation` | ~26 packages | other people's solvers, to check against |
| `all` | all of the above | |

Take an extra with `pip install "blocksim[viz]"`, or `uv sync --extra viz` in a
source checkout.

`validation` is heavy on purpose -- it exists to install ANDES, Cantera,
JSBSim, `fluids`, `ht` and the rest so an example can run them alongside.
Consider a separate environment for it.

### From source

```bash
git clone https://github.com/brunogarbe/python-blocksim.git
cd python-blocksim
uv sync
```

---

## Quick Start Example

Here is a simple example of a closed-loop system containing a continuous-time Plant ($x' = -x + u$) controlled by a proportional controller ($u = K(ref - y)$).

```python
import numpy as np
import matplotlib.pyplot as plt
from blocksim import System, Simulator, Step, Gain, Integrator, Sum

# 1. Instantiate the blocks
ref = Step(step_time=1.0, initial_value=0.0, step_value=2.0, name="reference")
error = Sum(signs="+-", name="error")
ctrl = Gain(K=4.0, name="controller")
plant = Integrator(initial_value=0.0, name="plant")

# 2. Add blocks to the system
sys = System()
sys.add(ref)
sys.add(error)
sys.add(ctrl)
sys.add(plant)

# 3. Connect the diagram
sys.connect(ref, 0, error, 0)    # ref -> positive input of sum
sys.connect(plant, 0, error, 1)  # plant output -> negative input of sum
sys.connect(error, 0, ctrl, 0)   # error -> controller
sys.connect(ctrl, 0, plant, 0)   # controller output -> plant integrator

# 4. Compile and Run the Simulation
sys.compile()
sim = Simulator(sys)
t, y = sim.run(t_start=0.0, t_final=5.0)

# 5. Plot Results
# Extract global output indices of the blocks
ref_idx = sys.blocks_spec[ref].output_index[0]
plant_idx = sys.blocks_spec[plant].output_index[0]

plt.plot(t, y[ref_idx, :], 'r--', label="Reference")
plt.plot(t, y[plant_idx, :], 'b-', label="Plant State")
plt.xlabel("Time (s)")
plt.ylabel("Value")
plt.legend()
plt.title("Proportional Feedback Loop")
plt.show()
```

---

## Repository layout

```
src/blocksim/     40 modules: the engine, then blocks written against it
test/            1339 tests, grouped by what a failure would tell you
examples/        70 standalone scripts, by domain
docs/            sphinx sources; notes/ is the long-form prose
```

Three indexes, each next to what it describes:

* [`examples/README.md`](examples/README.md) -- what every script does, and
  what it needs installed.
* [`test/README.md`](test/README.md) -- how the suite is grouped, and why.
* [`docs/notes/README.md`](docs/notes/README.md) -- the design notes,
  starting with a command-by-command walkthrough of `Simulator.run()`.
  These read on GitHub as they are, and `make html` renders the same files
  into the docs site alongside the API reference.

[`AI.md`](AI.md) is the orientation for extending the library: the `Block`
contract, the parameter-adapter convention, feedthrough, and how to write an
event that terminates.

Every module in `src/blocksim/` carries a docstring saying what it models,
what it deliberately does **not**, and which library to reach for instead.
Several record a measured error bound rather than a claim.

---

## Building the Documentation

The Sphinx site combines MyST Markdown tutorials and theory, API reference pages
from public exports, and a catalog of every example. Eight fast examples execute
as a Sphinx-Gallery collection; tutorial snippets run with the doctest builder.

```bash
uv sync --inexact --group docs
uv run --no-sync python tools/check_docs.py
```

Open `docs/_build/html/index.html`. The check fails on Sphinx diagnostics,
missing public API entries, stale example metadata, failing gallery/tutorial
assertions, or broken local HTML links. CI builds with only core and docs
dependencies on Linux and Windows. `--inexact` preserves already installed
extras; `--no-sync` prevents a later command from pruning them.

Narrative sources live under `docs/start`, `tutorials`, `guides`, `theory` and
`development`. Edit Python docstrings for API content and
`examples/manifest.json` for example metadata. `docs/_generated` and
`docs/_build` are generated; do not edit or commit them. See
[documentation development](docs/development/index.md) for conventions.

---

## Running Tests

```bash
uv run pytest
```

`testpaths` is configured, so that works from anywhere in the repository. One
group at a time:

```bash
uv run pytest test/domain
```
