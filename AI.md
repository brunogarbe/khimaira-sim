# BlockSim - AI Context & Developer Guide

This document provides architectural details, conventions, and design patterns of the `blocksim` package. It is designed to help AIs and developers understand the codebase quickly and modify or extend it safely.

---

## Repository Structure

```
python-blocksim/
├── src/blocksim/          40 modules -- see below
├── test/                 grouped by what a failure tells you; test/README.md
├── examples/             70 standalone scripts by domain; examples/README.md
├── docs/                 Sphinx + MyST; _generated/ is derived, tutorials/theory are prose
└── references/           papers the models came from (not tracked)
```

`src/blocksim/` in four layers. Only the first is the engine; everything
else is blocks written against it.

**The engine**

| | |
|---|---|
| `core.py` | `Block`, `System`, `Simulator`, clocks, `Scheduler`, `SubSystem`, the solvers, events, algebraic-loop condensation. Its module docstring is the map. |
| `_logging.py` | The subsystem loggers. The only thing `import blocksim` loads eagerly. |
| `auxiliar.py` | Shared helpers, including `check_signal_similarity`. |
| `fusion.py`, `symbolic.py` | `System.fuse()` -- sympy substitution down to one expression per state. Needs `blocksim[symbolic]`. |
| `analysis.py` | `trim`, `linearize`, `lqr`/`lqe`, margins, gramians, `sensitivity`. |
| `gemini.py`, `simulator_claude.py` | Two independent simulators kept as cross-checks. See `gemini.py`'s docstring for why three implementations is not redundancy. |
| `distributed.py`, `fmu.py` | Co-simulation, and the FMU bridge (`blocksim[fmu]`). |

**General-purpose blocks**

`continuous.py`, `discrete.py`, `discontinuities.py`, `math.py`,
`sources.py`, `table.py`, `control.py`.

**Shared physics**

`rotation.py` (one quaternion convention for the whole library),
`atmosphere.py` (one ISA table), `thermo.py`.

**Domain libraries**

`aerospace.py`, `f16.py`, `f16_hifi.py`, `jsbsim.py`, `astro.py`,
`avionics.py`, `power.py`, `electrical.py`, `propulsion.py`,
`hydraulics.py`, `thermal.py`, `process.py`, `structural.py`,
`mechanics.py`, `manipulator.py`, `robotics.py`, `vehicle.py`,
`driveline.py`, `comm.py`, `radar.py`.

Every module has a docstring that states what it models, what it does
*not*, and which library to reach for instead when it does not. Read that
first -- several record measured error bounds rather than claims.

---

## Core Architecture

The simulation engine is implemented in [core.py](src/blocksim/core.py).

### 1. Flexible Method Signatures via `_build_adapter`
To keep block implementation clean, subclasses of `Block` do not need to accept all simulation parameters. Instead, they specify only the parameters they need in their `derivative`, `output`, and `update` methods. 
The permitted parameter names are `t` (time), `x` (continuous state), `xd` (discrete state), and `u` (block inputs).

The `_build_adapter` helper inspects the signature of the overridden method and maps the solver's call `(t, x, xd, u)` to the block method's arguments:
```python
# A continuous block needs state and input:
def output(self, t, x, u):
    return x[0] + u[0]

# A source block only needs time:
def output(self, t):
    return np.array([np.sin(t)])

# A ZOH discrete block needs no parameters to output:
def output(self):
    return self.y_hold
```

### 2. State & Width Conventions
- All port widths (`num_inputs`, `num_outputs`, `num_states`, `num_discrete`) are compiled into global flat arrays by the `System` class during `sys.compile()`.
- Inside block routines (`output`, `derivative`, `update`), inputs `u`, states `x`, and outputs `y` are **1D NumPy arrays** representing the block's local ports.
- **Unconnected inputs** default to `0.0`.

### 3. Continuous vs. Discrete Systems
The `Simulator` runs in one of two modes:
- **`simulate_nostates`**: Used when `total_num_states == 0`. It evaluates algebraic loops and discrete block updates at scheduled clock ticks using a simple grid.
- **`simulate_scipy`**: Used when `total_num_states > 0`. It uses SciPy's adaptive step integration (`solve_ivp`) for continuous regions. On a clock tick or a zero-crossing event, the simulator pauses, executes the block updates / event handlers, and restarts integration.

---

## How to Implement Blocks

### 1. Continuous Blocks
- Should override `derivative(self, ...)` to calculate $\dot{x}$.
- Must override `output(self, ...)` to calculate outputs $y$.
- Example:
  ```python
  class Integrator(Block):
      def __init__(self, initial_value=0.0):
          super().__init__(num_inputs=1, num_outputs=1, num_states=1)
          self.x0 = np.array([initial_value])
          
      def derivative(self, t, x, u):
          return u  # dx/dt = u
          
      def output(self, t, x):
          return x  # y = x
  ```

### 2. Discrete Blocks
- Must bind to a `Clock` (usually a `PeriodicClock` created inside `__init__` if not provided).
- Output is held constant (ZOH). The `output` method should return the held value and **not** depend on `u` (otherwise, it creates continuous direct-feedthrough loops).
- Override `update(self, t, u)` (or `update(self, u)`) to calculate the next state and outputs at the clock tick.
- Example:
  ```python
  class ZeroOrderHolder(Block):
      def __init__(self, period=0.1, clock=None):
          super().__init__(num_inputs=1, num_outputs=1, num_discrete=1, clock=clock)
          if self.clock is None:
              self.clock = PeriodicClock(period=period, start=0.0)
          self.clock.bind(self)
          self.y_hold = np.zeros(1)
          
      def output(self):
          return self.y_hold
          
      def update(self, t, u):
          self.y_hold = np.copy(u)
  ```

### 3. Direct Feedthrough (`has_direct_feedthrough`)
- The compiler uses a topological sort to arrange execution. If block output depends on input `u` at the *current* time, `has_direct_feedthrough` must be `True`.
- By default, `has_direct_feedthrough` is `True` if `u` is in the signature of `output()`.
- For blocks like `StateSpace`, override this property to return `True` only if there is a feedthrough matrix (e.g., `np.any(self.D != 0)`), which breaks false algebraic loops.
- Discrete/ZOH blocks must have `has_direct_feedthrough = False` to break algebraic cycles in feedback loops.

### 4. Zero-Crossing Events
- For discontinuites, register an event using `self.add_event(event_fn, handler_fn, direction)`.
- `event_fn` should return a float that crosses zero at the discontinuity.
- `handler_fn` is called when the solver locates the crossing, letting you update internal modes/states cleanly.
- Example:
  ```python
  class Relay(Block):
      def __init__(self, threshold=1.0):
          super().__init__(num_inputs=1, num_outputs=1)
          self.current_state = False
          self.add_event(self.relay_event, self.relay_handler, direction=0)
          
      def relay_event(self, t, u):
          return u[0] - self.threshold
          
      def relay_handler(self, t, u):
          self.current_state = u[0] >= self.threshold
  ```

---

## Testing Guidelines

- Tests live under `test/`, grouped by what a failure would tell you:
  `core/` (the engine), `blocks/` (general-purpose block libraries),
  `domain/` (one physical domain each), `simulator/` (the alternate
  simulators), `fmu/`. `test/README.md` has the table.
- There is no `conftest.py` and no `__init__.py`; test modules are
  independent and `--import-mode=importlib` is set in `pyproject.toml`.
- `uv run pytest` runs everything -- `testpaths` is configured, so it works
  from anywhere in the repository.
- Use the `get_out(sys, block, idx)` helper to extract the correct global
  index of a block's output port:
  ```python
  def get_out(sys, block, idx=0):
      return sys.blocks_spec[block].output_index[idx]
  ```
- Use `np.interp` to sample continuous variables at exact target times, to
  avoid grid/interpolation mismatches from adaptive ODE steps.
- Prefer checking against an independent implementation over checking
  against a recorded value. Where a discrepancy shows up, characterise how
  it *scales* -- with step size, with a time constant, with `dt` squared --
  rather than accepting or dismissing it. That is how the two real bugs in
  `power.py` were found.
