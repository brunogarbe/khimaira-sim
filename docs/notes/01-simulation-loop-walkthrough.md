# The simulation loop

This note follows the current {py:meth}`blocksim.core.Simulator.run` path.
The [hybrid theory chapter](../theory/hybrid.md) explains the mathematical
contract; this page connects it to the engine implementation.

## Compile the diagram

Compilation resolves wiring, expands subsystems, allocates local-to-global
indices and constructs the output evaluation plan. The plan can contain whole
blocks, partial output evaluations or condensed algebraic groups. State
derivatives are evaluated after the outputs they depend on are available.

{py:class}`blocksim.core.BlockData` carries the resolved input mapping.
Unconnected inputs become zero. The current gather implementation is included
directly from source:

```{literalinclude} ../../src/blocksim/core.py
:pyobject: System._local_input
:language: python
```

## Initialize and select the execution path

The simulator initializes the System and solver for the run. Systems with
continuous states use integration between boundaries; systems without them
use the sampled/algebraic path. Cleanup belongs to the run lifecycle, including
early termination and exceptions. See the current dispatch and cleanup code:

```{literalinclude} ../../src/blocksim/core.py
:pyobject: Simulator.run
:language: python
```

## Obtain clock regions lazily

{py:meth}`blocksim.core.Scheduler.iter_regions` obtains boundaries on demand.
A dynamically rescheduled clock can therefore affect the next region.
The eager `get_regions()` helper remains available for callers that
explicitly want a list, but is not the simulation loop's scheduling path.

Clocks attached to a region are applied at its start. Continuous states then
advance through that region under the resulting held inputs.

## Evaluate derivatives and locate events

The System evaluates required outputs, gathers each block's local inputs and
states, and asks it for derivatives. Algebraic groups use a numerical residual
solve during output evaluation. A solver backend receives the resulting
global derivative function and event guards.

A located event interrupts integration. Its handler can reset local state or
mode; integration then restarts with the updated model. Repeated zero guards
require a mode or settling rule, as demonstrated in the
[custom-event tutorial](../tutorials/custom-events.md).

## Record the result

{py:class}`blocksim.core.SimulationResult` packages recorded channels, time,
events and run statistics. Selecting fewer recorded channels reduces recording
work without removing blocks from the simulated diagram.
