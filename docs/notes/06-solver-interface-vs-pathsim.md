# The solver interface and centralized integration

The main blocksim engine presents one global state vector to an integration
backend. A backend implements the {py:class}`blocksim.core.Solver` contract and
returns a {py:class}`blocksim.core.SolverResult`.

```{literalinclude} ../../src/blocksim/core.py
:pyobject: Solver
:language: python
```

## What the interface buys

Clock scheduling, event resets and recording remain in the Simulator.
{py:class}`blocksim.core.ScipySolver` delegates integration to SciPy while
managing method selection and structural information such as Jacobian
sparsity. It is more than a bare call-through wrapper.

{py:class}`blocksim.simulator_claude.ClaudeSolver` provides an independent
integration implementation behind the same interface. The user can compare
backends while retaining the same block diagram and orchestration.

## Algebraic and integration errors are distinct

The System resolves algebraic output dependencies before returning a
derivative. That separates the algebraic solver from the integration backend;
it does not make nonlinear algebraic solutions exact. Both solvers have
numerical tolerances and can fail. Check residuals as well as trajectory
convergence.

## Centralized versus partitioned integration

A centralized solver chooses steps for the assembled state vector.
Partitioned co-simulation additionally needs communication times, coupling
interpolation, and a policy for events crossing subsystem boundaries.
Rollback or iteration may be needed to correct a subsystem that advanced with
outdated boundary data.

The earlier PathSim comparison motivated this design note, but interface
breadth alone does not establish accuracy or performance. Compare current
implementations with a specified model, coupling method and tolerance.
For blocksim's separate co-simulation API, see
{py:class}`blocksim.distributed.DistributedSimulator`.
