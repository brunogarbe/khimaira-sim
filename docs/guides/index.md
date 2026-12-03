# How-to guides

## Choose a solver and tolerances

Pass a method and tolerances to {py:class}`blocksim.core.Simulator`, or pass a
{py:class}`blocksim.core.ScipySolver` instance. Use RK45 as a starting point for
smooth nonstiff models; investigate Radau or BDF when strongly decaying modes
force very small explicit steps. The automatic selector is a heuristic, not a
proof of accuracy. Inspect `result.stats` and repeat the run at tighter tolerances.

`rtol` controls relative error and `atol` the small-state error scale.
Choose tolerances using the physical scales of the states.
`dt_max` limits step size; it does not set a guaranteed uniform output grid.
A smaller step can be needed to resolve forcing, events or plotted detail.

## Diagnose wiring and algebraic loops

Give blocks distinct names. Check port counts, unit labels and signs.
A declared `u` argument in an output method normally signals direct
feedthrough. Do not remove it merely to break a reported loop: that would hide
a real dependency. Use a dynamic element only when the modeled system has that
dynamics, or solve the algebraic constraint.

For difficult loops, examine residual scales and initial guesses. A failed
algebraic solve is not a valid simulated result. See
{py:class}`blocksim.core.ScaledAlgebraicSolver` and
[algebraic-loop theory](../theory/hybrid.md).

## Record and export results

Use `Simulator.run(record=[...])` to record selected blocks, ports or names.
This controls recording cost, not which blocks participate in the simulation.
Access only channels that were recorded.

{py:class}`blocksim.core.SimulationResult` provides CSV and JSON export
without pandas; DataFrame, Excel and xarray export need the export extra.
Use `result.to_csv("run.csv")` or `result.to_json("run.json")`.
Save model parameters, units, solver settings, package version and random seeds
alongside trajectories when reproducibility matters.

## Import an FMU

Install the FMU extra and choose {py:class}`blocksim.fmu.FMUModelExchange`
or {py:class}`blocksim.fmu.FMUCoSimulation` according to the FMU's supported
interface. Model Exchange uses the host integration path; Co-Simulation
advances the FMU's internal solver at communication points. A smaller host
tolerance cannot repair communication error by itself.

The [FMU example](../_generated/examples/index.md#fmu) documents its specific
fixture and assumptions. Verify platform compatibility and that required
variables are mapped before comparing results.
