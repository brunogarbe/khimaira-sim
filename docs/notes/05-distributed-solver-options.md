# What a distributed solver would mean here

"Distributed solver" is ambiguous, and the three things it can mean sit at completely different points on the effort/value curve. The right answer depends on which you want, so let me separate them and then say which one blocksim's architecture actually wants.

## First, why single-simulation distribution is inherently hard here

blocksim integrates a **monolithic global state vector**: `derivative(t, x)` ([core.py](https://github.com/brunogarbe/python-blocksim/blob/main/src/blocksim/core.py)) computes the *entire* output vector, then every block's `dx`. One solver, one `x`, and each evaluation touches everything. That design is what makes feedback-through-integrators and SCC-condensed algebraic loops correct — but it's also fundamentally **serial within one integration**: you can't advance half the state vector without the other half's outputs. So there's no free lunch where you shard `x` across machines and keep the same numerics.

That leaves three real options, in increasing difficulty.

## A. Ensemble parallelism (the 90% win — start here)

Run *many independent simulations* in parallel, not one simulation across many workers. This needs **zero engine changes** because a `System` is self-contained and `SimulatorClaude`/`Simulator` are cheap to construct.

You already have the seed: `sensitivity()` ([analysis.py](https://github.com/brunogarbe/python-blocksim/blob/main/src/blocksim/analysis.py)) runs `2P+1` independent simulations serially. Parallelizing it is a `ProcessPoolExecutor.map` over the factory-built systems — the factory pattern was already chosen so each run builds a fresh `System`, which is exactly what pickles cleanly across processes. Same for parameter sweeps, Monte Carlo robustness studies, and gain-tuning loops.

```python
def run_one(params):
    return Simulator(factory(**params)).run(0, T, dt_max=dt)
with ProcessPoolExecutor() as pool:
    results = list(pool.map(run_one, param_grid))
```

This is embarrassingly parallel, near-linear scaling to the core count, trivially extends to a cluster (joblib/dask/MPI backends), and covers the use cases people actually reach for "distributed" to solve. **This is what I'd build first, as a `parallel=` option on `sensitivity()` and a small `ensemble()` helper.**

## B. Co-simulation / subsystem partitioning (the real "distributed solver")

This is distributing *one* simulation, and blocksim already contains a working prototype of it: `FMUCoSimulation` ([fmu.py](https://github.com/brunogarbe/python-blocksim/blob/main/src/blocksim/fmu.py)). An FMU-CS block *owns its own solver*, is stepped with `doStep(t, H)` at communication points, and holds its outputs between them like a ZOH. Generalize that from "one FMU" to "each partition is an independently-integrated subsystem" and you have a distributed co-simulation master.

**How it works:**
1. **Partition** the block graph into K subsystems, each a `System` with its own `Simulator`/`Solver` and its own slice of the state.
2. **Cut only across non-feedthrough edges.** This is the key, and blocksim hands it to you: the feedthrough dependency graph built in `compile()` ([core.py](https://github.com/brunogarbe/python-blocksim/blob/main/src/blocksim/core.py)) already marks which edges carry an instantaneous algebraic dependency. If every cut passes through a state (integrator/delay/hold), then neither side's output *instantaneously* depends on the other's — so the boundary signal can be held/extrapolated over a macro-step with a consistent, well-posed coupling. Cut across a feedthrough edge and you've split an algebraic loop across machines, which needs a *distributed* root-find at every communication point — avoid it.
3. **Couple over a macro-step H.** At each communication point, subsystems exchange the boundary signals crossing the cuts, then each integrates `[t, t+H]` independently with its boundary inputs held (ZOH) or extrapolated. Two schemes:
   - **Jacobi** (all subsystems use last window's boundary values): fully parallel, but coupling error O(H).
   - **Gauss–Seidel** (subsystem B uses A's fresh output): more stable, but serial in the coupling order.
   - **Waveform relaxation**: iterate the window to convergence before advancing — recovers accuracy at the cost of re-integrating the window several times.

**The three hard problems, and where blocksim already helps or doesn't:**

- **Events across boundaries → rollback.** If subsystem A fires an event mid-window, the boundary signal B integrated past (under the old extrapolation) is now wrong. You need either H small enough to ignore it, or **checkpoint-and-rollback**: save each subsystem's solver state at the window start, and re-run B if A's boundary changed. FMI has `getFMUstate`/`setFMUstate` for exactly this; blocksim's `Solver` ABC would need a `save_state()`/`restore_state()` contract, and `SimulatorClaude` (being pure-Python, no opaque scipy solver state) is far easier to checkpoint than the scipy backend. This is the single biggest piece of new machinery.
- **Clocks/regions.** `Scheduler.iter_regions` merges *all* clocks globally into exact regions ([core.py](https://github.com/brunogarbe/python-blocksim/blob/main/src/blocksim/core.py)). Distributed, each subsystem has its own scheduler and the macro-step H must reconcile with tick times — cleanest is to force H to divide the clock periods so communication points and ticks coincide.
- **Determinism.** Jacobi coupling makes results depend on partition and H; you lose the bit-exact reproducibility the monolithic engine gives. That has to be an accepted, documented tradeoff.

The payoff: subsystems run on different cores/machines/processes, stiff and non-stiff parts can use *different solvers and step sizes* (multi-rate integration, not just multi-rate sampling), and it's the natural home for hardware-in-the-loop and real-time partitions. This is also, not coincidentally, PathSim's decentralized architecture and the whole reason the FMI co-simulation standard exists.

## C. Parallel-in-time (Parareal) — probably not worth it

Split the *time axis* into slices, run a cheap coarse solver serially to seed them, then refine all slices with a fine solver in parallel and iterate. It parallelizes a single trajectory — but it needs smoothness and many iterations to beat serial, and it degrades badly on exactly what blocksim specializes in: **hybrid systems with events, stiffness, and chaos** (a bouncing ball or Lorenz attractor defeats the coarse predictor). I'd skip it for this library.

## Recommendation

Do **A** now — it's a config flag on work you've already structured for it (`sensitivity`'s factory pattern), it scales linearly, and it delivers what most users mean by "distributed." Treat **B** as the serious architectural project: it's a real distributed solver, it extends the `FMUCoSimulation` idea you've already validated, and the cut-across-non-feedthrough rule falls straight out of the feedthrough graph `compile()` builds — but budget for the rollback/checkpoint machinery and the loss of bit-exact determinism, because those are the parts that make co-simulation genuinely hard rather than just fiddly. Skip **C**.
