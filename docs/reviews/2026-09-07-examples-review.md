# Examples review — 2026-09-07

**All 70 example scripts passed in the current full environment**, across a complete batch and a longer rerun of the manipulator example. The collection covers 29 subject folders and is already broad, especially in engineering. The most valuable improvements are stronger assertions, a searchable gallery, a short introductory path and examples in subjects outside the current engineering concentration.

## Verification and evidence

- CPython 3.13.13 on Windows; subprocess per example, default arguments, UTF-8, Matplotlib Agg and offscreen PyVista. BLAS/OpenMP threads limited to one per process.
- Main batch: two workers, 180-second per-script timeout; 69 passed and one timed out; 522.170 seconds elapsed.
- The timed-out manipulator example was rerun alone with a 600-second timeout and passed in 272.337 seconds. The first timeout is a runtime limit, not an assertion failure.
- All scripts parse; imports are available in the existing environment. 68 scripts contain assertions; the SVG and JT9D demonstrations do not.
- All 70 PNG files found under examples decoded without errors. Three representative plots were visually inspected: F-16 elevator doublet, reactor runaway, and PyVista structural mode shapes. This was not an exhaustive visual or interactive HTML review.
- These runs demonstrate execution and existing assertions in this environment. They do not establish clean-install compatibility for every extra or prove all models physically valid. Some assertions have the weaknesses below.

Reusable [runner](verify_examples.py), [main results](example-verification/results.json), [manipulator rerun](example-verification-manipulator/results.json). Per-script stdout/stderr logs are in the same result directories.

```powershell
.\.venv\Scripts\python.exe -u docs/reviews/verify_examples.py --workers 2 --timeout 180
.\.venv\Scripts\python.exe -u docs/reviews/verify_examples.py --workers 1 --timeout 600 --match ex01_manipulator --output docs/reviews/example-verification-manipulator
```

The rerun command is retained to reproduce the actual audit. A future full run can use a 600-second timeout for all examples, or preferably per-example runtime metadata.

## Findings

### P1 — impact-time comparisons can pass with incorrect event times

`examples/discontinuous/ex01_bouncing_ball.py:120`, `examples/simulator/ex01_simulator_claude.py:164`, and `examples/simulator/ex02_simulator_gemini.py:129` call `check_signal_similarity(actual_times, actual_times, expected_times, expected_times, ...)`.

The helper interpolates one signal onto the other's time coordinates. Both signals describe the identity function, so this does not validate corresponding timestamps. An independent probe with actual times [1.0, 2.2, 3.0], expected times [1.0, 2.0, 3.0], and atol=1e-6 returns True despite a 0.2-second error.

Check event counts first, then compare timestamp arrays directly with `np.testing.assert_allclose(actual, expected, rtol=0, atol=...)`. Keep interpolated signal comparison for trajectories where it is appropriate. Include missing and extra events as failure cases.

### P2 — heat-exchanger reference comparison silently masks NaN

`examples/thermal/ex01_exchanger_and_film_vs_ht.py:179-182` includes Cr=0 in the reference grid. The installed ht implementation returns NaN for its “crossflow approximate” correlation at NumPy-scalar Cr=0. Because `max(0.0, nan)` is 0.0, the worst-error accumulator hides that comparison and the final tolerance assertion passes.

The example already separately verifies an analytic Cr=0 limit. Exclude that singular reference case explicitly and use the analytic test there; require every other reference value and error to be finite before accumulating maxima. This is a defect in the validation claim, not evidence that khimsim's analytic limiting result is wrong.

### P2 — two demonstrations lack numerical or structural assertions

`examples/data/ex02_block_diagram_svg.py` writes SVG without validating its structure. Parse the output and check expected labels/connections.

`examples/propulsion/ex01_turbofan_jt9d.py` prints performance comparisons and spool/flow residuals without acceptance thresholds. Assert normalized convergence residuals and basic physical constraints. Explain that synthetic component maps demonstrate a modeling workflow; they do not establish engine-specific predictive accuracy.

### P2 — symbolic performance expectations are machine dependent

`examples/symbolic/ex03_fusion_speedup.py:225` asserts the largest-model speedup exceeds the smallest-model speedup. Around lines 244-253 it also requires the same adaptive time grid and zero trajectory difference.

These assertions passed here, but timing noise and harmless floating-point operation ordering can change them. Keep timing as a reported benchmark; use a separate performance budget only on controlled hardware. Compare equivalent simulations on common output times with documented tolerances and verify relevant events/invariants.

### P3 — manipulator unit spelling and avoidable controller work

`examples/robotics/ex01_manipulator.py:109` declares torque outputs in “Nm”, while the arm expects “N*m”. Normalize the spelling to remove the warnings.

At line 116, the computed-torque controller constructs `M(q)`, adds the velocity term and gravity separately. For this implementation it can instead call:

```python
return self.tree.inverse_dynamics(q, qd, commanded)
```

A three-joint mass matrix takes three inverse-dynamics evaluations, followed by another two for velocity and gravity; the equivalent expression uses one. An in-memory probe over 12 random states found maximum absolute difference 2.84e-14. Best-of-three batches of 50 calls measured 4603.664 microseconds versus 979.288 microseconds: **4.70x faster controller evaluation**. This is not a measured whole-example speedup. [Probe result](example-verification/manipulator_torque_probe.json).

### P3 — discovery and reproducibility need metadata

The repository overview and AI orientation still describe 60 scripts; there are 70. The examples README installation table omits explicit symbolic/FMU/export cases and has no runtime tiers. Its statement that outputs appear next to scripts has exceptions: the SVG sample writes to the current working directory and serialization uses a temporary file.

Add a machine-readable manifest with title, subject, prerequisites, extras, estimated runtime, expected artifacts, deterministic seed and validation type. Generate the index from this manifest and use it to select CI jobs. Give slow examples quick/full modes with separate documented expectations rather than loosening numerical assertions.

## Additional examples worth building

These are proposed demonstrations, not implemented additions. Prefer existing blocks where their contracts fit; use example-local custom Blocks to teach new domains without prematurely expanding the core.

| Priority / subject | Proposed demonstration | Library features and model scope | Meaningful verification |
|---|---|---|---|
| 1 — Energy and electric mobility | Battery powers a DC motor through a load cycle, with motor loss heating and cutoff | Battery, DCMachine, thermal blocks, sampled control and events; add explicit loss/current coupling adapters. Battery temperature feedback is not built into the present fixed-resistance model | SOC charge balance, electrical/mechanical/thermal energy accounting, cutoff timing |
| 2 — Hydraulics and automation | Cylinder position servo under varying load and pressure relief | Pump, DirectionalValve, Cylinder, ReliefValve and sampled PI; account for the cylinder's existing chamber and mechanical states | Pressure-force relation, chamber flow balance, stroke limits and step-size convergence |
| 3 — Ecology | Predator-prey dynamics with seasonal forcing or harvesting | Example-local two-state Block, nonlinear feedback, scheduled changes, sensitivity and phase portrait | Unforced Lotka-Volterra invariant/equilibrium; nonnegative populations; limiting cases |
| 4 — Operations and logistics | Inventory replenishment with supplier lead time | Clocked stock/order state, scheduled arrivals and demand; begin with deterministic lead times and an explicit pending-order queue | Inventory accounting, exact known arrival schedule, stockout behavior |
| 5 — Space systems | Single-axis reaction-wheel slew and saturation | SpacecraftAttitude, ReactionWheel, controller and external torque; use friction-free single-axis conservation first. Arbitrary three-axis wheel gyroscopic feedback needs model extension because the current spacecraft wheel-momentum bias is constant | Total angular momentum, actuator speed/torque limits, pointing error |
| 6 — Structural dynamics | Building vibration under synthetic ground motion, with a tuned mass damper | ModalBody or a custom Block using the core mass-matrix hook; compare controlled/uncontrolled response | Unforced energy decay, known modal frequencies, timestep convergence |
| 7 — Epidemiology education | SIR compartments with a scheduled change in contact rate | Example-local three-state Block, hybrid schedule and sensitivity; mathematical illustration, not a public-health forecast | S+I+R=N, positivity, infection-free equilibrium and limiting cases |
| 8 — Process control | Binary distillation with interacting composition loops | Existing DistillationColumn, PI, trim and linearization; progress to MIMO design only after a basic model | Steady-state residual, component balances, physical composition bounds |
| 9 — Environmental systems | Reservoir storage with rainfall, discharge and spillway | Custom storage Block, lookup law and scheduled rainfall | Exact water balance, analytic unforced recession and overflow threshold |
| 10 — Power electronics | Switched versus averaged buck converter | Custom inductor/capacitor states, PWM and load steps; state ideal continuous-conduction assumptions | Energy balance, ripple convergence and average voltage versus duty ratio |

For mathematical starting points, the [SciPy Cookbook Lotka-Volterra tutorial](https://scipy-cookbook.readthedocs.io/items/LoktaVolterraTutorial.html) covers equilibria and phase portraits, and [Faris's SIR exposition](https://arxiv.org/abs/2104.12029) explains the compartment model. NASA's [guidance, navigation and control overview](https://www.nasa.gov/smallsat-institute/sst-soa/guidance-navigation-and-control/) provides context for reaction-wheel momentum storage and saturation. These references support the proposed subjects; the khimsim designs and validation plans above are recommendations from the code review.

## Presenting examples as documentation

Provide two ways into the collection: an eight-example learning sequence and a gallery by subject. Every gallery page should show the question being answered, governing equations/assumptions, a small block diagram, installation command, runnable source, result figures, interpretation and the checks establishing correctness. Include runtime and dependency badges as useful metadata.

The complete collection should remain available, but fast core demonstrations should not require the full validation extra. Heavy independent-package comparisons belong in a clearly identified validation category. Run fast examples on pull requests and the full collection in a separately configured job.

The [documentation review](2026-09-07-documentation-review.md) recommends Sphinx + MyST + Sphinx-Gallery for this workflow. This audit added reports and a verification runner; it did not edit the library or example implementations.

