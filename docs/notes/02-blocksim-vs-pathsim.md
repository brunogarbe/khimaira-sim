# blocksim vs PathSim — after this round

> Historical design comparison. External-project claims and benchmark conclusions
> are not maintained as compatibility guarantees. Consult the current API and
> reproduce the relevant measurements before making a design decision.

The short version: **the functional gap is essentially closed, and in several areas inverted.** Of the four PathSim advantages I identified in the first comparison (FMU, solver suite, sensitivities/steady-state, packaging), three are now matched or exceeded. What remains is one genuine technical differentiator on their side (true AD) and the entire non-code dimension (packaging, docs, community).

## The scorecard

| Area | blocksim (now) | PathSim | Edge |
|---|---|---|---|
| Steady state / trim | `trim()` with free inputs + output targets, numerical least-squares, **verified residuals that raise on failure**; `steady_state()` | A SteadyState solver type; no packaged trim-with-targets in their docs | **blocksim** |
| Linearization | `linearize()` → (A,B,C,D) with scaled central differences, validated against analytic Jacobians, feeds python-control | Not documented as a packaged feature (achievable via their AD) | **blocksim** |
| Sensitivities | `sensitivity()` — finite differences over factory-built systems, any constructor parameter, verified analytically | **Forward-mode AD through the whole simulation, including events** — exact derivatives, one run | **PathSim** |
| Solvers | 3 backends: scipy (RK45 + BDF/Radau/LSODA via `method=`), scipy-free ClaudeSolver (adaptive DOPRI + fixed-step), Gemini | ~20 native methods incl. implicit ESDIRK/Gear families | PathSim, narrowly |
| Hybrid events | Terminal zero-crossings, direction filters, simultaneous-event sweep, Zeno guard, grid detection in the sampled path | Zero-crossing + scheduled/condition event classes | parity |
| FMU / FMI | CS (2.0/3.0) + ME (2.0) with full event bridge, verified against Reference-FMUs with closed-form physics | CS + ME support | parity |
| Discrete / multi-rate | Exact clock-region scheduler, asynchronous multi-rate first-class | Discrete blocks via events | **blocksim** |
| Algebraic loops | SCC-condensed, solved locally, three pluggable solvers | Global fixed-point iteration + Anderson acceleration | **blocksim** |
| Wiring ergonomics | `>>`, named ports, slices/bundles, wire expressions, auto-discovery, context manager, auto-junction `feedback()` | `Connection` objects | **blocksim** |
| Subsystems | Compile-time flattening — zero runtime overhead | Runtime nesting (hierarchical) | **blocksim** (perf) / PathSim (hot-swap) |
| Results / interop | Selective recording; pandas, CSV, Excel, xarray, JSON; matplotlib + plotly | Scope blocks, matplotlib | **blocksim** |
| Serialization | `to_dict()`/`save_json()` netlist export (no `from_dict` yet) | PathView GUI editor with Python export | split |
| Visualization | Built-in `sys.svg()` diagrams | External PathView app | **blocksim** (in-library) |
| Block library | ~100 blocks incl. aero/chemistry/robotics/comm/radar/DSP domain packs | Strong RF/electronics lean, Kalman, spectrum | breadth ≈ parity, different domains |
| Verification culture | 144 tests + 29 examples, nearly all asserted against closed forms | JOSS peer review, example gallery | different kinds of rigor |
| Packaging | none (no PyPI, docs site, CI) | PyPI, ReadTheDocs, JOSS 2025, ~400 stars | **PathSim, decisively** |

## What this round specifically changed

The analysis module was the last big *workflow* gap. PathSim's pitch included "you can compute sensitivities and steady states"; blocksim now does steady states **more rigorously** (residual solve with checked convergence that refuses to return a silent compromise — their docs don't advertise an equivalent trim-with-targets at all), and does the classical-control bridge (trim → linearize → poles/Bode via python-control) that PathSim never packaged. The performance pass removed the one embarrassing asymptotic (quadratic recording), so a "blocksim is slow at long runs" objection no longer holds for the sampled path.

## What PathSim still genuinely has

1. **True automatic differentiation.** This is the real one. `sensitivity()` covers the practical use cases at 2 runs per parameter, but it's finite differences: ~1e-4-accurate, step-size-sensitive, and gradients don't flow *through* event locations exactly. PathSim's dual-number AD gives machine-precision derivatives in a single run and composes with optimizers cleanly. If you ever want gradient-based controller tuning or calibration at scale, this gap matters; otherwise it doesn't.
2. **Native implicit solvers.** blocksim reaches BDF/Radau only through the scipy backend (works, but untested in your suite — still no stiff example), and `ClaudeSolver` has no implicit method.
3. **Hot-swapping** blocks/solvers mid-run — enabled by their decentralized architecture; blocksim's compiled global state vector trades that away for speed and exactness.
4. **The moat that isn't code**: PyPI install, ReadTheDocs, a JOSS badge, and a community. A newcomer choosing between the two sees that first.

## Bottom line

On engineering substance — engine correctness, hybrid semantics, analysis workflow, interop, ergonomics, verification — blocksim is now the more complete library, and I'd defend that claim point by point with the table above. PathSim retains one hard technical edge (AD) and all of the adoption infrastructure. Which means the highest-leverage next moves haven't changed from my last recommendation, but the order has: **packaging is now unambiguously first** (CI running your 144 tests + 29 examples, docs site from the existing docstrings, PyPI release), because it's the only category where the gap is wide — everything else is either closed or a deliberate architectural trade.

Sources: [PathSim GitHub](https://github.com/pathsim/pathsim), [PathSim docs](https://pathsim.readthedocs.io/en/latest/), [PathSim examples](https://pathsim.readthedocs.io/en/latest/examples.html)
