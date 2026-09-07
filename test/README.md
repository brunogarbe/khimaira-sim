# Test layout

Grouped by what a failure would tell you, not by which file the code lives in.

| Directory | What breaks if it fails |
|---|---|
| `core/` | The engine. `compile()` and its derivations (evaluation order, algebraic loops, Jacobian sparsity, mass matrices), the solvers and stiffness probe, the scheduler and events, linear analysis and `fuse()`, the export surface, and the shared foundations every domain builds on (`atmosphere`, `rotation`, `table`). |
| `blocks/` | The general-purpose block libraries — `continuous/`, `math/`, `sources/`, plus the cross-cutting `test_standard_blocks.py`. |
| `domain/` | One physical-domain library each: power, propulsion, hydraulics, thermal, structural, electrical, astro, vehicle, and the aircraft models. |
| `simulator/` | The two alternate simulators (`gemini`, `simulator_claude`) integrated against the same compiled `System` as `core`'s. A disagreement here means one integrator is wrong; agreement on a wrong answer would be a `core` defect instead. |
| `fmu/` | The FMU bridge, with its `.fmu` fixtures in `fmus/`. |

## Running

```bash
uv run pytest
```

`testpaths` is set in `pyproject.toml`, so a bare `pytest` from anywhere in
the repository picks up the whole suite. A single group:

```bash
uv run pytest test/domain
```

## Conventions

There are no `__init__.py` files and no `conftest.py`. Test modules are
independent — nothing imports from another test — and only
`test/fmu/test_fmu.py` reads a fixture relative to its own location.
`--import-mode=importlib` (set in `pyproject.toml`) is what lets that stay
true across directories.

The suite depends only on the `dev` group, and `uv sync` gets it: nothing
here needs the `validation` extra. Two libraries are reached for with
`pytest.importorskip` -- `sympy` for the fusion and symbolic tests, and a
live `jsbsim` for the aerodynamic-deck comparison -- and both are in `dev`
precisely so those tests run rather than skip.

Comparisons against somebody else's solver -- `andes` for the machine
models, `cantera` for combustion, `fluids` and `ht` for the correlations --
live in `examples/`, not here. That is deliberate: they need the heavy
`validation` extra, and an example that prints a measured discrepancy is
more useful than a test that asserts one.
