# Interpreting domain models

Each domain module documents its modeling scope. Select the level of detail
using the phenomenon and time scales you need to resolve.

| Subject | Key assumptions to check | API and examples |
|---|---|---|
| Thermal | Lumped temperature, constant properties, correlation regime, absolute temperature for radiation | {py:mod}`blocksim.thermal`; [thermal examples](../_generated/examples/index.md#thermal) |
| Process | Perfect mixing, concentration units, reaction law and heat balance | {py:mod}`blocksim.process`; [process examples](../_generated/examples/index.md#process) |
| Structural | Linear deformation, mode truncation, damping and forcing bandwidth | {py:mod}`blocksim.structural`; [structural examples](../_generated/examples/index.md#structural) |
| Spaceflight | Central-body/perturbation model, frame convention and momentum accounting | {py:mod}`blocksim.astro`; [orbital examples](../_generated/examples/index.md#astro) |
| Electrical machines | Averaged versus switched representation, saturation and per-unit bases | {py:mod}`blocksim.electrical`; [electrical examples](../_generated/examples/index.md#electrical) |
| Aircraft | Aerodynamic deck validity, reference frames and trim condition | {py:mod}`blocksim.aerospace`; [aircraft examples](../_generated/examples/index.md#aircraft) |

These are entry points, not universal validity limits. For example,
{py:class}`blocksim.process.Reactor` uses concentration in kmol/m³ and reaction
heat in J/kmol. Importing a J/mol value without conversion changes the heat
release by a factor of 1000.

When adding a model, document its equations, variables and units, assumptions,
valid regimes and omitted effects. Link the implementation to a runnable
example that checks a conservation law, analytic limit or independent reference.
Comparisons with another library need matching model assumptions before
numerical differences can be interpreted as errors.
