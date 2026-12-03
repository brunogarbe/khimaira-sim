# Linearize and validate a model

Linearization describes small perturbations near a chosen operating point.
For a first-order lag with $\tau=0.5$, the state Jacobian has the single
eigenvalue $-1/\tau=-2$.

```{testcode}
import numpy as np
from blocksim import Constant, TransferFunction, System, linearize

system = System()
source = system.add(Constant(0.0, name="input"))
plant = system.add(TransferFunction(num=[1.0], den=[0.5, 1.0], name="plant"))
system.connect(source, 0, plant, 0)
system.compile()
A, B, C, D = linearize(
    system, x0=system.initial(), inputs=[(source, 0)], outputs=[(plant, 0)]
)
np.testing.assert_allclose(np.linalg.eigvals(A), [-2.0], rtol=0, atol=1e-7)
np.testing.assert_allclose(-C @ np.linalg.solve(A, B) + D, [[1.0]], rtol=0, atol=1e-7)
```

The second assertion verifies the DC gain, independent of the internal
state-space coordinates used by the transfer-function realization.

For a nonlinear model, first choose or solve an operating point using
{py:func}`blocksim.analysis.trim`, then call
{py:func}`blocksim.analysis.linearize`. Check the trim residual and compare
small perturbations of the nonlinear model with the linear model. Larger
perturbations can leave the regime where a linear approximation is useful.

For parameter studies, create a fresh System for each evaluation.
{py:func}`blocksim.analysis.sensitivity` uses central differences; its output
depends on perturbation size and interpolation. Repeat with a different step
size before interpreting a small derivative as a physical effect.

See [numerical validation](../theory/validation.md) and the
[analysis examples](../_generated/examples/index.md#analysis).
