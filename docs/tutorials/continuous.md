# A continuous first-order model

An RC circuit and a lumped thermal lag can both have the normalized equation
$\tau\dot y+y=u$. We use a transfer function so the same wiring can represent
either interpretation.

```{testcode}
import numpy as np
from blocksim import Step, TransferFunction, System, Simulator

tau, t_step = 0.5, 0.25
system = System()
source = system.add(Step(step_time=t_step, initial_value=0.0, step_value=1.0, name="step"))
plant = system.add(TransferFunction(num=[1.0], den=[tau, 1.0], name="lag"))
system.connect(source, 0, plant, 0)
result = Simulator(system, rtol=1e-9, atol=1e-11).run(0.0, 3.0, dt_max=0.02)

expected = 1.0 - np.exp(-np.maximum(result.t - t_step, 0.0) / tau)
np.testing.assert_allclose(result[plant], expected, rtol=0, atol=2e-8)
```

{py:class}`blocksim.sources.Step` schedules its change with a clock. This places
an integration boundary at the discontinuity. Reducing `dt_max` alone is not a
substitute for declaring known discontinuities.

The analytic solution assumes constant $\tau>0$, zero initial output and an
ideal unit step. See [continuous-system theory](../theory/continuous.md) and
[the plotted example](../_generated/gallery/continuous__ex02_first_order_step.rst).

To couple several components, use multiple blocks and connections. An oscillator
is a useful next model: displacement and velocity introduce two states and an
energy invariant. The
[oscillator example](../_generated/gallery/continuous__ex03_harmonic_oscillator.rst)
checks a complete trajectory.
