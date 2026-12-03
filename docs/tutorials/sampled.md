# Sampled feedback around a continuous plant

A continuous integrator is controlled using a sampled error held between ticks.
Let the sample period be $T_s$ and proportional gain be $K_p$.

```{testcode}
import numpy as np
from blocksim import Constant, Gain, Integrator, Sum, ZeroOrderHolder, System, Simulator

period, gain = 0.2, 2.0
system = System()
reference = system.add(Constant(1.0, name="reference"))
error = system.add(Sum(signs="+-", name="error"))
hold = system.add(ZeroOrderHolder(period=period, name="hold"))
controller = system.add(Gain(gain, name="controller"))
plant = system.add(Integrator(initial_value=0.0, name="plant"))
system.connect(reference, 0, error, 0)
system.connect(plant, 0, error, 1)
system.connect(error, 0, hold, 0)
system.connect(hold, 0, controller, 0)
system.connect(controller, 0, plant, 0)
result = Simulator(system).run(0.0, 2.0, dt_max=0.01)

k = np.floor(result.t / period + 1e-9).astype(int)
at_tick = 1.0 - (1.0 - gain * period) ** k
expected = at_tick + gain * (1.0 - at_tick) * (result.t - k * period)
np.testing.assert_allclose(result[plant], expected, rtol=0, atol=1e-7)
```

At ticks the error obeys $e_{k+1}=(1-K_pT_s)e_k$. Here the factor is 0.6, so
the sampled error contracts. This stability condition belongs to this particular
integrator/controller model; it is not a universal rule for sampled control.

The hold owns its sampled value. The continuous integrator keeps evolving
between updates. See {py:class}`blocksim.discrete.ZeroOrderHolder`,
[hybrid-system theory](../theory/hybrid.md), and the
[plotted sampled loop](../_generated/gallery/discrete__ex03_sampled_p_control_zoh.rst).
