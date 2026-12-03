# Start here

blocksim combines continuous dynamics, sampled updates and zero-crossing events.
A **Block** describes a component, a **System** connects components, and a
**Simulator** advances the model and records its outputs.

## Install

Use Python 3.13 or newer in a virtual environment:

```bash
pip install blocksim
```

The core needs NumPy, SciPy and NetworkX. Add capabilities as needed:

| Task | Installation |
|---|---|
| Plot results | `pip install "blocksim[viz]"` |
| Run graphical examples | `pip install "blocksim[examples]"` |
| Symbolic equations and fusion | `pip install "blocksim[symbolic]"` |
| Import FMUs | `pip install "blocksim[fmu]"` |
| DataFrame, Excel and xarray export | `pip install "blocksim[export]"` |
| Optimization and controller design | `pip install "blocksim[design]"` |
| Compare independent modeling packages | `pip install "blocksim[validation]"` |

The example catalog gives each script's extras. For development from a checkout,
use `uv sync --inexact --group docs`; see [building and validation](../development/index.md).

## Your first simulation

Integrate a constant input of 2 from an initial state of 1. The expected output
is $y(t)=1+2t$. The following code is executed by the documentation test builder.

```{testcode}
import numpy as np
from blocksim import Constant, Integrator, System, Simulator

system = System()
source = system.add(Constant(2.0, name="input"))
integrator = system.add(Integrator(initial_value=1.0, name="integral"))
system.connect(source, 0, integrator, 0)

result = Simulator(system).run(0.0, 2.0, dt_max=0.05)
np.testing.assert_allclose(
    result[integrator], 1.0 + 2.0 * result.t, rtol=0, atol=1e-9
)
```

Access time with `result.t` and a signal with `result[block]` or
`result[block[port_index]]`. A multi-output block returns one row per recorded
port. Name blocks so saved results remain understandable.

Each block method receives **local one-dimensional arrays**. Port numbers start
at zero. Unit labels help diagnose mismatches, but the library does not convert
units automatically: use a consistent unit system or an explicit conversion block.

Continue with [the tutorials](../tutorials/index.md), or inspect
{py:class}`blocksim.core.SimulationResult` for recording and export options.
