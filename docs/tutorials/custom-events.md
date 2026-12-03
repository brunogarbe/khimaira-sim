# Write a Block and locate an event

This example cools a normalized temperature at a constant rate, then changes to
a stopped mode at a threshold. Its exact event time is 1.5 s, which lets us test
event location directly.

```{testcode}
import numpy as np
from blocksim import Block, System, Simulator

class CoolingWithCutoff(Block):
    def __init__(self):
        super().__init__(num_states=1, num_outputs=1, name="cooling")
        self.x0 = np.array([2.0])
        self.stopped = False
        self.add_event(self.threshold, self.stop, direction=-1, name="cutoff")

    def initialize(self):
        super().initialize()
        self.stopped = False

    def derivative(self, x):
        return np.array([0.0 if self.stopped else -1.0])

    def output(self, x):
        return x

    def threshold(self, x):
        return 1.0 if self.stopped else x[0] - 0.5

    def stop(self, x):
        self.stopped = True
        return np.array([0.5])

system = System()
cooling = system.add(CoolingWithCutoff())
result = Simulator(system).run(0.0, 3.0, dt_max=0.05)
times = [t for t, block_name, event_name in result.events if event_name == "cutoff"]
assert len(times) == 1
np.testing.assert_allclose(times, [1.5], rtol=0, atol=1e-8)
np.testing.assert_allclose(result[cooling][-1], 0.5, rtol=0, atol=1e-10)
```

Block overrides declare only the arguments they use: `t`, `x`, `xd` and
`u`. Continuous state `x` is local to the block. Return derivatives rather
than modifying the state in place. Return a replacement local state from an
event handler when a reset is required.

The stopped mode disables the guard after the first event. A guard permanently
equal to zero can otherwise cause repeated events without advancing time.
Reset the mode in `initialize()` so the model can be run again.

For a custom sampled block, store its held value on the block, reset it in
`initialize()`, and bind the block to its clock with `clock.bind(self)`.
The engine currently discards the return value of `update()`; do not expect
a returned array to become global discrete state.

See {py:class}`blocksim.core.Block`, {py:class}`blocksim.core.EventHandler`,
and [event and reset semantics](../theory/hybrid.md).
