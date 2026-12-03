# The `System` class: data model and processing order

`System` is the compiler and evaluator. It holds the block-diagram topology, turns it into flat arrays plus an evaluation order at `compile()` time, and then exposes exactly the handful of functions the simulator loop calls: `output`, `derivative`, `update_blocks`, and the event list. The central insight is that **these four have *different* ordering requirements**, and `System` deliberately gives each the order it needs — which determines when each value is available.

---

## 1. What `System` stores

After construction and `add`/`connect`, a `System` holds:

- `self.blocks` — registration order of the blocks.
- `self.blocks_spec` — `{block: BlockSpec}` where each `BlockSpec` carries that block's **index lists for contiguous ranges** of the three global vectors: `state_index`, `discrete_index`, `output_index`. These indices are allocated in `add()` as blocks arrive, so block *k*'s outputs occupy a fixed run of columns in the global output vector.
- `self.connections` — flat list of `Connection(output_block, output_index, input_block, input_index)`.

Three global vectors are implied by those indices:

| Vector | Length | Who owns a slice |
|---|---|---|
| **state `x`** | `total_num_states` | continuous blocks (`has_states`) |
| **output `out`** | `total_num_outputs` | every block with outputs |
| discrete | `total_num_discrete` | clocked blocks (bookkeeping) |

`compile()` produces four more structures — this is where the ordering lives:

- `self._data_of` — `{block: BlockData}`; `BlockData` adds `input_index`, the list mapping each *input* port to the **global output index feeding it** (`None` = unconnected → reads 0.0). This is the resolved wiring.
- `self.eval_plan` — the **output-pass order**: a list whose entries are either a `BlockData` (evaluate this block) or an `AlgebraicGroup` (solve this loop as a unit).
- `self.block_order` — a flat topological list of `BlockData`, used by the derivative pass.
- `self.events_spec` — `[(block, BlockData, adapted EventHandler), …]`, one per registered event.

---

## 2. `compile()`: building the order ([core.py](https://github.com/brunogarbe/python-blocksim/blob/main/src/blocksim/core.py))

Four steps after the deferred-wiring resolution:

**Step 1 — the feedthrough dependency graph.**
```python
for conn in self.connections:
        if conn.input_block.has_direct_feedthrough:
                self.graph.add_edge(conn.output_block, conn.input_block)
```
An edge `A → B` is added **only if B's output algebraically depends on its current input** (`has_direct_feedthrough`, derived from whether `output()` declares `u`). This is the single most important line in the class. An integrator's output is just its state — it ignores `u` — so *no edge is drawn into it*. That means **a feedback loop that passes through any integrator/hold/delay creates no cycle in this graph**, which is exactly why feedback is legal without special handling.

**Step 2 — resolve input indices.** For each block, walk the connections and fill `input_index[port] = global output index feeding it`. Stored in `BlockData` and cached in `self._data_of`.

**Step 3 — condense strongly-connected components.**
```python
condensation = nx.condensation(self.graph)
for node in nx.topological_sort(condensation):
```
Any cycle that survived Step 1 is a cycle of *pure feedthrough blocks* — a genuine **algebraic loop** (e.g. `y = G·(c − y)`). `networkx.condensation` collapses each SCC to a node, then topological-sorts the resulting DAG (a condensation is always acyclic, so this always succeeds). Each entry becomes:
- a **singleton with no self-loop** → a plain `BlockData` in `eval_plan`;
- **anything else** (a real cycle, or a lone block feeding itself) → an `AlgebraicGroup` in `eval_plan`, to be root-found at runtime.

The topological order guarantees: **when a block is evaluated, every feedthrough input it needs has already been computed upstream.**

**Step 4 — collect events** into `events_spec`, each tagged with its block's `BlockData` so its condition can gather the right `u`.

---

## 3. The four passes and their ordering

The two helpers everything is built on:

- `_local_input(data, out)` — gather a block's `u` by reading `out[input_index]` (unconnected → 0.0).
- `_compute_outputs(t, x)` — **one full output pass**, described next.

### Output pass — `_compute_outputs` ([core.py](https://github.com/brunogarbe/python-blocksim/blob/main/src/blocksim/core.py)) — order: **topological (`eval_plan`)**

```python
out = np.zeros(self.total_num_outputs)
for step in self.eval_plan:
        if isinstance(step, AlgebraicGroup):
                self._solve_group(step, t, x, out)          # root-find the loop
        else:
                if data.model.has_outputs:
                        u = self._local_input(data, out)     # inputs already filled upstream
                        xb = x[data.state_index] if has_states else None
                        out[data.output_index] = data.model.evaluate_output(t, xb, None, u)
                        self._apply_override(data, out)      # trim/linearize hook
```
Order **must** be topological: a block's `u` is read from `out`, so its feedthrough sources must run first. `evaluate_output` is the signature-adapter — a block's `output()` may declare any subset of `(t, x, xd, u)` and the adapter forwards only what it asked for. An `AlgebraicGroup` is handled by `_solve_group`: it treats the loop's outputs as unknowns `y`, hands `residual(y) = eval(y) − y` to the pluggable `algebraic_solver` (fsolve/Newton), warm-started from the previous solve (`group.last_y`), and leaves `out` at the converged values.

### Derivative pass — `derivative` ([core.py](https://github.com/brunogarbe/python-blocksim/blob/main/src/blocksim/core.py)) — order: **outputs first (complete), then states in any order**

```python
out = self._compute_outputs(t, x)          # (A) finish ALL outputs first
dx = np.zeros(self.total_num_states)
for data in self.block_order:              # (B) then every stateful block
        if data.model.has_states:
                u = self._local_input(data, out)
                dx[data.state_index] = data.model.evaluate_derivative(t, x[data.state_index], None, u)
```
This is the subtle ordering point, flagged in the code's own `# FIX` comment. The topological order only guarantees the *output* pass. A block's `derivative()` may legally read `u` from a **non-feedthrough** upstream block (which `eval_plan` does *not* order relative to it). So the derivative pass runs against a **fully completed** output vector — phase (A) finishes *all* outputs, then phase (B) reads them. Within (B) the order is irrelevant because every derivative reads only from the frozen `out` and from its own state slice; nothing in (B) writes to `out`.

This is what `solve_ivp`/`ClaudeSolver` calls as `fun(t, x)` at every trial step.

### Update pass — `update_blocks(blks, t, x)` ([core.py](https://github.com/brunogarbe/python-blocksim/blob/main/src/blocksim/core.py)) — order: **one output pass, then the given batch**

```python
out = self._compute_outputs(t, x)          # snapshot outputs BEFORE any update
for blk in blks:
        data = self._data_of.get(blk)
        u = self._local_input(data, out)
        blk.evaluate_update(t, x, None, u)   # mutates the block's held state
```
Called by the simulator only at clock ticks, and only with the blocks bound to the firing clock. Two ordering guarantees matter here:
1. **Outputs are snapshotted first**, so every block in the batch samples the *pre-update* signal values — simultaneous sampling. If two ZOHs on the same clock feed each other, both see last instant's values, not a half-updated mix.
2. `update()` mutates the block's *own* internal state (e.g. `y_hold`), not the global `x` — so intra-batch order among the updated blocks doesn't change results.

### Event pass — `get_events_list` ([core.py](https://github.com/brunogarbe/python-blocksim/blob/main/src/blocksim/core.py)) — order: **independent; one output pass per evaluation**

Each event becomes a standalone `g(t, X)` that internally does its own `_compute_outputs`, gathers its block's `u`, and calls the condition — carrying `.terminal` and `.direction`. Events aren't "ordered" against each other during integration; the solver evaluates them all and locates the earliest zero-crossing. Ordering among *simultaneous* events is resolved later, in the simulator's post-event sweep (which re-fires every event sitting at zero), not here.

---

## 4. Why the orders differ — the summary

| Pass | Called when | Iteration order | Reads | Writes |
|---|---|---|---|---|
| **output** | every solver step, and before every other pass | **topological** (`eval_plan`) | `x`, upstream `out` | `out` |
| **derivative** | every solver step | outputs **fully** first, then `block_order` (order-free) | frozen `out`, own `x` | `dx` |
| **update** | clock ticks only | output snapshot first, then the clock's batch | frozen `out` | block-internal state |
| **event** | solver root-finding | independent per event | its own fresh `out` | nothing |

The unifying principle: **`_compute_outputs` is the one ordering-sensitive operation** (it needs topological order because outputs feed outputs), and **every other pass simply runs against a completed output vector**, which frees it from ordering constraints. That separation is what lets algebraic loops, feedback through integrators, and non-feedthrough derivative dependencies all coexist correctly.
