# Continuous systems and numerical integration

For continuous state $x$, input $u$ and output $y$, a block contributes

```{math}
:label: continuous-block
\dot{x}=f(t,x,u), \qquad y=g(t,x,u).
```

The System assembles local states into one global vector. Connections determine
inputs from output ports. The integrator advances the assembled derivative;
it does not independently integrate every block.

An RC circuit illustrates the units in {eq}`continuous-block`:

```{math}
:label: rc-balance
C\dot V_C=\frac{V_{in}-V_C}{R}, \qquad \tau=RC.
```

Here $C$ is capacitance in farads, $R$ resistance in ohms, and voltage in volts.
Assumptions are constant positive component values, an ideal source and no
additional parasitics. For zero initial voltage and a unit step at $t_0$,
$V_C=1-\exp(-(t-t_0)/\tau)$ after the step.

The [continuous tutorial](../tutorials/continuous.md) checks that solution with
{py:class}`blocksim.continuous.TransferFunction`. The same normalized equation
can describe a lumped thermal body, but the interpretation of inputs and units
must be changed explicitly.

## Mass matrices and stiffness

A custom block may supply $M\dot x=f$ through
{py:meth}`blocksim.core.Block.mass_matrix`. The current engine solves a
nonsingular local mass matrix to obtain a derivative. It rejects singular
matrices; it is not a general solver for differential-algebraic systems.

Widely separated decaying time scales can make an explicit method inefficient.
Oscillation and discontinuities also require temporal resolution, but are not
by themselves evidence of stiffness. Adaptive tolerances control estimated
local error, not a guaranteed bound on every reported physical quantity.
Use convergence studies and invariants as described in
[validation](validation.md).
