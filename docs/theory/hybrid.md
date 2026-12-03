# Clocks, events and algebraic loops

A hybrid model combines continuous evolution with discrete changes. At a
scheduled time or detected event, a reset can change state or mode:

```{math}
:label: hybrid-reset
\dot x=f_m(t,x,u), \qquad
h(t,x,u)=0 \;\Longrightarrow\; x^+=R(t,x^-,u),\;m^+=S(m).
```

The mode $m$ may represent heater on/off or contact/free motion. A model must
define the guard, direction and reset consistently.

## Scheduled updates

{py:class}`blocksim.core.Scheduler` yields regions lazily using
{py:meth}`blocksim.core.Scheduler.iter_regions`. Updates occur at region starts,
before integration of the next region. Periodic, listed and dynamic clocks
differ in how the next tick is obtained.

For the sampled integrator in the [tutorial](../tutorials/sampled.md),

```{math}
:label: sampled-error
e_{k+1}=(1-K_pT_s)e_k.
```

Stability of this particular recurrence requires $|1-K_pT_s|<1$. A held input
does not imply that continuous states stop changing between ticks.

## Located events

{py:class}`blocksim.core.EventHandler` supports rising (+1), falling (-1) or
either-direction (0) crossings. With the SciPy backend, root detection uses
sign changes across accepted steps and interpolation for root location.
Tangential contacts or multiple crossings within one step may not be detected.
Choose guards and maximum steps with the physical problem in mind.

Handlers receive the block's local state and may return its replacement.
Disable a guard when its mode is inactive; avoid a condition permanently stuck
at zero. The [custom-block tutorial](../tutorials/custom-events.md) verifies
one known event time and reset. Bouncing/contact models also need a physical
rule for settling or finite-time accumulation of impacts.

## Algebraic constraints

A cycle of direct-feedthrough outputs creates an equation for unknown outputs:

```{math}
:label: algebraic-residual
r(y)=g(y)-y=0.
```

The compiler condenses these dependencies into an
{py:class}`blocksim.core.AlgebraicGroup`. The selected algebraic solver attempts
to satisfy its residual criterion at each evaluation. A numerical solution is
tolerance-dependent; existence, uniqueness and convergence are not guaranteed
by the diagram structure.

Scale residuals according to their units and meaningful magnitudes. Check
{py:class}`blocksim.core.ScaledAlgebraicSolver` for the current implementation
and the [algebraic-loop example](../_generated/examples/core__ex02_algebraic_loop.md)
for a small verified model.
