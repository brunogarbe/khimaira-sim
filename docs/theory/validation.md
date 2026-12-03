# Numerical error and validation

A successful run means the solver and programmed assertions completed. It does
not by itself establish physical accuracy.

## Use an independent check

For simple models, compare with an analytic solution. For larger models, check
conservation, limiting cases, steady-state residuals or an independently
implemented reference with the same assumptions.

For an unforced spring-mass system, for example,

```{math}
:label: oscillator-energy
E=\tfrac12 mv^2+\tfrac12 kx^2, \qquad
\dot E=-cv^2
```

when viscous damping is $c\ge0$. An undamped system conserves energy; a damped
one dissipates it. This check can reveal sign or unit errors even when two
code paths share the same incorrect formula.

See the [oscillator gallery example](../_generated/gallery/continuous__ex03_harmonic_oscillator.rst)
and {py:class}`blocksim.continuous.StateSpace`.

## Repeat at different numerical settings

Tighten tolerances and reduce maximum steps, then compare quantities of
interest on a common time grid. Include event times and reset values separately.
Adaptive solvers need not choose identical grids, and floating-point agreement
need not be bitwise for equivalent models.

For event sequences, compare counts and timestamp arrays directly. Interpolating
a signal whose values equal its own timestamps compares identity functions,
not corresponding event locations.

Require finite reference values before computing maximum errors. A NaN hidden
inside a reduction can otherwise make a claimed comparison pass without
checking anything at that point.

## Separate three claims

- **Implementation verification:** does the code solve the stated equations?
- **Model validation:** do those equations represent the system in the stated regime?
- **Performance measurement:** how much time and memory did a specified run use?

Record units, initial conditions, forcing, tolerances, software versions and
random seeds. Timing assertions belong in a controlled benchmark environment,
not in a portable scientific example.

The [analysis tutorial](../tutorials/analysis.md) demonstrates equilibrium
linearization checks. The [subject catalog](../_generated/examples/index.md)
identifies scripts with assertions and output-only demonstrations.
