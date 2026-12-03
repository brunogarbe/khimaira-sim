# Sensitivities and differentiation

Three different operations are relevant to this library: numerical parameter
sensitivities, symbolic derivatives of a model, and differentiation through a
numerical simulation.

## Finite differences

{py:func}`blocksim.analysis.sensitivity` evaluates fresh Systems at perturbed
parameters. Central differences approximate

```{math}
\frac{\partial y(t,p)}{\partial p}
\approx \frac{y(t,p+h)-y(t,p-h)}{2h}.
```

For sufficiently smooth functions the truncation error decreases with
$h^2$, while subtraction and solver errors eventually dominate as $h$
becomes small. There is no universal best perturbation size. Repeat a
sensitivity calculation with different perturbations and integration
tolerances, especially near events or mode changes.

## Symbolic differentiation

{py:meth}`blocksim.core.System.fuse` can form symbolic expressions for
supported smooth diagrams, allowing symbolic Jacobians of their state
derivatives. Symbolic fidelity to those expressions does not remove numerical
integration error. Unsupported structures are rejected rather than silently
approximated by fusion.

## Automatic differentiation

Automatic differentiation applies the chain rule to executed elementary
operations. It removes finite-difference step selection for a differentiable
computation, but it does not automatically provide the derivative of an
ideal continuous-time hybrid model.

Adaptive step selection, event location, mode changes and resets need explicit
treatment. Differentiating the executed branches of a program is not generally
equivalent to accounting for changes in event times or event order. Nondifferentiable
operations and opaque external components need appropriate derivative rules.

The current simulation sensitivity API uses finite differences. An AD backend
would require a compatible numerical path and validated event sensitivities;
changing array or numeric types alone is insufficient.

See [the analysis tutorial](../tutorials/analysis.md) and
[numerical validation](../theory/validation.md).
