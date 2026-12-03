"""
Arithmetic blocks: the wiring, rather than the physics.

Gains, sums, absolute values, signs and a general function of one input.
None of them has a state; all of them read their input in the present
instant, which has one consequence worth stating up front:

**every block in this module has direct feedthrough, so every one of them
can close an algebraic loop.** A `Sum` and a `Gain` in a ring is the
smallest real loop there is, and blocksim will solve it by Newton rather
than refuse it -- but a loop of feedthrough blocks whose gains multiply
to one has no solution at all, and that is reported rather than
iterated. Putting an `Integrator` or a `StateSpace` with `D = 0` in the
ring is what makes the loop go away.

Smoothness is the other thing to watch. `Sign` is discontinuous at zero
and `Abs` has a corner there; `MathFunction` can be handed something with
a restricted domain. An adaptive integrator does not know any of that: it
will take a trial step to wherever its error estimate suggests, evaluate
your block there, and use whatever comes back. The individual docstrings
say what that costs and what to do instead.
"""

import numpy as np
from .core import Block

__all__ = ["Abs", "Gain", "MathFunction", "Sign", "Sum"]


class Abs(Block):
    """`y = |u|`, element by element.

    Inputs and outputs are the same width, set by `num_inputs`.

    **There is a corner at zero.** The value is continuous but the slope
    jumps from -1 to +1, so a Jacobian taken across it is meaningless and
    an implicit solver near the crossing will keep shortening its step
    looking for an accuracy it cannot get. If the sign change is a real
    event in the model -- a reversal, a contact -- give it an event
    rather than letting the integrator discover it.

    Stateless, with direct feedthrough.
    """

    def __init__(self, num_inputs=1, name=None):
        super().__init__(
            num_inputs=num_inputs,
            num_outputs=num_inputs,
            name=name,
            inputs=[(f"u{i}", None) for i in range(num_inputs)],
            outputs=[(f"y{i}", None) for i in range(num_inputs)],
        )

    def output(self, t, u):
        return np.abs(u)


class Gain(Block):
    """`y = K u`, with the meaning of `K` set by its shape.

    ==========  ====================  ===============================
    `K.ndim`    what it means         ports
    ==========  ====================  ===============================
    0 (scalar)  `y = K u`             1 in, 1 out
    1 (vector)  `y = K * u`, ELEMENT  `len(K)` in, `len(K)` out
                by element
    2 (matrix)  `y = K @ u`           `K.shape[1]` in, `K.shape[0]` out
    ==========  ====================  ===============================

    The middle row is the one that surprises people: a one-dimensional
    `K` is an element-wise scaling of a vector signal, NOT a dot product.
    For an inner product, pass a `(1, n)` matrix.

    Stateless, with direct feedthrough.
    """

    def __init__(self, K=1.0, name=None):
        self.K = np.asarray(K)

        if self.K.ndim == 0:
            # Scalar gain
            num_in = 1
            num_out = 1
        elif self.K.ndim == 1:
            # Element-wise vector gain
            num_in = len(self.K)
            num_out = num_in
        elif self.K.ndim == 2:
            # Matrix gain: y = K @ u
            num_out, num_in = self.K.shape
        else:
            raise ValueError("Gain K must be 0D (scalar), 1D (vector), or 2D (matrix).")

        super().__init__(
            num_inputs=num_in,
            num_outputs=num_out,
            name=name,
            inputs=[(f"u{i}", None) for i in range(num_in)],
            outputs=[(f"y{i}", None) for i in range(num_out)],
        )

    def output(self, t, u):
        if self.K.ndim == 2:
            return self.K @ u
        return self.K * u


class MathFunction(Block):
    """`y = f(u)`, element by element, for a named or supplied `f`.

    Named: `square`, `sqrt`, `exp`, `log`, `sin`, `cos`, `reciprocal`.
    Anything else callable is accepted as-is and applied to the whole
    input array, so it must be vectorised.

    **The restricted domains are a trap, and it is the integrator that
    springs it.** `sqrt` and `log` of a negative number are NaN, and
    `reciprocal` of zero is an infinity; an adaptive solver does not
    consult your model before choosing a trial step, so a signal that
    only *approaches* zero in the true solution can still be evaluated
    below it, and one NaN ends the run with no useful message. Where the
    argument can get near a boundary, guard it -- clamp inside a custom
    callable, or reformulate. `blocksim.hydraulics.orifice_flow` is the
    same problem solved properly: it is a square root regularised so that
    it stays finite and differentiable through zero.

    `exp` has the mirror-image problem: a trial step into a large
    argument overflows to infinity long before the true solution would.

    Stateless, with direct feedthrough. `f` must be something sympy can
    write down for the block to take part in `System.fuse()`.
    """

    def __init__(self, func="square", num_inputs=1, name=None):
        self.func_name = (
            func if isinstance(func, str) else getattr(func, "__name__", "custom")
        )
        if isinstance(func, str):
            if func == "square":
                self.func = np.square
            elif func == "sqrt":
                self.func = np.sqrt
            elif func == "exp":
                self.func = np.exp
            elif func == "log":
                self.func = np.log
            elif func == "sin":
                self.func = np.sin
            elif func == "cos":
                self.func = np.cos
            elif func == "reciprocal":
                self.func = lambda x: 1.0 / x
            else:
                raise ValueError(f"Unknown function name: {func}")
        else:
            self.func = func

        super().__init__(
            num_inputs=num_inputs,
            num_outputs=num_inputs,
            name=name,
            inputs=[(f"u{i}", None) for i in range(num_inputs)],
            outputs=[(f"y{i}", None) for i in range(num_inputs)],
        )

    def output(self, t, u):
        return self.func(u)


class Sign(Block):
    """`y = sign(u)`, element by element.

    Three-valued, not two: `numpy` returns exactly `0` at `u == 0`, so a
    friction model written naively on this block has no force at rest
    rather than a static one.

    **This is a discontinuity, and the sharpest one in the library.** An
    adaptive solver crossing it will take a step, see the error estimate
    explode, halve the step, and repeat -- the run does not fail, it
    quietly costs a hundred times what it should. Two better options:

    * an event on the sign change, so the solver lands exactly on it and
      restarts cleanly; or
    * a smoothed replacement, `tanh(u / eps)`, which is a `MathFunction`
      with a custom callable. The library ships no smoothed sign, so
      that one is yours to write.

    `blocksim.discontinuities.CoulombAndViscousFriction` is the worked
    example of the first: it keeps the exact `sign(u)` and registers a
    zero-crossing event, with a Schmitt trigger on the event value so
    that restarting at the root does not immediately re-trigger it.
    Anything that has to cross zero repeatedly wants that treatment, and
    its docstring explains why the obvious `event = u[0]` does not work.

    Stateless, with direct feedthrough.
    """

    def __init__(self, num_inputs=1, name=None):
        super().__init__(
            num_inputs=num_inputs,
            num_outputs=num_inputs,
            name=name,
            inputs=[(f"u{i}", None) for i in range(num_inputs)],
            outputs=[(f"y{i}", None) for i in range(num_inputs)],
        )

    def output(self, t, u):
        return np.sign(u)


class Sum(Block):
    """A weighted sum of several signals, one sign per input.

    `signs` is a string or sequence like `"+-"` or `("+", "+", "-")`, and
    its length sets how many signals are summed. `width` makes each of
    those signals a vector: with `signs="+-"` and `width=3` the block has
    six input ports and three output ports.

    The port layout is signal-major -- all of signal 0, then all of
    signal 1 -- so with `width=3` ports 0..2 are the first input and
    ports 3..5 the second. Wiring them the other way round produces a
    diagram that runs and is wrong, which is what `PortBundle` slicing
    (`a[0:3] >> total[0:3]`) exists to prevent.

    An unrecognised sign raises when the block is first EVALUATED rather
    than when it is built, so a typo surfaces at the start of the run
    instead of at construction.

    Stateless, with direct feedthrough. A `Sum` and a `Gain` wired in a
    ring is the canonical algebraic loop.
    """

    def __init__(self, signs=("+", "+"), width=1, name=None):
        self.signs = list(signs)
        self.width = width
        num_in = len(self.signs) * width
        super().__init__(
            num_inputs=num_in,
            num_outputs=width,
            name=name,
            inputs=[(f"u{i}", None) for i in range(num_in)],
            outputs=[(f"y{i}", None) for i in range(width)],
        )

    def output(self, t, u):
        val = np.zeros(self.width)
        for i, sign in enumerate(self.signs):
            segment = u[i * self.width : (i + 1) * self.width]
            if sign == "+":
                val += segment
            elif sign == "-":
                val -= segment
            else:
                raise ValueError(f"Invalid sign: {sign}")
        return val
