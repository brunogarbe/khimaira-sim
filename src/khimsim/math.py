import numpy as np
from .core import Block

__all__ = ['Abs', 'Gain', 'MathFunction', 'Sign', 'Sum']

class Abs(Block):
    """
    Element-wise absolute value block.
    y = |u|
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
    """
    Gain block. Multiplies the input by a constant factor.
    y = K * u (for scalar or vector element-wise gain)
    y = K @ u (for matrix gain)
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
    """
    Applies a mathematical function to the input.
    Common functions: 'square', 'sqrt', 'exp', 'log', 'sin', 'cos', 'reciprocal'.
    Also accepts a custom callable.
    """
    def __init__(self, func="square", num_inputs=1, name=None):
        self.func_name = func if isinstance(func, str) else getattr(func, "__name__", "custom")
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
    """
    Element-wise sign block.
    y = sign(u)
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
    """
    Sums inputs according to sign specification.
    signs: string or list/tuple of signs, e.g., '+-' or ('+', '+')
    width: dimension of each signal port (default 1)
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
