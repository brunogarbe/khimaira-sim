import numpy as np

# scipy.interpolate is imported in the constructor below, so merely
# importing khimsim does not pull it in.
from .core import Block

__all__ = ["LookupTable1D", "LookupTable2D"]


class LookupTable1D(Block):
    """
    1-D lookup table: y = piecewise-linear interpolation of the input over
    (breakpoints, values).

    breakpoints   : strictly increasing 1-D grid of input values
    values        : table output at each breakpoint (same length)
    extrapolation : 'clip'   -- hold the end values outside the grid (default)
                    'linear' -- extend the end segments' slopes
    """

    def __init__(self, breakpoints, values, extrapolation="clip", name=None):
        self.breakpoints = np.asarray(breakpoints, dtype=float).ravel()
        self.values = np.asarray(values, dtype=float).ravel()
        if self.breakpoints.size < 2:
            raise ValueError("LookupTable1D needs at least 2 breakpoints")
        if self.breakpoints.size != self.values.size:
            raise ValueError(
                f"breakpoints ({self.breakpoints.size}) and values "
                f"({self.values.size}) must have the same length"
            )
        if np.any(np.diff(self.breakpoints) <= 0):
            raise ValueError("breakpoints must be strictly increasing")
        if extrapolation not in ("clip", "linear"):
            raise ValueError("extrapolation must be 'clip' or 'linear'")
        self.extrapolation = extrapolation

        super().__init__(
            num_inputs=1,
            num_outputs=1,
            name=name,
            inputs=[("u", None)],
            outputs=[("y", None)],
        )

    def output(self, t, u):
        x = u[0]
        bp, vals = self.breakpoints, self.values
        if self.extrapolation == "linear":
            if x < bp[0]:
                slope = (vals[1] - vals[0]) / (bp[1] - bp[0])
                return np.array([vals[0] + slope * (x - bp[0])], dtype=float)
            if x > bp[-1]:
                slope = (vals[-1] - vals[-2]) / (bp[-1] - bp[-2])
                return np.array([vals[-1] + slope * (x - bp[-1])], dtype=float)
        # inside the grid (and 'clip' outside): np.interp holds end values
        return np.array([np.interp(x, bp, vals)], dtype=float)


class LookupTable2D(Block):
    """
    2-D lookup table: z = bilinear interpolation of (u0, u1) over a
    rectangular grid.

    x_breakpoints : strictly increasing grid for the first input u0
    y_breakpoints : strictly increasing grid for the second input u1
    table         : 2-D array of outputs, shape (len(x), len(y)) --
                    table[i, j] = z at (x_breakpoints[i], y_breakpoints[j])
    extrapolation : 'clip'   -- clamp inputs to the grid edges (default)
                    'linear' -- extend the boundary cells' gradients
    """

    def __init__(
        self, x_breakpoints, y_breakpoints, table, extrapolation="clip", name=None
    ):
        self.x_breakpoints = np.asarray(x_breakpoints, dtype=float).ravel()
        self.y_breakpoints = np.asarray(y_breakpoints, dtype=float).ravel()
        self.table = np.asarray(table, dtype=float)
        if self.x_breakpoints.size < 2 or self.y_breakpoints.size < 2:
            raise ValueError("LookupTable2D needs at least 2 breakpoints per axis")
        if np.any(np.diff(self.x_breakpoints) <= 0) or np.any(
            np.diff(self.y_breakpoints) <= 0
        ):
            raise ValueError("breakpoints must be strictly increasing")
        if self.table.shape != (self.x_breakpoints.size, self.y_breakpoints.size):
            raise ValueError(
                f"table shape {self.table.shape} must be "
                f"(len(x), len(y)) = "
                f"({self.x_breakpoints.size}, {self.y_breakpoints.size})"
            )
        if extrapolation not in ("clip", "linear"):
            raise ValueError("extrapolation must be 'clip' or 'linear'")
        self.extrapolation = extrapolation

        # fill_value=None -> linear extrapolation outside the grid; the
        # 'clip' mode clamps the inputs before evaluating instead
        from scipy.interpolate import RegularGridInterpolator

        self._interp = RegularGridInterpolator(
            (self.x_breakpoints, self.y_breakpoints),
            self.table,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )

        super().__init__(
            num_inputs=2,
            num_outputs=1,
            name=name,
            inputs=[("u0", None), ("u1", None)],
            outputs=[("y", None)],
        )

    def output(self, t, u):
        x, y = u[0], u[1]
        if self.extrapolation == "clip":
            x = np.clip(x, self.x_breakpoints[0], self.x_breakpoints[-1])
            y = np.clip(y, self.y_breakpoints[0], self.y_breakpoints[-1])
        return np.array([self._interp((x, y))], dtype=float).ravel()
