"""
Lookup tables: measured data as a block.

Not every relationship has a formula. A compressor map, an aerodynamic
coefficient, a pump curve, a material property against temperature --
these arrive as numbers from a rig or a wind tunnel, and the model needs
to interpolate them and, more importantly, to differentiate them
sensibly.

`LookupTable1D` and `LookupTable2D` are the general interpolators.
`MapTable` is the specialised one for turbomachinery: it carries the
axis conventions a compressor or turbine map needs, and its docstring is
the place to start for those.

Interpolation method is the choice that matters. Linear interpolation is
robust and has a discontinuous SLOPE at every breakpoint, which an
implicit solver taking a Jacobian will feel; a spline or a monotone
piecewise-cubic (`pchip`) is smooth but can overshoot between points if
the data is noisy. For anything inside a Newton loop -- an engine
balance, say -- smoothness is usually worth more than fidelity to the
last digit of the data, because a derivative that jumps at a breakpoint
will stall the iteration.

Extrapolation is the other one. Off the end of measured data every
method is guessing, and the guesses differ wildly; a table asked for a
point outside its range should say so rather than return a number that
looks like the others.
"""

import numpy as np

# scipy.interpolate is imported in the constructor below, so merely
# importing khimsim does not pull it in.
from .core import Block

__all__ = ["LookupTable1D", "LookupTable2D", "MapTable"]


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


class MapTable(Block):
    """
    N-D lookup with SEVERAL outputs sharing one grid.

    `LookupTable1D` and `LookupTable2D` return one value. Turbomachinery
    performance maps do not: a compressor map reads corrected flow, pressure
    ratio AND efficiency off the same (corrected speed, R-line) point, and a
    turbine map reads corrected flow and efficiency off the same (pressure
    ratio, corrected speed) point. Splitting those into separate tables
    would interpolate the same cell three times and, worse, let the three
    tables drift out of step if one is ever re-gridded.

    breakpoints   : one strictly increasing 1-D grid per input axis --
                    `[speeds, rlines]` for a 2-D map. A bare 1-D array is
                    accepted for a single-axis map.
    values        : the tabulated outputs, as either
                    - a dict {name: array}, which also names the output
                      ports, in insertion order (the usual choice);
                    - a sequence of arrays, one per output; or
                    - one array shaped `grid` (a single output) or
                      `grid + (n_outputs,)`.
                    Every array must have exactly the grid's shape.
    names, units  : output port metadata; `names` overrides the dict keys.
    extrapolation : 'clip'   -- clamp the inputs to the grid (default)
                    'linear' -- let the interpolator run off the grid
                    'error'  -- raise instead. Off-grid lookups usually mean
                    an engine balance has wandered somewhere unphysical, and
                    silently clamping hides that; 'error' is how you find out
                    where. See `evaluate` for a one-off check.
    method        : any `RegularGridInterpolator` method. The default
                    'linear' has a discontinuous derivative at every cell
                    boundary, which is exactly the kind of kink a Newton
                    solver sitting on top of the map struggles with, so
                    'cubic' or 'pchip' is often the better choice for maps
                    that a solver iterates on -- at the cost of needing more
                    breakpoints per axis (4 for cubic) and of overshoot
                    ('pchip' will not overshoot; 'cubic' will).

    The block form takes one input port per axis and one output port per
    tabulated quantity. `evaluate()` gives the same lookup without any
    diagram, which is what a component model wants when it owns a map
    internally and applies its own scaling to the result.
    """

    def __init__(
        self,
        breakpoints,
        values,
        names=None,
        units=None,
        extrapolation="clip",
        method="linear",
        name=None,
    ):
        self.breakpoints = _as_axes(breakpoints)
        grid = tuple(a.size for a in self.breakpoints)

        arrays, dict_names = _as_output_arrays(values, grid)
        for i, a in enumerate(arrays):
            if a.shape != grid:
                label = (dict_names or [f"#{i}"])[i]
                raise ValueError(
                    f"MapTable output {label} has shape {a.shape}, but the "
                    f"breakpoints define a grid of shape {grid}"
                )

        if extrapolation not in ("clip", "linear", "error"):
            raise ValueError("extrapolation must be 'clip', 'linear' or 'error'")
        self.extrapolation = extrapolation
        self.method = method

        names = list(names) if names is not None else dict_names
        if names is None:
            names = [f"y{i}" for i in range(len(arrays))]
        if len(names) != len(arrays):
            raise ValueError(f"{len(names)} name(s) for {len(arrays)} output(s)")
        if units is None:
            units = [None] * len(arrays)
        elif isinstance(units, dict):
            units = [units.get(n) for n in names]
        elif len(units) != len(arrays):
            raise ValueError(f"{len(units)} unit(s) for {len(arrays)} output(s)")
        self.names = names

        # one interpolator over the outputs stacked on a trailing axis, so a
        # lookup costs one weight computation instead of one per output
        from scipy.interpolate import RegularGridInterpolator

        self.table = np.stack(arrays, axis=-1)
        self._interp = RegularGridInterpolator(
            tuple(self.breakpoints),
            self.table,
            method=method,
            bounds_error=False,
            fill_value=None,  # extrapolate; 'clip' clamps the inputs instead
        )

        super().__init__(
            num_inputs=len(self.breakpoints),
            name=name,
            inputs=[(f"u{i}", None) for i in range(len(self.breakpoints))],
            outputs=list(zip(names, units)),
        )

    # -- introspection --------------------------------------------------------
    @property
    def bounds(self):
        """[(lo, hi), ...] per input axis."""
        return [(float(a[0]), float(a[-1])) for a in self.breakpoints]

    def contains(self, point):
        """Is `point` inside the grid? Cheap enough to assert on."""
        point = np.atleast_1d(np.asarray(point, dtype=float)).ravel()
        return bool(np.all([lo <= v <= hi for v, (lo, hi) in zip(point, self.bounds)]))

    # -- lookup ---------------------------------------------------------------
    def evaluate(self, *point):
        """All outputs at one point, as a 1-D array in output-port order.

        Accepts `map.evaluate(nc, rline)` or `map.evaluate([nc, rline])`.
        """
        if len(point) == 1 and not np.isscalar(point[0]):
            point = np.asarray(point[0], dtype=float).ravel()
        else:
            point = np.asarray(point, dtype=float).ravel()
        if point.size != len(self.breakpoints):
            raise ValueError(
                f"{self.name} takes {len(self.breakpoints)} input(s), got {point.size}"
            )

        if self.extrapolation == "clip":
            point = np.array(
                [np.clip(v, lo, hi) for v, (lo, hi) in zip(point, self.bounds)]
            )
        elif self.extrapolation == "error" and not self.contains(point):
            raise ValueError(
                f"{self.name}: {list(point)} is outside the map's range {self.bounds}"
            )
        return np.asarray(self._interp(point[None, :]), dtype=float).ravel()

    def lookup(self, *point):
        """`evaluate` keyed by output name -- for reading, not for hot code."""
        return dict(zip(self.names, self.evaluate(*point)))

    def output(self, t, u):
        return self.evaluate(u)


def _as_axes(breakpoints):
    """Normalise the axis argument to a list of validated 1-D grids."""
    if isinstance(breakpoints, np.ndarray) and breakpoints.ndim == 1:
        axes = [breakpoints.astype(float)]
    elif len(breakpoints) and np.isscalar(breakpoints[0]):
        axes = [np.asarray(breakpoints, dtype=float)]  # a bare 1-D grid
    else:
        axes = [np.asarray(a, dtype=float).ravel() for a in breakpoints]
    if not axes:
        raise ValueError("MapTable needs at least one axis of breakpoints")
    for i, a in enumerate(axes):
        if a.size < 2:
            raise ValueError(f"axis {i} needs at least 2 breakpoints")
        if np.any(np.diff(a) <= 0):
            raise ValueError(f"axis {i} breakpoints must be strictly increasing")
    return axes


def _as_output_arrays(values, grid):
    """Split the `values` argument into (arrays, names or None)."""
    if isinstance(values, dict):
        if not values:
            raise ValueError("MapTable needs at least one output")
        return [np.asarray(v, dtype=float) for v in values.values()], list(values)
    if isinstance(values, (list, tuple)):
        if not values:
            raise ValueError("MapTable needs at least one output")
        return [np.asarray(v, dtype=float) for v in values], None

    a = np.asarray(values, dtype=float)
    if a.shape == grid:
        return [a], None
    if a.ndim == len(grid) + 1 and a.shape[:-1] == grid:
        # trailing axis indexes the outputs
        return [a[..., i] for i in range(a.shape[-1])], None
    raise ValueError(
        f"MapTable values of shape {a.shape} match neither the grid {grid} "
        f"nor {grid} + (n_outputs,)"
    )
