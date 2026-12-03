"""Tests for MapTable: several outputs off one grid, the four ways of
supplying the values, the three out-of-grid policies, interpolation methods,
and use as a block in a diagram. Sized around what a turbomachinery
performance map actually needs."""

import numpy as np
import pytest

from blocksim import Constant, LookupTable2D, MapTable, Simulator, System

# a compressor-map-shaped grid: (corrected speed, R-line) -> (Wc, PR, eff)
NC = np.array([0.5, 0.7, 0.85, 1.0, 1.1])
RLINE = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
_N, _R = np.meshgrid(NC, RLINE, indexing="ij")
WC = 100.0 * _N + 2.0 * _R
PR = 1.0 + 12.0 * _N - 0.5 * _R
EFF = 0.86 + 0.02 * _N - 0.005 * _R


def compressor_map(**kw):
    return MapTable([NC, RLINE], {"Wc": WC, "PR": PR, "eff": EFF}, name="hpc_map", **kw)


# ==============================================================================
# the point of the class: one grid, several outputs
# ==============================================================================
def test_three_outputs_off_one_grid():
    m = compressor_map()
    assert m.num_inputs == 2
    assert m.num_outputs == 3
    assert [p.name for p in m.outputs] == ["Wc", "PR", "eff"]

    # every output is linear in both axes, so bilinear interpolation is exact
    got = m.evaluate(0.9, 2.5)
    assert got == pytest.approx(
        [100 * 0.9 + 5.0, 1 + 12 * 0.9 - 1.25, 0.86 + 0.018 - 0.0125]
    )


def test_exact_nodes_are_returned_exactly():
    m = compressor_map()
    for i, nc in enumerate(NC):
        for j, r in enumerate(RLINE):
            assert m.evaluate(nc, r) == pytest.approx([WC[i, j], PR[i, j], EFF[i, j]])


def test_lookup_is_keyed_by_name():
    assert compressor_map().lookup(0.85, 3.0) == pytest.approx(
        {"Wc": 91.0, "PR": 9.7, "eff": 0.8620}
    )


def test_evaluate_accepts_a_sequence_or_separate_args():
    m = compressor_map()
    assert m.evaluate(0.9, 2.5) == pytest.approx(m.evaluate([0.9, 2.5]))
    assert m.evaluate(0.9, 2.5) == pytest.approx(m.evaluate(np.array([0.9, 2.5])))


def test_agrees_with_LookupTable2D_on_the_same_data():
    """A MapTable output must be the single-output table, not a new answer."""
    m = compressor_map()
    lut = LookupTable2D(NC, RLINE, WC)
    for point in [(0.6, 1.5), (0.8, 3.3), (1.05, 4.9)]:
        assert m.evaluate(*point)[0] == pytest.approx(lut.output(0, np.array(point))[0])


# ==============================================================================
# the four ways of giving the values
# ==============================================================================
def test_values_as_a_sequence_gets_auto_names():
    m = MapTable([NC, RLINE], [WC, PR])
    assert [p.name for p in m.outputs] == ["y0", "y1"]
    assert m.evaluate(0.9, 2.5).size == 2


def test_values_as_one_array_is_a_single_output():
    m = MapTable([NC, RLINE], WC)
    assert m.num_outputs == 1
    assert m.evaluate(0.9, 2.5)[0] == pytest.approx(95.0)


def test_values_as_a_stacked_array_with_a_trailing_axis():
    m = MapTable([NC, RLINE], np.stack([WC, PR, EFF], axis=-1))
    assert m.num_outputs == 3
    assert m.evaluate(0.9, 2.5) == pytest.approx(compressor_map().evaluate(0.9, 2.5))


def test_explicit_names_override_the_dict_keys():
    m = MapTable([NC, RLINE], {"a": WC, "b": PR}, names=["Wc", "PR"])
    assert [p.name for p in m.outputs] == ["Wc", "PR"]


def test_units_by_dict_or_sequence():
    a = MapTable([NC, RLINE], {"Wc": WC, "PR": PR}, units={"Wc": "kg/s"})
    b = MapTable([NC, RLINE], {"Wc": WC, "PR": PR}, units=["kg/s", None])
    assert [p.unit for p in a.outputs] == ["kg/s", None]
    assert [p.unit for p in b.outputs] == ["kg/s", None]


# ==============================================================================
# dimensionality
# ==============================================================================
def test_one_dimensional_map():
    x = np.array([0.0, 1.0, 2.0])
    m = MapTable(x, {"a": np.array([0.0, 10.0, 20.0]), "b": np.array([1.0, 2.0, 3.0])})
    assert m.num_inputs == 1
    assert m.evaluate(0.5) == pytest.approx([5.0, 1.5])


def test_bare_python_list_is_a_single_axis():
    m = MapTable([0.0, 1.0, 2.0], {"a": [0.0, 10.0, 20.0]})
    assert m.num_inputs == 1
    assert m.evaluate(1.5)[0] == pytest.approx(15.0)


def test_three_dimensional_map():
    ax = [np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])]
    i, j, k = np.meshgrid(*ax, indexing="ij")
    m = MapTable(ax, {"s": i + j + k})
    assert m.num_inputs == 3
    assert m.evaluate(0.5, 0.5, 0.5)[0] == pytest.approx(1.5)


# ==============================================================================
# off the grid: clip, extrapolate, or say so
# ==============================================================================
def test_clip_is_the_default():
    m = compressor_map()
    assert m.evaluate(99.0, 99.0) == pytest.approx(m.evaluate(1.1, 5.0))
    assert m.evaluate(-99.0, -99.0) == pytest.approx(m.evaluate(0.5, 1.0))


def test_linear_extrapolation_runs_off_the_grid():
    m = compressor_map(extrapolation="linear")
    # the data is linear, so extrapolation must continue it exactly
    assert m.evaluate(1.5, 6.0)[0] == pytest.approx(100 * 1.5 + 2 * 6.0)


def test_error_mode_reports_the_point_and_the_range():
    m = compressor_map(extrapolation="error")
    assert m.evaluate(0.9, 2.5)[0] == pytest.approx(95.0)  # inside is fine
    with pytest.raises(ValueError, match="outside the map's range"):
        m.evaluate(1.4, 2.5)


def test_bounds_and_contains():
    m = compressor_map()
    assert m.bounds == [(0.5, 1.1), (1.0, 5.0)]
    assert m.contains([0.9, 2.5])
    assert not m.contains([1.4, 2.5])
    assert m.contains([1.1, 5.0])  # the edge is inside


# ==============================================================================
# interpolation method -- why the option is exposed
# ==============================================================================
def test_pchip_is_smooth_across_a_knot_where_linear_is_not():
    """A Newton solver iterating on a map differentiates it. Piecewise-linear
    interpolation has a different slope either side of every breakpoint;
    pchip does not, which is the whole reason `method` is a parameter."""
    x = np.linspace(0.0, 1.0, 6)
    y = x**2  # curved, so the linear fit kinks at each knot
    knot = x[3]
    h = 1e-6

    def slopes(method):
        m = MapTable(x, {"y": y}, method=method, extrapolation="linear")
        left = (m.evaluate(knot)[0] - m.evaluate(knot - h)[0]) / h
        right = (m.evaluate(knot + h)[0] - m.evaluate(knot)[0]) / h
        return left, right

    lin_l, lin_r = slopes("linear")
    pch_l, pch_r = slopes("pchip")
    assert abs(lin_r - lin_l) > 0.1  # a visible kink
    assert abs(pch_r - pch_l) < 1e-3  # continuous slope
    assert pch_l == pytest.approx(2 * knot, abs=0.05)  # and it is the right one


def test_cubic_reproduces_a_cubic():
    x = np.linspace(0.0, 2.0, 8)
    m = MapTable(x, {"y": x**3}, method="cubic")
    assert m.evaluate(0.83)[0] == pytest.approx(0.83**3, rel=1e-6)


# ==============================================================================
# validation
# ==============================================================================
def test_output_shape_must_match_the_grid():
    with pytest.raises(ValueError, match="breakpoints define a grid of shape"):
        MapTable([NC, RLINE], {"Wc": WC, "bad": np.zeros((2, 2))})


def test_values_shape_matching_neither_form_is_rejected():
    with pytest.raises(ValueError, match="match neither the grid"):
        MapTable([NC, RLINE], np.zeros((3, 3, 3)))


def test_breakpoints_must_be_strictly_increasing():
    with pytest.raises(ValueError, match="strictly increasing"):
        MapTable([np.array([0.0, 0.0, 1.0]), RLINE], np.zeros((3, 5)))


def test_axis_needs_at_least_two_breakpoints():
    with pytest.raises(ValueError, match="at least 2 breakpoints"):
        MapTable([np.array([1.0]), RLINE], np.zeros((1, 5)))


def test_name_count_must_match_output_count():
    with pytest.raises(ValueError, match="name"):
        MapTable([NC, RLINE], [WC, PR], names=["only_one"])


def test_bad_extrapolation_mode_is_rejected():
    with pytest.raises(ValueError, match="extrapolation must be"):
        compressor_map(extrapolation="nearest")


def test_wrong_number_of_inputs_is_rejected():
    with pytest.raises(ValueError, match="takes 2 input"):
        compressor_map().evaluate(0.9)


def test_empty_values_is_rejected():
    with pytest.raises(ValueError, match="at least one output"):
        MapTable([NC, RLINE], {})


# ==============================================================================
# as a block in a diagram
# ==============================================================================
def test_map_in_simulation():
    sys = System()
    nc = sys.add(Constant(0.9, name="nc"))
    rline = sys.add(Constant(2.5, name="rline"))
    m = sys.add(compressor_map())
    sys.connect(nc, 0, m, 0)
    sys.connect(rline, 0, m, 1)

    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    wc, pr, eff = res[m]
    assert np.allclose(wc, 95.0)
    assert np.allclose(pr, 10.55)
    assert np.allclose(eff, 0.8655)
