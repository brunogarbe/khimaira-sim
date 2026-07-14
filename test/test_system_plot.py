"""Plotting straight from a System after a run: sys.plot(), sys[key].plot()."""
import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from khimsim import System, Simulator, Sine, Integrator, Constant, Gain


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def _run():
    sys = System()
    src = sys.add(Sine(amplitude=1.0, frequency=1.0, name="src"))
    integ = sys.add(Integrator(name="i"))
    sys.connect(src, 0, integ, 0)
    res = Simulator(sys).run(0.0, 2.0, dt_max=0.05)
    return sys, src, integ, res


# ==============================================================================
# System.plot
# ==============================================================================
def test_system_plot_all_channels():
    sys, src, integ, res = _run()
    ax = sys.plot()
    assert len(ax.get_lines()) == len(res.labels)     # every recorded signal


def test_system_plot_selected():
    sys, src, integ, res = _run()
    ax = sys.plot(integ)
    assert len(ax.get_lines()) == 1
    assert ax.get_lines()[0].get_label() == "i.y0"


def test_system_plot_shares_axes():
    sys, src, integ, res = _run()
    ax = sys.plot(integ)
    ax2 = sys.plot("src", ax=ax)                       # add to the same axes
    assert ax2 is ax and len(ax.get_lines()) == 2


def test_system_result_property():
    sys, src, integ, res = _run()
    assert sys.result is res
    assert sys.last_result is res


def test_system_plot_before_run_raises():
    sys = System()
    sys.add(Constant(1.0, name="c"))
    with pytest.raises(RuntimeError, match="no results yet"):
        sys.plot()
    with pytest.raises(RuntimeError):
        sys[0]


# ==============================================================================
# sys[key] -> signal handle
# ==============================================================================
def test_getitem_int_handle():
    sys, src, integ, res = _run()
    h = sys[1]                                         # integrator channel
    assert np.array_equal(h.data, res[1])
    assert h.t is res.t
    ax = h.plot()
    assert len(ax.get_lines()) == 1


def test_getitem_name_and_block():
    sys, src, integ, res = _run()
    assert np.array_equal(sys["i"].data, res[integ])
    assert np.array_equal(sys[integ].data, res[integ])
    assert np.array_equal(sys[integ[0]].data, res[integ])


def test_getitem_int_out_of_range():
    sys, src, integ, res = _run()
    with pytest.raises(IndexError):
        sys[99]


def test_signal_handle_array_protocol():
    sys, src, integ, res = _run()
    arr = np.asarray(sys[1])                           # __array__
    assert np.array_equal(arr, res[1])
    assert np.max(np.abs(arr - (1 - np.cos(res.t)))) < 1e-6


def test_result_int_indexing():
    sys, src, integ, res = _run()
    assert np.array_equal(res[0], res.y[0])
    assert np.array_equal(res[1], res.y[1])


# ==============================================================================
# the user's exact idiom: two systems, two figures, one show()
# ==============================================================================
def test_two_systems_two_figures():
    sys1, s1, i1, r1 = _run()
    sys2 = System()
    c = sys2.add(Constant(2.0, name="c"))
    g = sys2.add(Gain(3.0, name="g"))
    sys2.connect(c, 0, g, 0)
    Simulator(sys2).run(0.0, 1.0, dt_max=0.1)

    n_before = len(plt.get_fignums())
    sys1.plot()          # figure A
    sys2[0].plot()       # figure B (channel 0 of sys2)
    # plt.show() would display both; here just confirm two new figures exist
    assert len(plt.get_fignums()) == n_before + 2
