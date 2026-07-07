"""Tests for lookup tables, feedback(), SubSystem, '>>' wiring,
auto-discovery, expression wiring and SimulationResult."""
import numpy as np
import pytest

from khimsim import (
    System, SubSystem, Simulator, SimulationResult, PortRef,
    Constant, Sine, Sum, Gain, Integrator, TransferFunction,
    LookupTable1D, LookupTable2D, WiringError,
)


# ==============================================================================
# Lookup tables
# ==============================================================================
def test_lookup_1d_interp_and_clip():
    lut = LookupTable1D([0.0, 1.0, 2.0], [0.0, 10.0, 15.0])
    assert np.allclose(lut.output(0, np.array([0.5])), [5.0])
    assert np.allclose(lut.output(0, np.array([1.5])), [12.5])
    assert np.allclose(lut.output(0, np.array([1.0])), [10.0])   # exact node
    assert np.allclose(lut.output(0, np.array([9.0])), [15.0])   # clip high
    assert np.allclose(lut.output(0, np.array([-3.0])), [0.0])   # clip low


def test_lookup_1d_linear_extrapolation():
    lut = LookupTable1D([0.0, 1.0, 2.0], [0.0, 10.0, 15.0],
                        extrapolation="linear")
    assert np.allclose(lut.output(0, np.array([3.0])), [20.0])   # slope 5
    assert np.allclose(lut.output(0, np.array([-1.0])), [-10.0]) # slope 10


def test_lookup_1d_validation():
    with pytest.raises(ValueError):
        LookupTable1D([0.0, 0.0, 1.0], [1, 2, 3])       # not increasing
    with pytest.raises(ValueError):
        LookupTable1D([0.0, 1.0], [1, 2, 3])            # length mismatch


def test_lookup_2d_bilinear():
    # z = 2x + y is exactly reproduced by bilinear interpolation
    x, y = [0.0, 1.0, 2.0], [0.0, 1.0]
    table = [[2 * xi + yj for yj in y] for xi in x]
    lut = LookupTable2D(x, y, table)
    assert np.allclose(lut.output(0, np.array([0.5, 0.5])), [1.5])
    assert np.allclose(lut.output(0, np.array([1.7, 0.3])), [3.7])
    assert np.allclose(lut.output(0, np.array([5.0, 0.0])), [4.0])   # clip x->2
    lin = LookupTable2D(x, y, table, extrapolation="linear")
    assert np.allclose(lin.output(0, np.array([5.0, 0.0])), [10.0])  # extrapolate


def test_lookup_in_simulation():
    sys = System()
    src = sys.add(Constant(0.5, name="src"))
    lut = sys.add(LookupTable1D([0.0, 1.0], [0.0, 10.0], name="lut"))
    sys.connect(src, 0, lut, 0)
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[lut], 5.0)


# ==============================================================================
# System.feedback (auto-created summing junction)
# ==============================================================================
def test_feedback_unity():
    # unity negative feedback around an integrator: dy/dt = r - y
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = Integrator(name="plant")
    loop = sys.feedback(plant)                     # junction auto-created
    ref[0] >> loop.input
    res = Simulator(sys).run(0.0, 6.0, dt_max=0.01)
    assert np.max(np.abs(res[plant] - (1 - np.exp(-res.t)))) < 1e-6
    assert isinstance(loop.junction, Sum)
    assert loop.junction in sys.blocks
    assert np.array_equal(res[loop.output], res[plant])


def test_feedback_with_backward_block():
    # T(s) = K/(tau s + 1 + K H): first-order with gain K/(1+KH), pole (1+KH)/tau
    K, tau, H = 2.0, 0.5, 3.0
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = TransferFunction([K], [tau, 1.0], name="plant")
    sensor = Gain(H, name="sensor")
    loop = sys.feedback(plant, sensor)
    ref[0] >> loop.input
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.002)
    y_exact = (K / (1 + K * H)) * (1 - np.exp(-res.t * (1 + K * H) / tau))
    assert np.max(np.abs(res[plant] - y_exact)) < 1e-6


def test_feedback_positive_sign():
    # positive feedback: dy/dt = r + y  =>  y = e^t - 1
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = Integrator(name="plant")
    loop = sys.feedback(plant, sign=+1)
    ref[0] >> loop.input
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.01)
    assert np.max(np.abs(res[plant] - (np.exp(res.t) - 1))) < 1e-5


def test_feedback_in_subsystem():
    class ClosedLoop(SubSystem):
        def __init__(self, name=None):
            super().__init__(num_inputs=1, num_outputs=1, name=name)
            plant = Integrator()
            loop = self.feedback(plant)            # inner junction
            self.map_input(0, loop.junction, 0)
            self.map_output(0, plant, 0)

    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    cl = sys.add(ClosedLoop(name="cl"))
    sys.connect(ref, 0, cl, 0)
    res = Simulator(sys).run(0.0, 6.0, dt_max=0.01)
    assert np.max(np.abs(res[cl] - (1 - np.exp(-res.t)))) < 1e-6


# ==============================================================================
# Multi-channel connect: lists and slices
# ==============================================================================
def test_connect_with_lists():
    sys = System()
    c = sys.add(Constant([1.0, 2.0, 3.0], name="c"))
    g = sys.add(Gain([1.0, 2.0, 3.0], name="g"))     # element-wise vector gain
    sys.connect(c, [0, 1, 2], g, [0, 1, 2])
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[g][:, 0], [1.0, 4.0, 9.0])


def test_connect_broadcast_scalar_to_list():
    sys = System()
    src = sys.add(Constant(2.0, name="src"))
    add3 = sys.add(Sum(signs="+++", name="add3"))
    sys.connect(src, 0, add3, [0, 1, 2])             # one output fans out
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[add3], 6.0)


def test_connect_list_length_mismatch():
    from khimsim import WiringError as WE
    sys = System()
    c = sys.add(Constant([1.0, 2.0, 3.0], name="c"))
    g = sys.add(Gain([1.0, 1.0, 1.0], name="g"))
    with pytest.raises(WE):
        sys.connect(c, [0, 1], g, [0, 1, 2])


def test_slice_wiring():
    sys = System()
    c = sys.add(Constant([1.0, 2.0, 3.0], name="c"))
    g = sys.add(Gain([10.0, 10.0, 10.0], name="g"))
    c[0:3] >> g[0:3]                                  # pairwise slice wiring
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[g][:, 0], [10.0, 20.0, 30.0])


def test_slice_broadcast_source():
    sys = System()
    src = sys.add(Constant(2.0, name="src"))
    add3 = sys.add(Sum(signs="+++", name="add3"))
    src[0] >> add3[0:3]                               # fan one source out
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[add3], 6.0)


def test_slice_length_mismatch():
    from khimsim import WiringError as WE
    c = Constant([1.0, 2.0, 3.0])
    g = Gain([1.0, 1.0, 1.0])
    with pytest.raises(WE):
        c[0:2] >> g[0:3]


def test_list_indexing_returns_bundle():
    sys = System()
    c = sys.add(Constant([1.0, 2.0, 3.0], name="c"))
    g = sys.add(Gain([1.0, 1.0, 1.0], name="g"))
    c[[0, 2]] >> g[[2, 0]]                            # arbitrary index lists
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[g][:, 0], [3.0, 0.0, 1.0])


# ==============================================================================
# '>>' wiring: __getitem__, named ports, chaining, expressions
# ==============================================================================
def test_rshift_getitem_closed_loop():
    # P-control of an integrator wired ONLY with '>>'; only ref is added
    # explicitly -- the rest is auto-discovered at compile time.
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    err = Sum(signs="+-", name="err")
    g = Gain(4.0, name="g")
    plant = Integrator(name="plant")
    ref[0] >> err[0]
    plant[0] >> err[1]
    err[0] >> g[0]
    g[0] >> plant[0]
    res = Simulator(sys).run(0.0, 2.0, dt_max=0.01)
    assert all(b in sys.blocks for b in (err, g, plant))     # discovered
    assert np.max(np.abs(res[plant] - (1 - np.exp(-4 * res.t)))) < 1e-6


def test_named_port_wiring():
    sys = System()
    sine = sys.add(Sine(amplitude=1.0, frequency=1.0, name="src"))
    integ = Integrator(name="i")
    sine.y >> integ.u0                     # Sine names its output 'y'
    res = Simulator(sys).run(0.0, 3.0, dt_max=0.01)
    assert np.max(np.abs(res["i"] - (1 - np.cos(res.t)))) < 1e-6


def test_rshift_on_block_defaults_to_port0():
    sys = System()
    sine = sys.add(Sine(amplitude=1.0, frequency=1.0, name="src"))
    integ = Integrator(name="i")
    sine >> integ                          # block >> block == [0] >> [0]
    res = Simulator(sys).run(0.0, 2.0, dt_max=0.01)
    assert np.max(np.abs(res[integ] - (1 - np.cos(res.t)))) < 1e-6


def test_rshift_direction_validation():
    src = Constant(1.0)
    snk = Integrator()
    with pytest.raises(WiringError):
        PortRef(src, out_index=0) >> PortRef(snk, in_index=None)
    with pytest.raises(IndexError):
        src[3]


def test_explicit_connect_still_works_alongside_rshift():
    sys = System()
    a = sys.add(Constant(2.0, name="a"))
    g1 = sys.add(Gain(3.0, name="g1"))
    g2 = Gain(5.0, name="g2")
    sys.connect(a, 0, g1, 0)               # classic API
    g1[0] >> g2[0]                          # new API, mixed freely
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[g2], 30.0)


# ==============================================================================
# Auto-discovery / context manager
# ==============================================================================
def test_context_manager_auto_add():
    with System() as sys:
        c = Constant(2.0, name="c")
        g = Gain(3.0, name="g")
        c[0] >> g[0]
    assert c in sys.blocks and g in sys.blocks
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[g], 6.0)


def test_expression_wiring():
    # 4.0 * (ref - plant) >> plant : auto-instantiates Sum and Gain
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = Integrator(name="plant")
    4.0 * (ref[0] - plant[0]) >> plant[0]
    res = Simulator(sys).run(0.0, 2.0, dt_max=0.01)
    assert np.max(np.abs(res[plant] - (1 - np.exp(-4 * res.t)))) < 1e-6


def test_expression_with_scalar_offset():
    # y = (2 - g)/2 fed to integrator ... simpler: (src + 1.5) * 2 = 7
    sys = System()
    src = sys.add(Constant(2.0, name="src"))
    probe = Gain(1.0, name="probe")
    2.0 * (src[0] + 1.5) >> probe[0]
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res[probe], 7.0)


# ==============================================================================
# SubSystem
# ==============================================================================
class _Stage(SubSystem):
    """gain 2 into a first-order lag (tau = 0.5, unity DC gain)."""
    def __init__(self, name=None):
        super().__init__(num_inputs=1, num_outputs=1, name=name)
        g = self.add(Gain(2.0))
        f = self.add(TransferFunction([1.0], [0.5, 1.0]))
        self.connect(g, 0, f, 0)
        self.map_input(0, g, 0)
        self.map_output(0, f, 0)


def test_subsystem_reuse_two_instances():
    # two independent copies of the same stage in cascade:
    # step through two identical lags, total gain 4:
    #     y(t) = 4 [1 - e^(-t/tau) (1 + t/tau)]     (repeated pole)
    sys = System()
    src = sys.add(Constant(1.0, name="src"))
    s1 = sys.add(_Stage(name="s1"))
    s2 = sys.add(_Stage(name="s2"))
    sys.connect(src, 0, s1, 0)
    sys.connect(s1, 0, s2, 0)
    res = Simulator(sys).run(0.0, 6.0, dt_max=0.01)
    tau = 0.5
    y_exact = 4.0 * (1 - np.exp(-res.t / tau) * (1 + res.t / tau))
    assert np.max(np.abs(res[s2] - y_exact)) < 1e-6      # lookup via the sub
    assert np.max(np.abs(res["s2"] - y_exact)) < 1e-6    # ... or by name
    assert s1 not in sys.blocks                          # flattened away


def test_subsystem_nested():
    class Twice(SubSystem):
        def __init__(self, name=None):
            super().__init__(num_inputs=1, num_outputs=1, name=name)
            inner = self.add(_Stage())
            g = self.add(Gain(0.5))
            self.connect(inner, 0, g, 0)
            self.map_input(0, inner, 0)
            self.map_output(0, g, 0)

    sys = System()
    src = sys.add(Constant(1.0, name="src"))
    tw = sys.add(Twice(name="tw"))
    sys.connect(src, 0, tw, 0)
    res = Simulator(sys).run(0.0, 5.0, dt_max=0.01)
    # 2 * 0.5 = 1: unity DC gain first-order response
    y_exact = 1 - np.exp(-res.t / 0.5)
    assert np.max(np.abs(res[tw] - y_exact)) < 1e-6


def test_subsystem_unmapped_port_raises():
    sub = SubSystem(num_inputs=1, num_outputs=1, name="bad")
    sub.add(Gain(1.0))
    sys = System()
    src = sys.add(Constant(1.0))
    sys.add(sub)
    sys.connect(src, 0, sub, 0)
    with pytest.raises(WiringError):
        sys.compile()


# ==============================================================================
# SimulationResult
# ==============================================================================
def _small_run():
    sys = System()
    sine = sys.add(Sine(amplitude=1.0, frequency=1.0, name="src"))
    integ = sys.add(Integrator(name="i"))
    sys.connect(sine, 0, integ, 0)
    return sys, sine, integ, Simulator(sys).run(0.0, 2.0, dt_max=0.01)


def test_result_tuple_unpacking_backward_compat():
    sys, sine, integ, res = _small_run()
    t, y = res
    assert t is res.t and y is res.y
    assert y.shape == (sys.total_num_outputs, len(t))


def test_result_lookups():
    sys, sine, integ, res = _small_run()
    by_block = res[integ]
    by_port = res[integ[0]]
    by_name = res["i"]
    assert by_block.ndim == 1
    assert np.array_equal(by_block, by_port)
    assert np.array_equal(by_block, by_name)
    assert np.max(np.abs(by_block - (1 - np.cos(res.t)))) < 1e-6
    with pytest.raises(KeyError):
        res["nonexistent"]
    with pytest.raises(TypeError):
        res[1.5]


def test_result_multi_output_block_is_2d():
    from khimsim import SecondOrderIntegrator
    sys = System()
    src = sys.add(Constant(1.0, name="src"))
    soi = sys.add(SecondOrderIntegrator(name="soi"))
    sys.connect(src, 0, soi, 0)
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.01)
    data = res[soi]
    assert data.shape == (2, len(res.t))
    assert np.max(np.abs(data[0] - 0.5 * res.t**2)) < 1e-6   # position
    assert np.max(np.abs(data[1] - res.t)) < 1e-6            # velocity


def test_result_to_pandas():
    pd = pytest.importorskip("pandas")
    sys, sine, integ, res = _small_run()
    df = res.to_pandas()
    assert list(df.columns) == ["src.y", "i.y0"]
    assert df.index.name == "t"
    assert len(df) == len(res.t)
    assert np.max(np.abs(df["i.y0"].to_numpy() - res[integ])) == 0.0


# ==============================================================================
# Selective recording
# ==============================================================================
def test_selective_recording():
    sys = System()
    sine = sys.add(Sine(amplitude=1.0, frequency=1.0, name="src"))
    integ = sys.add(Integrator(name="i"))
    sys.connect(sine, 0, integ, 0)
    sim = Simulator(sys)

    res = sim.run(0.0, 2.0, dt_max=0.01, record=[integ])
    assert res.y.shape[0] == 1                       # only 1 channel stored
    assert res.labels == ["i.y0"]
    assert np.max(np.abs(res[integ] - (1 - np.cos(res.t)))) < 1e-6
    with pytest.raises(KeyError):
        res[sine]                                     # not recorded

    # by port ref and by name string, order preserved
    res2 = sim.run(0.0, 1.0, dt_max=0.01, record=[integ[0], "src"])
    assert res2.labels == ["i.y0", "src.y"]

    # a single (non-list) spec is accepted
    res3 = sim.run(0.0, 1.0, dt_max=0.01, record=integ)
    assert res3.y.shape[0] == 1

    # default records everything, unchanged
    res4 = sim.run(0.0, 1.0, dt_max=0.01)
    assert res4.y.shape[0] == sys.total_num_outputs


def test_selective_recording_nostates():
    sys = System()
    a = sys.add(Constant(2.0, name="a"))
    g = sys.add(Gain(3.0, name="g"))
    sys.connect(a, 0, g, 0)
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1, record=["g"])
    assert res.labels == ["g.y0"]
    assert np.allclose(res[g], 6.0)
    with pytest.raises(KeyError):
        res[a]


# ==============================================================================
# Export formats
# ==============================================================================
def test_result_to_csv(tmp_path):
    sys, sine, integ, res = _small_run()
    path = tmp_path / "out.csv"
    res.to_csv(path)
    with open(path) as fh:
        header = fh.readline().strip()
    assert header == "t,src.y,i.y0"
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    assert data.shape == (len(res.t), 3)
    assert np.allclose(data[:, 0], res.t)
    assert np.allclose(data[:, 2], res[integ])


def test_result_to_dict_and_json(tmp_path):
    import json
    sys, sine, integ, res = _small_run()
    d = res.to_dict()
    assert set(d) == {"t", "signals", "events"}
    assert np.allclose(d["signals"]["i.y0"], res[integ])
    # round-trip through the JSON string
    d2 = json.loads(res.to_json())
    assert np.allclose(d2["t"], res.t)
    # and through a file
    path = tmp_path / "out.json"
    res.to_json(path)
    with open(path) as fh:
        d3 = json.load(fh)
    assert np.allclose(d3["signals"]["src.y"], res[sine])


def test_result_to_xarray():
    xr = pytest.importorskip("xarray")
    sys, sine, integ, res = _small_run()
    ds = res.to_xarray()
    assert "i.y0" in ds and "src.y" in ds
    assert np.allclose(ds["i.y0"].values, res[integ])
    assert np.allclose(ds.coords["t"].values, res.t)


def test_result_to_excel(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    sys, sine, integ, res = _small_run()
    path = tmp_path / "out.xlsx"
    res.to_excel(path)
    assert path.exists() and path.stat().st_size > 0


# ==============================================================================
# Plot helpers
# ==============================================================================
def test_result_plot_matplotlib():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    sys, sine, integ, res = _small_run()
    ax = res.plot()                                   # all channels
    assert len(ax.get_lines()) == len(res.labels)
    ax2 = res.plot(integ)                             # one block
    assert len(ax2.get_lines()) == 1
    assert ax2.get_lines()[0].get_label() == "i.y0"
    ax3 = res.plot("src", integ[0], ax=ax2)           # mixed keys, reuse axes
    assert ax3 is ax2 and len(ax2.get_lines()) == 3


def test_result_plot_plotly():
    pytest.importorskip("plotly")
    sys, sine, integ, res = _small_run()
    fig = res.plot_plotly(integ)
    assert len(fig.data) == 1
    assert fig.data[0].name == "i.y0"
    fig2 = res.plot_plotly()
    assert len(fig2.data) == len(res.labels)


def test_simulator_result_alias():
    from khimsim import SimulationResult, SimulatorResult
    assert SimulatorResult is SimulationResult
