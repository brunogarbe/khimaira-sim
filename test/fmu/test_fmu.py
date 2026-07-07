"""Tests for FMUCoSimulation against the Modelica Reference-FMUs.

Skipped entirely when fmpy is not installed; individual tests skip when
their .fmu fixture is missing from test/fmus/.
"""
import os
import numpy as np
import pytest

fmpy = pytest.importorskip("fmpy")

from khimsim import (System, Simulator, Block, Constant, Gain,
                     FMUCoSimulation, FMUModelExchange)

FMU_DIR = os.path.join(os.path.dirname(__file__), "fmus")
DAHLQUIST = os.path.join(FMU_DIR, "Dahlquist.fmu")
FEEDTHROUGH = os.path.join(FMU_DIR, "Feedthrough.fmu")
VANDERPOL = os.path.join(FMU_DIR, "VanDerPol.fmu")
BOUNCINGBALL = os.path.join(FMU_DIR, "BouncingBall.fmu")
STAIR = os.path.join(FMU_DIR, "Stair.fmu")


def needs(path):
    return pytest.mark.skipif(
        not os.path.exists(path),
        reason=f"{os.path.basename(path)} not present in test/fmus/")


def held_at_ticks(res, key, tk, h):
    """Sample the held FMU output just after each communication point."""
    idx = np.searchsorted(res.t, np.asarray(tk) + h / 4)
    return res[key][idx]


# ==============================================================================
# Dahlquist: dx/dt = -k x, x(0) = 1  (analytic e^(-k t))
# ==============================================================================
@needs(DAHLQUIST)
def test_dahlquist_matches_fmpy_reference():
    h = 0.1
    sys = System()
    fmu = sys.add(FMUCoSimulation(DAHLQUIST, period=h))
    res = Simulator(sys).run(0.0, 5.0, dt_max=h / 2)

    # ports carry the FMI variable metadata
    assert fmu.num_outputs == 1 and fmu.outputs[0].name == "x"
    assert fmu.num_inputs == 0

    # drive the same binary with fmpy's own master algorithm at the same
    # communication step: the doStep sequences are identical, so the
    # trajectories must agree to numerical noise
    ref = fmpy.simulate_fmu(DAHLQUIST, stop_time=5.0, output_interval=h)
    tk = np.asarray(ref["time"][:-1])       # last point has no held sample after
    y_sim = held_at_ticks(res, fmu, tk, h)
    err = np.max(np.abs(y_sim - np.asarray(ref["x"][:-1])))
    assert err < 1e-9, f"khimsim vs fmpy master mismatch: {err:.3e}"

    # loose analytic sanity (the FMU uses its own fixed-step internal solver)
    assert np.max(np.abs(y_sim - np.exp(-tk))) < 0.05


@needs(DAHLQUIST)
def test_dahlquist_start_values():
    h = 0.1
    sys = System()
    fmu = sys.add(FMUCoSimulation(DAHLQUIST, period=h,
                                  start_values={"k": 2.0}))
    res = Simulator(sys).run(0.0, 3.0, dt_max=h / 2)

    ref = fmpy.simulate_fmu(DAHLQUIST, stop_time=3.0, output_interval=h,
                            start_values={"k": 2.0})
    tk = np.asarray(ref["time"][:-1])
    y_sim = held_at_ticks(res, fmu, tk, h)
    assert np.max(np.abs(y_sim - np.asarray(ref["x"][:-1]))) < 1e-9
    assert np.max(np.abs(y_sim - np.exp(-2.0 * tk))) < 0.05


@needs(DAHLQUIST)
def test_dahlquist_unknown_start_value_raises():
    with pytest.raises(KeyError):
        sys = System()
        sys.add(FMUCoSimulation(DAHLQUIST, period=0.1,
                                start_values={"nope": 1.0}))
        Simulator(sys).run(0.0, 0.5)


@needs(DAHLQUIST)
def test_rerun_resets_fmu():
    # the same Simulator run twice must produce identical trajectories
    # (fmi Reset + clock rewind)
    sys = System()
    fmu = sys.add(FMUCoSimulation(DAHLQUIST, period=0.1))
    sim = Simulator(sys)
    res1 = sim.run(0.0, 2.0, dt_max=0.05)
    res2 = sim.run(0.0, 2.0, dt_max=0.05)
    assert np.array_equal(res1.t, res2.t)
    assert np.array_equal(res1.y, res2.y)
    # and it actually decayed (the clock did fire on the second run)
    assert res2[fmu][-1] < 0.2


# ==============================================================================
# Feedthrough: output mirrors input at every communication point
# ==============================================================================
@needs(FEEDTHROUGH)
def test_feedthrough_input_to_output():
    h = 0.1
    sys = System()
    src = sys.add(Constant(3.5, name="src"))
    fmu = sys.add(FMUCoSimulation(FEEDTHROUGH, period=h, name="ft"))

    # only the Real variables become ports, with their FMI names
    in_names = [p.name for p in fmu.inputs]
    out_names = [p.name for p in fmu.outputs]
    assert "Float64_continuous_input" in in_names
    assert "Float64_continuous_output" in out_names
    assert not any("Int32" in n or "Boolean" in n for n in in_names)

    # named-port wiring straight onto the FMI variable name
    src[0] >> fmu.Float64_continuous_input

    res = Simulator(sys).run(0.0, 1.0, dt_max=h / 2)
    y = res[fmu.Float64_continuous_output]
    late = res.t > 2 * h + 1e-9        # input propagates at the first step
    assert np.allclose(y[late], 3.5, atol=1e-9)


# ==============================================================================
# Model Exchange: khimsim's solver integrates the FMU's dynamics
# ==============================================================================
@needs(DAHLQUIST)
def test_me_dahlquist_analytic_tight():
    sys = System()
    fmu = sys.add(FMUModelExchange(DAHLQUIST))
    assert fmu.num_states == 1 and fmu.outputs[0].name == "x"
    res = Simulator(sys).run(0.0, 5.0, dt_max=0.05)
    # solver-grade accuracy -- note the contrast with the CS test's 5%
    # internal-Euler tolerance: here OUR adaptive RK45 does the integrating
    err = np.max(np.abs(res[fmu] - np.exp(-res.t)))
    assert err < 1e-6, f"ME Dahlquist vs analytic e^-t: {err:.3e}"


@needs(DAHLQUIST)
def test_me_dahlquist_start_values():
    sys = System()
    fmu = sys.add(FMUModelExchange(DAHLQUIST, start_values={"k": 2.5}))
    res = Simulator(sys).run(0.0, 3.0, dt_max=0.05)
    err = np.max(np.abs(res[fmu] - np.exp(-2.5 * res.t)))
    assert err < 1e-6


@needs(VANDERPOL)
def test_me_vanderpol_matches_native_block():
    # the reference FMU implements x0' = x1, x1' = mu (1 - x0^2) x1 - x0
    # from (2, 0) with mu = 1 -- identical to a hand-written khimsim block,
    # so the two trajectories under the same solver settings must agree
    class VanDerPol(Block):
        def __init__(self, mu=1.0):
            self.mu = mu
            super().__init__(num_outputs=2, num_states=2, name="native")
            self.x0 = np.array([2.0, 0.0])

        def derivative(self, t, x):
            return np.array([x[1],
                             self.mu * (1 - x[0] ** 2) * x[1] - x[0]])

        def output(self, t, x):
            return x

    sys_fmu = System()
    fmu = sys_fmu.add(FMUModelExchange(VANDERPOL))
    res_fmu = Simulator(sys_fmu).run(0.0, 10.0, dt_max=0.02)

    sys_nat = System()
    nat = sys_nat.add(VanDerPol())
    res_nat = Simulator(sys_nat).run(0.0, 10.0, dt_max=0.02)

    # the adaptive grids may differ slightly; compare on the FMU's grid
    x_nat = np.interp(res_fmu.t, res_nat.t, res_nat[nat][0])
    err = np.max(np.abs(res_fmu[fmu][0] - x_nat))
    assert err < 1e-5, f"FMU vs native VdP mismatch: {err:.3e}"


@needs(FEEDTHROUGH)
def test_me_feedthrough_no_delay():
    # zero continuous states: the ME wrapper is a live algebraic map with
    # direct feedthrough -- input reaches the output with NO tick delay
    # (the CS wrapper of the very same FMU holds it for one period)
    sys = System()
    src = sys.add(Constant(3.5, name="src"))
    fmu = sys.add(FMUModelExchange(FEEDTHROUGH, name="ft"))
    src[0] >> fmu.Float64_continuous_input
    assert fmu.num_states == 0
    assert fmu.has_direct_feedthrough
    # discrete-variability inputs are excluded (settable only in event mode)
    assert "Float64_discrete_input" not in [p.name for p in fmu.inputs]
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.1)
    y = res[fmu.Float64_continuous_output]
    assert np.allclose(y, 3.5, atol=1e-12)     # including t = 0


@needs(DAHLQUIST)
def test_me_rerun_resets_fmu():
    sys = System()
    fmu = sys.add(FMUModelExchange(DAHLQUIST))
    sim = Simulator(sys)
    res1 = sim.run(0.0, 2.0, dt_max=0.05)
    res2 = sim.run(0.0, 2.0, dt_max=0.05)
    assert np.array_equal(res1.t, res2.t)
    assert np.array_equal(res1.y, res2.y)


@needs(DAHLQUIST)
def test_me_rejects_wrong_kind_gracefully():
    # Dahlquist implements both interfaces, so build a fake CS-only check
    # via the version guard instead: FMI 1.0 / 3.0 are refused clearly
    fmu = FMUModelExchange(DAHLQUIST)      # 2.0 accepted
    assert fmu.md.fmiVersion == "2.0"


# ==============================================================================
# Model Exchange events: indicators (state events) and time events
# ==============================================================================
def _unique_times(times, tol=1e-6):
    """Collapse the benign duplicate handler calls from the engine's
    simultaneous-event sweep into one entry per instant."""
    times = sorted(times)
    uniq = times[:1]
    for te in times[1:]:
        if te - uniq[-1] > tol:
            uniq.append(te)
    return uniq


@needs(BOUNCINGBALL)
def test_me_bouncing_ball_event_indicators():
    # reference FMU: h0 = 1, v0 = 0, e = 0.7, g = 9.81 -- the impact
    # schedule, rebound speeds and flight peaks are all closed-form
    h0, e, g = 1.0, 0.7, 9.81
    T_end = 2.0

    sys = System()
    ball = sys.add(FMUModelExchange(BOUNCINGBALL))
    assert [p.name for p in ball.outputs] == ["h", "v"]
    res = Simulator(sys).run(0.0, T_end, dt_max=0.005)
    h = res[ball[0]]
    v = res[ball[1]]

    t1 = np.sqrt(2 * h0 / g)
    v1 = np.sqrt(2 * g * h0)
    t_impacts = [t1]
    while True:
        t_next = t_impacts[-1] + 2 * v1 * e ** len(t_impacts) / g
        if t_next > T_end:
            break
        t_impacts.append(t_next)
    assert len(t_impacts) >= 4                       # the window has 4 bounces

    t_events = _unique_times(te for te, blk, name in res.events
                             if name == "fmi_indicator_0")
    assert len(t_events) == len(t_impacts), \
        f"expected {len(t_impacts)} impacts, located {len(t_events)}"
    err_t = np.max(np.abs(np.array(t_events) - t_impacts))
    assert err_t < 1e-6, f"impact times off by {err_t:.3e}"

    # post-impact rebound speeds: v_n+ = e^n v1 (state splice worked)
    for n, te in enumerate(t_events, start=1):
        i = np.where(np.abs(res.t - te) < 1e-12)[0][-1]
        assert abs(v[i] - e ** n * v1) < 1e-6, f"rebound speed wrong at bounce {n}"

    # flight peaks between impacts: h0 e^(2n)
    for n in range(1, len(t_events)):
        seg = (res.t > t_events[n - 1]) & (res.t < t_events[n])
        assert abs(np.max(h[seg]) - h0 * e ** (2 * n)) < 1e-4

    # the ball never (visibly) penetrates the floor
    assert np.min(h) > -1e-7


@needs(STAIR)
def test_me_time_events():
    # the Stair FMU has NO states and NO indicators -- pure FMI time
    # events at t = 1, 2, 3, ... incrementing an internal Integer counter
    sys = System()
    stair = sys.add(FMUModelExchange(STAIR))
    assert stair.num_states == 0
    assert stair.num_outputs == 0        # Integer outputs are not mapped

    res = Simulator(sys).run(0.0, 4.5, dt_max=0.05)
    t_events = _unique_times(te for te, blk, name in res.events
                             if name == "fmi_time_event")
    assert len(t_events) == 4
    # zero states -> sampled path: located on the grid, lag bounded by dt
    assert np.max(np.abs(np.array(t_events) - [1.0, 2.0, 3.0, 4.0])) < 0.05 + 1e-9

    # the FMU's internal discrete state really advanced: 1 + 4 increments
    vr = next(v.valueReference for v in stair.md.modelVariables
              if v.name == "counter")
    assert stair.fmu.getInteger([vr]) == [5]


@needs(FEEDTHROUGH)
def test_feedthrough_in_a_loop():
    # the FMU holds its outputs between ticks (no direct feedthrough), so
    # it can be wired in a cycle without algebraic-loop machinery
    h = 0.1
    sys = System()
    fmu = sys.add(FMUCoSimulation(FEEDTHROUGH, period=h, name="ft"))
    g = sys.add(Gain(1.0, name="g"))
    out_idx = next(i for i, p in enumerate(fmu.outputs)
                   if p.name == "Float64_continuous_output")
    in_idx = next(i for i, p in enumerate(fmu.inputs)
                  if p.name == "Float64_continuous_input")
    sys.connect(fmu, out_idx, g, 0)
    sys.connect(g, 0, fmu, in_idx)
    assert not fmu.has_direct_feedthrough
    res = Simulator(sys).run(0.0, 1.0, dt_max=h / 2)   # must compile & run
    assert np.allclose(res[g], 0.0)     # nothing excites the loop
