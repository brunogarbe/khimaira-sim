"""Tests for the '%' feedback operator:  forward % backward, and its
composition with '>>' to close a loop (controller >> plant % sensor)."""
import numpy as np
import pytest

from khimsim import (System, Simulator, Constant, Gain, Integrator,
                     TransferFunction, Sum, FeedbackLoop, WiringError)


# ==============================================================================
# what `plant % sensor` produces
# ==============================================================================
def test_percent_returns_feedback_loop():
    plant = Integrator(name="plant")
    sensor = Gain(1.0, name="sensor")
    loop = plant % sensor
    assert isinstance(loop, FeedbackLoop)
    assert isinstance(loop, tuple)                     # still a namedtuple
    assert isinstance(loop.junction, Sum)
    assert loop.junction.signs == ["+", "-"]           # negative feedback
    assert loop.forward is plant and loop.backward is sensor
    # unpacks like a tuple
    inp, out, junc, fwd, bwd = loop
    assert fwd is plant and bwd is sensor


def test_percent_autodiscovers_junction():
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = Integrator(name="plant")
    sensor = Gain(1.0, name="sensor")
    ref >> plant % sensor                              # only ref is add()-ed
    sys.compile()
    names = sorted(b.name for b in sys.blocks)
    # the auto-created summing junction and both loop blocks were discovered
    assert "plant_fbsum" in names
    assert "plant" in names and "sensor" in names


# ==============================================================================
# closed-loop dynamics via the operator
# ==============================================================================
def test_percent_unity_feedback_integrator():
    # ref >> plant % sensor : e = ref - y, dy/dt = e  =>  y = 1 - e^-t
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = Integrator(name="plant")
    sensor = Gain(1.0, name="sensor")
    ref >> plant % sensor
    res = Simulator(sys).run(0.0, 5.0, dt_max=0.01)
    assert np.max(np.abs(res[plant] - (1 - np.exp(-res.t)))) < 1e-6


def test_percent_first_order_with_sensor_gain():
    # forward K/(tau s + 1), sensor gain H:
    #   y = K/(1+KH) (1 - e^-((1+KH)/tau) t)
    K, tau, H = 2.0, 0.5, 3.0
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = TransferFunction([K], [tau, 1.0], name="plant")
    sensor = Gain(H, name="sensor")
    ref >> plant % sensor
    res = Simulator(sys).run(0.0, 1.0, dt_max=0.002)
    y_exact = (K / (1 + K * H)) * (1 - np.exp(-res.t * (1 + K * H) / tau))
    assert np.max(np.abs(res[plant] - y_exact)) < 1e-6


def test_controller_command_into_loop():
    # the user's idiom: controller output is the command into the loop
    #   command = 4 (Gain(4) * ref=1); dy/dt = command - y => y = 4(1 - e^-t)
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    ctrl = Gain(4.0, name="ctrl")
    plant = Integrator(name="plant")
    sensor = Gain(1.0, name="sensor")
    ref >> ctrl >> plant % sensor
    res = Simulator(sys).run(0.0, 3.0, dt_max=0.01)
    assert np.max(np.abs(res[plant] - 4 * (1 - np.exp(-res.t)))) < 1e-6


def test_percent_matches_feedback_method():
    # the operator must be exactly equivalent to System.feedback(fwd, bwd)
    K, tau, H = 2.0, 0.5, 3.0

    sys_op = System()
    ref_o = sys_op.add(Constant(1.0, name="ref"))
    plant_o = TransferFunction([K], [tau, 1.0], name="plant")
    sensor_o = Gain(H, name="sensor")
    ref_o >> plant_o % sensor_o
    res_op = Simulator(sys_op).run(0.0, 1.0, dt_max=0.005)

    sys_m = System()
    ref_m = sys_m.add(Constant(1.0, name="ref"))
    plant_m = TransferFunction([K], [tau, 1.0], name="plant")
    sensor_m = Gain(H, name="sensor")
    loop = sys_m.feedback(plant_m, sensor_m)
    ref_m[0] >> loop.input
    res_m = Simulator(sys_m).run(0.0, 1.0, dt_max=0.005)

    y_op = res_op[plant_o]
    y_m = np.interp(res_op.t, res_m.t, res_m[plant_m])
    assert np.max(np.abs(y_op - y_m)) < 1e-6


# ==============================================================================
# composition / chaining
# ==============================================================================
def test_loop_output_chains_downstream():
    # ref >> plant % sensor >> scope : the loop output drives a downstream block
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = Integrator(name="plant")
    sensor = Gain(1.0, name="sensor")
    scope = Gain(10.0, name="scope")
    ref >> plant % sensor >> scope
    res = Simulator(sys).run(0.0, 5.0, dt_max=0.01)
    y = 1 - np.exp(-res.t)
    assert np.max(np.abs(res[plant] - y)) < 1e-6
    assert np.max(np.abs(res[scope] - 10 * y)) < 1e-5   # scope = 10 * loop out


def test_loop_as_left_operand():
    # loop >> block  (FeedbackLoop.__rshift__)
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = Integrator(name="plant")
    sensor = Gain(1.0, name="sensor")
    scope = Gain(2.0, name="scope")
    loop = plant % sensor
    ref >> loop            # feed the loop
    loop >> scope          # loop.output -> scope
    res = Simulator(sys).run(0.0, 4.0, dt_max=0.01)
    assert np.max(np.abs(res[scope] - 2 * (1 - np.exp(-res.t)))) < 1e-5


# ==============================================================================
# error handling
# ==============================================================================
def test_percent_with_non_block_raises():
    plant = Integrator(name="plant")
    with pytest.raises(TypeError):
        _ = plant % 5


def test_percent_forward_needs_input_and_output():
    # a source (no inputs) cannot be a feedback forward path
    src = Constant(1.0, name="src")
    sensor = Gain(1.0, name="sensor")
    with pytest.raises(WiringError):
        _ = src % sensor


def test_percent_backward_needs_input_and_output():
    plant = Integrator(name="plant")
    src = Constant(1.0, name="c")       # no input -> invalid feedback path
    with pytest.raises(WiringError):
        _ = plant % src
