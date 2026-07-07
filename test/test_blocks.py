import pytest
import numpy as np
import tempfile
import os
from khimsim import (
    System, Simulator, PeriodicClock,
    Abs, Gain, MathFunction, Sign, Sum,
    Constant, FromFile, Ramp, Sine, Step, Repeating, Random, Pulse, Equation,
    Derivative, Integrator, IntegratorLimited, PIDController,
    SecondOrderIntegrator, SecondOrderIntegratorLimited, StateSpace, TransferFunction, ZeroPole, TransportDelay,
    PWM, Relay, Saturation, DeadZone, CoulombAndViscousFriction,
    Delay, UnitDelay, Difference, DiscreteDerivative, DiscreteSpaceState,
    DiscreteTransferFunction, DiscreteFilter, DiscreteFIRFilter, DiscretePIDController,
    DiscreteZeroPole, DiscreteTimeIntegrator, TappedDelay, VariableIntegerDelay, ZeroOrderHolder
)

def get_out(sys, block, idx=0):
    """Helper to get global output index of a block's output port."""
    return sys.blocks_spec[block].output_index[idx]

# ==============================================================================
# Math Blocks Tests
# ==============================================================================
def test_math_blocks():
    # 1. Abs Block
    blk_abs = Abs(num_inputs=2)
    assert np.allclose(blk_abs.output(0.0, np.array([-1.5, 2.3])), [1.5, 2.3])

    # 2. Gain Block
    gain_scalar = Gain(K=2.5)
    assert np.allclose(gain_scalar.output(0.0, np.array([3.0])), [7.5])
    
    gain_vector = Gain(K=[1.0, -2.0, 3.0])
    assert np.allclose(gain_vector.output(0.0, np.array([2.0, 2.0, 2.0])), [2.0, -4.0, 6.0])
    
    gain_matrix = Gain(K=[[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(gain_matrix.output(0.0, np.array([1.0, 2.0])), [5.0, 11.0])

    # 3. MathFunction Block
    math_sq = MathFunction(func="square", num_inputs=2)
    assert np.allclose(math_sq.output(0.0, np.array([3.0, -4.0])), [9.0, 16.0])
    
    math_custom = MathFunction(func=lambda x: x + 1.0, num_inputs=1)
    assert np.allclose(math_custom.output(0.0, np.array([2.0])), [3.0])

    # 4. Sign Block
    blk_sign = Sign(num_inputs=3)
    assert np.allclose(blk_sign.output(0.0, np.array([-10.0, 0.0, 5.5])), [-1.0, 0.0, 1.0])

    # 5. Sum Block
    blk_sum = Sum(signs="+-+", width=2)
    u_sum = np.array([
        1.0, 2.0,
        3.0, 4.0,
        5.0, 6.0
    ])
    assert np.allclose(blk_sum.output(0.0, u_sum), [3.0, 4.0])


# ==============================================================================
# Source Blocks Tests
# ==============================================================================
def test_source_blocks():
    sys = System()
    
    c = Constant(value=[2.5, -1.0])
    sys.add(c)
    
    ramp = Ramp(slope=2.0, start_time=1.0, initial_value=0.5)
    sys.add(ramp)
    
    sine = Sine(amplitude=2.0, frequency=np.pi, phase=0.0, bias=1.0)
    sys.add(sine)
    
    step = Step(step_time=2.0, initial_value=-0.5, final_value=1.5)
    sys.add(step)
    
    rep = Repeating(times=[0.0, 1.0, 2.0], values=[0.0, 2.0, 0.0])
    sys.add(rep)
    
    pulse = Pulse(period=2.0, duty_cycle=0.25, amplitude=3.0, phase_delay=0.5)
    sys.add(pulse)
    
    eq = Equation(func=lambda t: [t**2], num_outputs=1)
    sys.add(eq)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp:
        temp.write(b"0.0 1.0 2.0\n1.0 2.0 4.0\n2.0 3.0 6.0\n")
        temp_path = temp.name
    
    try:
        from_file = FromFile(temp_path, initial_value=0.0)
        sys.add(from_file)
        
        sys.compile()
        sim = Simulator(sys)
        t, y = sim.run(0.0, 3.0, dt_max=0.1)
        
        idx_t1 = np.searchsorted(t, 1.0)
        idx_t2 = np.searchsorted(t, 2.0)
        idx_t05 = np.searchsorted(t, 0.5)
        
        # Verify Constant
        assert np.allclose(y[get_out(sys, c, 0):get_out(sys, c, 1)+1, idx_t1], [2.5, -1.0])
        
        # Verify Ramp
        assert np.isclose(y[get_out(sys, ramp), idx_t2], 2.5)
        
        # Verify Step
        assert np.isclose(y[get_out(sys, step), idx_t1], -0.5)
        assert np.isclose(y[get_out(sys, step), idx_t2], 1.5)
        
        # Verify FromFile
        assert np.isclose(y[get_out(sys, from_file, 0), idx_t05], 1.5, atol=0.1)
        assert np.isclose(y[get_out(sys, from_file, 1), idx_t05], 3.0, atol=0.1)
        
    finally:
        os.remove(temp_path)


def test_random_source():
    sys = System()
    rnd = Random(mean=5.0, std=0.0, period=0.2, seed=42)
    sys.add(rnd)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 1.0)
    assert np.allclose(y[get_out(sys, rnd), :], 5.0)


# ==============================================================================
# Continuous Blocks Tests
# ==============================================================================
def test_continuous_integrator():
    sys = System()
    step = Step(step_time=0.0, initial_value=2.0, final_value=2.0)
    intg = Integrator(initial_value=1.0)
    
    sys.add(step)
    sys.add(intg)
    sys.connect(step, 0, intg, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 5.0, dt_max=0.05)
    
    y_expected = 1.0 + 2.0 * t
    assert np.allclose(y[get_out(sys, intg), :], y_expected, atol=1e-4)


def test_integrator_limited():
    sys = System()
    step = Step(step_time=0.0, initial_value=2.0, final_value=2.0)
    intg = IntegratorLimited(initial_value=0.0, limit_min=-3.0, limit_max=3.0)
    
    sys.add(step)
    sys.add(intg)
    sys.connect(step, 0, intg, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 5.0, dt_max=0.05)
    
    y_out = y[get_out(sys, intg), :]
    assert np.all(y_out <= 3.0001)
    assert np.isclose(y_out[-1], 3.0, atol=1e-4)


def test_derivative_block():
    sys = System()
    ramp = Ramp(slope=5.0, start_time=0.0, initial_value=0.0)
    deriv = Derivative(tau=0.05, initial_value=5.0)
    
    sys.add(ramp)
    sys.add(deriv)
    sys.connect(ramp, 0, deriv, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 2.0, dt_max=0.01)
    
    y_out = y[get_out(sys, deriv), :]
    idx_steady = np.searchsorted(t, 0.5)
    assert np.allclose(y_out[idx_steady:], 5.0, atol=1e-2)


def test_pid_controller():
    sys = System()
    step = Step(step_time=0.0, initial_value=1.0, final_value=1.0)
    pid = PIDController(Kp=2.0, Ki=3.0, Kd=0.5, tau=0.01, initial_value_int=1.0)
    
    sys.add(step)
    sys.add(pid)
    sys.connect(step, 0, pid, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 2.0, dt_max=0.01)
    
    y_out = y[get_out(sys, pid), :]
    # Interpolate output at exactly t=1.0
    y_t1 = np.interp(1.0, t, y_out)
    assert np.isclose(y_t1, 8.0, atol=1e-2)


def test_second_order_integrators():
    sys1 = System()
    step1 = Step(step_time=0.0, initial_value=2.0, final_value=2.0)
    so_int = SecondOrderIntegrator(initial_position=1.0, initial_velocity=0.0)
    
    sys1.add(step1)
    sys1.add(so_int)
    sys1.connect(step1, 0, so_int, 0)
    sys1.compile()
    
    sim1 = Simulator(sys1)
    t1, y1 = sim1.run(0.0, 3.0, dt_max=0.05)
    
    assert np.allclose(y1[get_out(sys1, so_int, 0), :], 1.0 + t1**2, atol=1e-3)
    assert np.allclose(y1[get_out(sys1, so_int, 1), :], 2.0 * t1, atol=1e-3)

    sys2 = System()
    step2 = Step(step_time=0.0, initial_value=2.0, final_value=2.0)
    so_int_lim = SecondOrderIntegratorLimited(initial_position=0.0, initial_velocity=0.0, limit_min=-4.0, limit_max=4.0)
    
    sys2.add(step2)
    sys2.add(so_int_lim)
    sys2.connect(step2, 0, so_int_lim, 0)
    sys2.compile()
    
    sim2 = Simulator(sys2)
    t2, y2 = sim2.run(0.0, 4.0, dt_max=0.05)
    
    pos_out = y2[get_out(sys2, so_int_lim, 0), :]
    assert np.all(pos_out <= 4.0001)
    assert np.isclose(pos_out[-1], 4.0, atol=1e-3)


def test_state_space_and_filters():
    A, B, C, D = [[-2.0]], [[1.0]], [[3.0]], [[0.0]]
    ss = StateSpace(A, B, C, D, x0=[1.0])
    
    sys = System()
    step = Step(step_time=0.0, initial_value=4.0, final_value=4.0)
    sys.add(step)
    sys.add(ss)
    sys.connect(step, 0, ss, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 3.0, dt_max=0.05)
    
    y_expected = 6.0 - 3.0 * np.exp(-2.0 * t)
    assert np.allclose(y[get_out(sys, ss), :], y_expected, atol=1e-4)

    tf = TransferFunction([3.0], [1.0, 2.0], x0=[1.5])
    assert tf.num_states == 1


def test_transport_delay():
    sys = System()
    sine = Sine(amplitude=1.0, frequency=1.0, phase=0.0, bias=0.0)
    delay = TransportDelay(delay_time=0.5, initial_value=0.0)
    
    sys.add(sine)
    sys.add(delay)
    sys.connect(sine, 0, delay, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 4.0, dt_max=0.02)
    
    idx_t1 = np.searchsorted(t, 1.0)
    t_val = t[idx_t1]
    y_delayed = y[get_out(sys, delay), idx_t1]
    y_expected = np.sin(t_val - 0.5)
    assert np.isclose(y_delayed, y_expected, atol=1e-2)


# ==============================================================================
# Discontinuity Blocks Tests
# ==============================================================================
def test_discontinuity_blocks():
    sys = System()
    
    sat = Saturation(limit_min=-2.0, limit_max=2.0)
    sys.add(sat)
    
    dz = DeadZone(limit_min=-1.0, limit_max=1.0)
    sys.add(dz)
    
    fric = CoulombAndViscousFriction(coulomb=0.5, viscous=1.5)
    sys.add(fric)
    
    pwm = PWM(period=1.0, amplitude=5.0)
    sys.add(pwm)
    
    relay = Relay(switch_on=1.0, switch_off=-1.0, on_output=2.0, off_output=-2.0, initial_state=False)
    sys.add(relay)

    assert np.allclose(sat.output(0.0, np.array([-3.5])), [-2.0])
    assert np.allclose(sat.output(0.0, np.array([1.5])), [1.5])
    assert np.allclose(sat.output(0.0, np.array([5.0])), [2.0])
    
    assert np.allclose(dz.output(0.0, np.array([-2.0])), [-1.0])
    assert np.allclose(dz.output(0.0, np.array([0.5])), [0.0])
    assert np.allclose(dz.output(0.0, np.array([3.0])), [2.0])
    
    assert np.allclose(fric.output(0.0, np.array([2.0])), [3.5])
    assert np.allclose(fric.output(0.0, np.array([-2.0])), [-3.5])

    assert np.allclose(pwm.output(0.2, np.array([0.4])), [5.0])
    assert np.allclose(pwm.output(0.6, np.array([0.4])), [0.0])

    sys_relay = System()
    sine = Sine(amplitude=2.0, frequency=1.0)
    sys_relay.add(sine)
    sys_relay.add(relay)
    sys_relay.connect(sine, 0, relay, 0)
    sys_relay.compile()
    
    sim = Simulator(sys_relay)
    t, y = sim.run(0.0, 7.0, dt_max=0.05)
    
    y_sine = y[get_out(sys_relay, sine), :]
    y_relay = y[get_out(sys_relay, relay), :]
    
    for ys, yr in zip(y_sine, y_relay):
        if ys > 1.001:
            assert yr == 2.0
        elif ys < -1.001:
            assert yr == -2.0


# ==============================================================================
# Discrete Blocks Tests
# ==============================================================================
def test_discrete_zoh():
    sys = System()
    sine = Sine(amplitude=1.0, frequency=1.0)
    zoh = ZeroOrderHolder(period=0.5)
    
    sys.add(sine)
    sys.add(zoh)
    sys.connect(sine, 0, zoh, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 2.0)
    
    y_zoh = y[get_out(sys, zoh), :]
    mask = (t >= 0.5) & (t < 1.0 - 1e-9)
    assert np.allclose(y_zoh[mask], y_zoh[mask][0])


def test_discrete_delays():
    sys = System()
    step = Step(step_time=0.5, initial_value=0.0, final_value=2.0)
    delay = Delay(n_delay=2, period=0.2)
    unit_delay = UnitDelay(period=0.2)
    
    sys.add(step)
    sys.add(delay)
    sys.add(unit_delay)
    
    sys.connect(step, 0, delay, 0)
    sys.connect(step, 0, unit_delay, 0)
    sys.compile()
    
    sim = Simulator(sys)
    # Run slightly longer to capture the second delay update at t = 1.0
    t, y = sim.run(0.0, 1.2, dt_max=0.02)
    
    y_step = y[get_out(sys, step), :]
    y_unit = y[get_out(sys, unit_delay), :]
    y_delay = y[get_out(sys, delay), :]
    
    idx_t05 = np.searchsorted(t, 0.55)
    idx_t07 = np.searchsorted(t, 0.7)
    idx_t09 = np.searchsorted(t, 0.9)
    idx_t11 = np.searchsorted(t, 1.1)
    
    assert np.isclose(y_step[idx_t05], 2.0)
    assert np.isclose(y_unit[idx_t05], 0.0)
    assert np.isclose(y_delay[idx_t05], 0.0)
    
    # UnitDelay updates at t=0.8, so at t=0.7 it is still 0.0
    assert np.isclose(y_unit[idx_t07], 0.0)
    assert np.isclose(y_delay[idx_t07], 0.0)
    
    # At t=0.9, unit_delay has updated to 2.0, delay(2) is still 0.0
    assert np.isclose(y_unit[idx_t09], 2.0)
    assert np.isclose(y_delay[idx_t09], 0.0)
    
    # At t=1.1, both have updated to 2.0 (delay(2) updated at t=1.0)
    assert np.isclose(y_delay[idx_t11], 2.0)


def test_tapped_delay():
    sys = System()
    step = Step(step_time=0.3, initial_value=0.0, final_value=5.0)
    
    td_inc = TappedDelay(n_delay=3, include_current=True, period=0.1)
    td_exc = TappedDelay(n_delay=3, include_current=False, period=0.1)
    
    sys.add(step)
    sys.add(td_inc)
    sys.add(td_exc)
    sys.connect(step, 0, td_inc, 0)
    sys.connect(step, 0, td_exc, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 0.6)
    
    idx_t035 = np.searchsorted(t, 0.35)
    idx_t045 = np.searchsorted(t, 0.45)
    
    inc_035 = [y[get_out(sys, td_inc, i), idx_t035] for i in range(3)]
    exc_035 = [y[get_out(sys, td_exc, i), idx_t035] for i in range(3)]
    assert np.allclose(inc_035, [5.0, 0.0, 0.0])
    assert np.allclose(exc_035, [0.0, 0.0, 0.0])
    
    inc_045 = [y[get_out(sys, td_inc, i), idx_t045] for i in range(3)]
    exc_045 = [y[get_out(sys, td_exc, i), idx_t045] for i in range(3)]
    assert np.allclose(inc_045, [5.0, 5.0, 0.0])
    assert np.allclose(exc_045, [5.0, 0.0, 0.0])


def test_difference_and_discrete_derivative():
    sys = System()
    step = Step(step_time=0.25, initial_value=0.0, final_value=2.0)
    diff = Difference(period=0.1)
    d_der = DiscreteDerivative(period=0.1)
    
    sys.add(step)
    sys.add(diff)
    sys.add(d_der)
    sys.connect(step, 0, diff, 0)
    sys.connect(step, 0, d_der, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 0.5)
    
    idx_t035 = np.searchsorted(t, 0.35)
    assert np.isclose(y[get_out(sys, diff), idx_t035], 2.0)
    assert np.isclose(y[get_out(sys, d_der), idx_t035], 20.0)
    
    idx_t045 = np.searchsorted(t, 0.45)
    assert np.isclose(y[get_out(sys, diff), idx_t045], 0.0)
    assert np.isclose(y[get_out(sys, d_der), idx_t045], 0.0)


def test_discrete_time_integrators():
    sys = System()
    step = Step(step_time=0.0, initial_value=1.0, final_value=1.0)
    
    fe = DiscreteTimeIntegrator(method="ForwardEuler", period=0.1, initial_value=0.0)
    be = DiscreteTimeIntegrator(method="BackwardEuler", period=0.1, initial_value=0.0)
    trap = DiscreteTimeIntegrator(method="Trapezoidal", period=0.1, initial_value=0.0)
    
    sys.add(step)
    sys.add(fe)
    sys.add(be)
    sys.add(trap)
    
    sys.connect(step, 0, fe, 0)
    sys.connect(step, 0, be, 0)
    sys.connect(step, 0, trap, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 0.5)
    
    idx_t005 = np.searchsorted(t, 0.05)
    assert np.isclose(y[get_out(sys, fe), idx_t005], 0.0)
    assert np.isclose(y[get_out(sys, be), idx_t005], 0.1)
    assert np.isclose(y[get_out(sys, trap), idx_t005], 0.05)
    
    idx_t015 = np.searchsorted(t, 0.15)
    assert np.isclose(y[get_out(sys, fe), idx_t015], 0.1)
    assert np.isclose(y[get_out(sys, be), idx_t015], 0.2)
    assert np.isclose(y[get_out(sys, trap), idx_t015], 0.15)


def test_variable_integer_delay():
    sys = System()
    step_sig = Step(step_time=0.0, initial_value=3.0, final_value=3.0)
    step_del = Step(step_time=0.3, initial_value=2.0, final_value=1.0)
    
    v_delay = VariableIntegerDelay(max_delay=5, period=0.1, initial_value=0.0)
    sys.add(step_sig)
    sys.add(step_del)
    sys.add(v_delay)
    
    sys.connect(step_sig, 0, v_delay, 0)
    sys.connect(step_del, 0, v_delay, 1)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 0.6)
    
    idx_t015 = np.searchsorted(t, 0.15)
    assert np.isclose(y[get_out(sys, v_delay), idx_t015], 0.0)
    
    idx_t025 = np.searchsorted(t, 0.25)
    assert np.isclose(y[get_out(sys, v_delay), idx_t025], 3.0)


def test_discrete_pid_controller():
    sys = System()
    step = Step(step_time=0.0, initial_value=1.0, final_value=1.0)
    pid = DiscretePIDController(Kp=2.0, Ki=3.0, Kd=0.5, tau=0.01, period=0.1, initial_value_int=1.0)
    
    sys.add(step)
    sys.add(pid)
    sys.connect(step, 0, pid, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 0.5)
    
    y_pid = y[get_out(sys, pid), :]
    assert len(y_pid) > 0


def test_svg_generation():
    sys = System()
    outer_ref = Step(step_time=1.0, initial_value=0.0, final_value=2.0, name="OuterReference")
    outer_error = Sum(signs="+-", name="OuterError")
    outer_ctrl = Gain(K=2.0, name="OuterController")
    
    inner_error = Sum(signs="+-", name="InnerError")
    inner_ctrl = Gain(K=4.0, name="InnerController")
    
    plant_inner = Integrator(initial_value=0.0, name="PlantInner")
    plant_outer = Integrator(initial_value=0.0, name="PlantOuter")
    
    inner_sensor = Gain(K=1.0, name="InnerSensor")
    outer_sensor = Gain(K=1.0, name="OuterSensor")

    sys.add(outer_ref)
    sys.add(outer_error)
    sys.add(outer_ctrl)
    sys.add(inner_error)
    sys.add(inner_ctrl)
    sys.add(plant_inner)
    sys.add(plant_outer)
    sys.add(inner_sensor)
    sys.add(outer_sensor)

    sys.connect(outer_ref, 0, outer_error, 0)
    sys.connect(outer_error, 0, outer_ctrl, 0)
    sys.connect(outer_ctrl, 0, inner_error, 0)
    sys.connect(inner_error, 0, inner_ctrl, 0)
    sys.connect(inner_ctrl, 0, plant_inner, 0)
    sys.connect(plant_inner, 0, plant_outer, 0)
    sys.connect(plant_inner, 0, inner_sensor, 0)
    sys.connect(inner_sensor, 0, inner_error, 1)
    sys.connect(plant_outer, 0, outer_sensor, 0)
    sys.connect(outer_sensor, 0, outer_error, 1)

    sys.compile()
    plant_outer.outputs[0].name = "y"
    svg_str = sys.svg(outputs=[plant_outer])
    
    assert isinstance(svg_str, str)
    assert "<svg" in svg_str
    assert "</svg>" in svg_str
    assert "OuterReference" in svg_str
    assert "OuterError" in svg_str
    assert "InnerController" in svg_str
    assert "PlantOuter" in svg_str
    assert "InnerSensor" in svg_str
    assert "OuterSensor" in svg_str
    assert "Σ" in svg_str
    assert '<circle' in svg_str
    assert '<path' in svg_str

    # Test custom styling dictionary
    custom_style = {
        "bg_color": "#fafafa",
        "stroke_color_signal": "#000000",
        "stroke_width_signal": 3,
        "stroke_width_block": 4,
        "col_spacing": 200,
        "row_spacing": 150,
        "border_radius": 0,
        "font_family": "Courier",
        "font_size_title": 14,
        "font_weight_title": "normal",
        "colors": {
            "OuterReference": "#ff0000",
        }
    }
    svg_str_custom = sys.svg(outputs=[plant_outer], style=custom_style)
    assert "#fafafa" in svg_str_custom
    assert 'stroke="#ff0000"' in svg_str_custom
    assert 'stroke-width="3"' in svg_str_custom
    assert 'stroke-width="4"' in svg_str_custom
    assert 'width="2370"' in svg_str_custom
    assert 'height="745"' in svg_str_custom
    assert 'rx="0"' in svg_str_custom
    assert 'font-family="Courier"' in svg_str_custom
    assert 'font-size="14px"' in svg_str_custom
    assert 'font-weight="normal"' in svg_str_custom

