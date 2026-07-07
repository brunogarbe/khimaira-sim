import pytest
import numpy as np
from khimsim import System, Simulator, Pulse

def test_pulse_default_params():
    pulse = Pulse()
    assert pulse.period == 2.0
    assert pulse.duty_cycle == 0.5
    assert pulse.amplitude == 1.0
    assert pulse.phase_delay == 0.0
    assert pulse.num_inputs == 0
    assert pulse.num_outputs == 1

def test_pulse_output_direct():
    pulse = Pulse(period=4.0, duty_cycle=0.25, amplitude=5.0, phase_delay=1.0)
    
    # 1. Before phase delay
    assert np.allclose(pulse.output(0.5), [0.0])
    
    # 2. First period (t_rel range: 0 to 4.0, high part: 0 to 1.0)
    # Since phase_delay is 1.0:
    # High: t in [1.0, 2.0)
    # Low: t in [2.0, 5.0)
    assert np.allclose(pulse.output(1.0), [5.0])
    assert np.allclose(pulse.output(1.5), [5.0])
    assert np.allclose(pulse.output(1.99), [5.0])
    assert np.allclose(pulse.output(2.0), [0.0])
    assert np.allclose(pulse.output(3.0), [0.0])
    assert np.allclose(pulse.output(4.99), [0.0])
    
    # 3. Second period (t in [5.0, 9.0), high [5.0, 6.0))
    assert np.allclose(pulse.output(5.0), [5.0])
    assert np.allclose(pulse.output(5.5), [5.0])
    assert np.allclose(pulse.output(6.0), [0.0])

def test_pulse_boundary_duty_cycle():
    # If duty cycle <= 0.0, output is always 0.0
    pulse_zero = Pulse(period=2.0, duty_cycle=0.0, amplitude=1.0)
    assert np.allclose(pulse_zero.output(0.5), [0.0])
    assert np.allclose(pulse_zero.output(1.5), [0.0])
    
    # If duty cycle >= 1.0, output is amplitude after phase delay
    pulse_one = Pulse(period=2.0, duty_cycle=1.0, amplitude=3.0, phase_delay=1.0)
    assert np.allclose(pulse_one.output(0.5), [0.0])
    assert np.allclose(pulse_one.output(1.0), [3.0])
    assert np.allclose(pulse_one.output(5.0), [3.0])

def test_pulse_simulation():
    sys = System()
    pulse = Pulse(period=2.0, duty_cycle=0.5, amplitude=2.0, phase_delay=0.5)
    sys.add(pulse)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 4.0, dt_max=0.05)
    
    out_idx = sys.blocks_spec[pulse].output_index[0]
    
    # Expected behavior:
    # Phase delay = 0.5.
    # [0.0, 0.5) -> 0.0
    # Period 1: [0.5, 1.5) -> 2.0; [1.5, 2.5) -> 0.0
    # Period 2: [2.5, 3.5) -> 2.0; [3.5, 4.5) -> 0.0
    
    for ti, yi in zip(t, y[out_idx, :]):
        if ti < 0.5:
            assert np.isclose(yi, 0.0)
        elif 0.5 <= ti < 1.5:
            assert np.isclose(yi, 2.0)
        elif 1.5 <= ti < 2.5:
            assert np.isclose(yi, 0.0)
        elif 2.5 <= ti < 3.5:
            assert np.isclose(yi, 2.0)
        else:
            assert np.isclose(yi, 0.0)
