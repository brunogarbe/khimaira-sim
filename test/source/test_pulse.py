import numpy as np
import pytest
from khimsim import System, Simulator, Pulse
from khimsim.auxiliar import check_signal_similarity

def test_pulse_default_params():
        t_final = 5.0
        t_sample = 0.01

        # Verify constructor defaults
        pulse = Pulse()

        # Assert the class variables
        assert pulse.period == 2.0
        assert pulse.duty_cycle == 0.5
        assert np.allclose(pulse.amplitude, [1.0])
        assert pulse.phase_delay == 0.0
        assert pulse.num_outputs == 1

        # Assert the values
        assert np.allclose(pulse.output(0.0), [1.0])
        assert np.allclose(pulse.output(0.99), [1.0])
        assert np.allclose(pulse.output(1.0), [0.0])
        assert np.allclose(pulse.output(1.99), [0.0])
        assert np.allclose(pulse.output(2.0), [1.0])

        sys = System()
        sys.add(pulse)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                t_rel = ti % 2.0
                y_ref[i] = 1.0 if t_rel < 1.0 else 0.0

        # Assert the simulation
        assert check_signal_similarity(res.t, res[pulse[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

# =====================================================================================================================
def test_pulse_scalar():
        t_final = 3.0
        t_sample = 0.01

        # Verify scalar configuration
        pulse = Pulse(period=4.0, duty_cycle=0.25, amplitude=5.0, phase_delay=1.0)

        # Assert the class variables
        assert pulse.period == 4.0
        assert pulse.duty_cycle == 0.25
        assert np.allclose(pulse.amplitude, [5.0])
        assert pulse.phase_delay == 1.0
        assert pulse.num_outputs == 1

        # Assert the values
        assert np.allclose(pulse.output(0.5), [0.0])
        assert np.allclose(pulse.output(1.0), [5.0])
        assert np.allclose(pulse.output(1.5), [5.0])
        assert np.allclose(pulse.output(2.0), [0.0])
        assert np.allclose(pulse.output(3.0), [0.0])

        sys = System()
        sys.add(pulse)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                if ti < 1.0:
                        y_ref[i] = 0.0
                else:
                        t_rel = (ti - 1.0) % 4.0
                        y_ref[i] = 5.0 if t_rel < 1.0 else 0.0

        # Assert the simulation
        assert check_signal_similarity(res.t, res[pulse[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_pulse_boundary_duty_cycle():
        # duty_cycle = 0.0
        pulse_zero = Pulse(period=2.0, duty_cycle=0.0, amplitude=1.0)
        assert np.allclose(pulse_zero.output(0.5), [0.0])
        assert np.allclose(pulse_zero.output(1.5), [0.0])

        # duty_cycle = 1.0
        pulse_one = Pulse(period=2.0, duty_cycle=1.0, amplitude=3.0, phase_delay=1.0)
        assert np.allclose(pulse_one.output(0.5), [0.0])
        assert np.allclose(pulse_one.output(1.0), [3.0])
        assert np.allclose(pulse_one.output(3.0), [3.0])

def test_pulse_vector():
        t_final = 2.0
        t_sample = 0.01

        # Verify vector amplitude configuration
        pulse = Pulse(period=2.0, duty_cycle=0.5, amplitude=[1.0, 2.5], phase_delay=0.5)

        # Assert the class variables
        assert pulse.period == 2.0
        assert pulse.duty_cycle == 0.5
        assert np.allclose(pulse.amplitude, [1.0, 2.5])
        assert pulse.phase_delay == 0.5
        assert pulse.num_outputs == 2

        # Assert the values
        assert np.allclose(pulse.output(0.0), [0.0, 0.0])
        assert np.allclose(pulse.output(0.5), [1.0, 2.5])
        assert np.allclose(pulse.output(1.49), [1.0, 2.5])
        assert np.allclose(pulse.output(1.5), [0.0, 0.0])

        sys = System()
        sys.add(pulse)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        
        # Assert the simulation
        # Port 0
        y_ref0 = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                if ti >= 0.5:
                        t_rel = (ti - 0.5) % 2.0
                        y_ref0[i] = 1.0 if t_rel < 1.0 else 0.0
        assert check_signal_similarity(res.t, res[pulse[0]], t_ref, y_ref0)

        # Port 1
        y_ref1 = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                if ti >= 0.5:
                        t_rel = (ti - 0.5) % 2.0
                        y_ref1[i] = 2.5 if t_rel < 1.0 else 0.0
        assert check_signal_similarity(res.t, res[pulse[1]], t_ref, y_ref1)

def test_pulse_invalid_inputs():
        # Wrong types
        with pytest.raises(TypeError):
                Pulse(amplitude="invalid")

def test_pulse_outputs_validation():
        # Valid outputs list matching num_outputs
        pulse = Pulse(amplitude=[1.0, 2.0], outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert pulse.num_outputs == 2
        assert pulse.outputs[0].name == "outA"
        assert pulse.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Pulse(amplitude=[1.0, 2.0], outputs=[("outA", None)])
