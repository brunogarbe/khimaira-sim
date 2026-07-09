import numpy as np
import pytest
from khimsim import System, Simulator, Sine
from khimsim.auxiliar import check_signal_similarity

def test_sine_default_params():
        t_final = 5.0
        t_sample = 0.01

        # Verify constructor defaults
        sine = Sine()

        # Assert the class variables
        assert np.allclose(sine.amplitude, [1.0])
        assert np.allclose(sine.frequency, [1.0])
        assert np.allclose(sine.phase, [0.0])
        assert np.allclose(sine.bias, [0.0])
        assert sine.num_outputs == 1

        # Assert the values
        assert np.allclose(sine.output(0.0), [0.0])
        assert np.allclose(sine.output(np.pi / 2), [1.0])

        sys = System()
        sys.add(sine)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.sin(t_ref)

        # Assert the simulation
        assert check_signal_similarity(res.t, res[sine[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

# =====================================================================================================================
def test_sine_scalar():
        t_final = 3.0
        t_sample = 0.01

        # Verify scalar configuration
        sine = Sine(amplitude=2.0, frequency=0.5, phase=np.pi/4, bias=1.5)

        # Assert the class variables
        assert np.allclose(sine.amplitude, [2.0])
        assert np.allclose(sine.frequency, [0.5])
        assert np.allclose(sine.phase, [np.pi/4])
        assert np.allclose(sine.bias, [1.5])
        assert sine.num_outputs == 1

        # Assert the values
        expected_at_0 = 2.0 * np.sin(np.pi/4) + 1.5
        expected_at_1 = 2.0 * np.sin(0.5 * 1.0 + np.pi/4) + 1.5
        assert np.allclose(sine.output(0.0), [expected_at_0])
        assert np.allclose(sine.output(1.0), [expected_at_1])

        sys = System()
        sys.add(sine)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = 2.0 * np.sin(0.5 * t_ref + np.pi/4) + 1.5

        # Assert the simulation
        assert check_signal_similarity(res.t, res[sine[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_sine_vector():
        t_final = 2.0
        t_sample = 0.01

        # Verify vector configuration
        sine = Sine(
                amplitude=[1.0, 2.0],
                frequency=[2.0, 3.0],
                phase=[0.0, np.pi/2],
                bias=[0.0, 1.0]
        )

        # Assert the class variables
        assert np.allclose(sine.amplitude, [1.0, 2.0])
        assert np.allclose(sine.frequency, [2.0, 3.0])
        assert np.allclose(sine.phase, [0.0, np.pi/2])
        assert np.allclose(sine.bias, [0.0, 1.0])
        assert sine.num_outputs == 2

        # Assert the values
        expected_at_0 = [1.0 * np.sin(0.0) + 0.0, 2.0 * np.sin(np.pi/2) + 1.0]
        assert np.allclose(sine.output(0.0), expected_at_0)

        sys = System()
        sys.add(sine)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        
        # Assert the simulation
        # Port 0
        y_ref0 = np.sin(2.0 * t_ref)
        assert check_signal_similarity(res.t, res[sine[0]], t_ref, y_ref0)

        # Port 1
        y_ref1 = 2.0 * np.sin(3.0 * t_ref + np.pi/2) + 1.0
        assert check_signal_similarity(res.t, res[sine[1]], t_ref, y_ref1)

def test_sine_invalid_inputs():
        # Length mismatch between iterables
        with pytest.raises(ValueError):
                Sine(amplitude=[1.0, 2.0], frequency=[1.0])

        # Wrong types
        with pytest.raises(TypeError):
                Sine(amplitude="invalid")

def test_sine_outputs_validation():
        # Valid outputs list matching num_outputs
        sine = Sine(amplitude=[1.0, 2.0], outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert sine.num_outputs == 2
        assert sine.outputs[0].name == "outA"
        assert sine.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Sine(amplitude=[1.0, 2.0], outputs=[("outA", None)])
