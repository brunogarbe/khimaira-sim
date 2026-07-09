import numpy as np
import pytest
from khimsim import System, Simulator, Square
from khimsim.auxiliar import check_signal_similarity

def test_square_default_params():
        t_final = 5.0
        t_sample = 0.01

        # Verify constructor defaults
        square = Square()

        # Assert the class variables
        assert square.period == 2.0
        assert square.duty_cycle == 0.5
        assert np.allclose(square.amplitude, [1.0])
        assert square.phase_delay == 0.0
        assert np.allclose(square.bias, [0.0])
        assert square.num_outputs == 1

        # Assert the values (direct call)
        assert np.allclose(square.output(0.0), [1.0])
        assert np.allclose(square.output(0.99), [1.0])
        assert np.allclose(square.output(1.00), [-1.0])
        assert np.allclose(square.output(1.99), [-1.0])
        assert np.allclose(square.output(2.00), [1.0])

        sys = System()
        sys.add(square)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                t_rel = ti % 2.0
                y_ref[i] = 1.0 if t_rel < 1.0 else -1.0

        # Assert the simulation
        assert check_signal_similarity(res.t, res[square[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

# =====================================================================================================================
def test_square_scalar():
        t_final = 3.0
        t_sample = 0.01

        # Verify scalar configuration with phase delay and custom duty cycle/bias
        square = Square(period=4.0, duty_cycle=0.25, amplitude=5.0, phase_delay=1.0, bias=1.5)

        # Assert the class variables
        assert square.period == 4.0
        assert square.duty_cycle == 0.25
        assert np.allclose(square.amplitude, [5.0])
        assert square.phase_delay == 1.0
        assert np.allclose(square.bias, [1.5])
        assert square.num_outputs == 1

        # Assert the values
        assert np.allclose(square.output(0.5), [-3.5]) # before phase delay: bias - amplitude
        assert np.allclose(square.output(1.0), [6.5])  # start of high period: bias + amplitude
        assert np.allclose(square.output(1.5), [6.5])
        assert np.allclose(square.output(2.0), [-3.5]) # low period: bias - amplitude

        sys = System()
        sys.add(square)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                if ti < 1.0:
                        y_ref[i] = -3.5
                else:
                        t_rel = (ti - 1.0) % 4.0
                        y_ref[i] = 6.5 if t_rel < 1.0 else -3.5

        # Assert the simulation
        assert check_signal_similarity(res.t, res[square[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_square_vector():
        t_final = 2.0
        t_sample = 0.01

        # Verify vector amplitude and bias configuration
        square = Square(period=2.0, duty_cycle=0.5, amplitude=[1.0, 3.0], phase_delay=0.5, bias=[0.0, -1.0])

        # Assert the class variables
        assert square.period == 2.0
        assert square.duty_cycle == 0.5
        assert np.allclose(square.amplitude, [1.0, 3.0])
        assert square.phase_delay == 0.5
        assert np.allclose(square.bias, [0.0, -1.0])
        assert square.num_outputs == 2

        # Assert the values
        assert np.allclose(square.output(0.0), [-1.0, -4.0])
        assert np.allclose(square.output(0.5), [1.0, 2.0])
        assert np.allclose(square.output(1.49), [1.0, 2.0])
        assert np.allclose(square.output(1.5), [-1.0, -4.0])

        sys = System()
        sys.add(square)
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
                        y_ref0[i] = 1.0 if t_rel < 1.0 else -1.0
                else:
                        y_ref0[i] = -1.0
        assert check_signal_similarity(res.t, res[square[0]], t_ref, y_ref0)

        # Port 1
        y_ref1 = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                if ti >= 0.5:
                        t_rel = (ti - 0.5) % 2.0
                        y_ref1[i] = 2.0 if t_rel < 1.0 else -4.0
                else:
                        y_ref1[i] = -4.0
        assert check_signal_similarity(res.t, res[square[1]], t_ref, y_ref1)

def test_square_invalid_inputs():
        # Type error in amplitude
        with pytest.raises(TypeError):
                Square(amplitude="bad")

        # Mismatch in iterable argument lengths
        with pytest.raises(ValueError):
                Square(amplitude=[1.0, 2.0], bias=[0.0])

def test_square_outputs_validation():
        # Valid outputs list matching num_outputs
        square = Square(amplitude=[1.0, 2.0], outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert square.num_outputs == 2
        assert square.outputs[0].name == "outA"
        assert square.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Square(amplitude=[1.0, 2.0], outputs=[("outA", None)])
