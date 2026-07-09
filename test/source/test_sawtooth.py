import numpy as np
import pytest
from khimsim import System, Simulator, Sawtooth
from khimsim.auxiliar import check_signal_similarity

def test_sawtooth_default_params():
        t_final = 4.0
        t_sample = 0.01

        # Verify constructor defaults
        saw = Sawtooth()

        # Assert class variables
        assert saw.period == 2.0
        assert saw.width == 1.0
        assert np.allclose(saw.amplitude, [1.0])
        assert saw.phase_delay == 0.0
        assert np.allclose(saw.bias, [0.0])
        assert saw.num_outputs == 1

        # Assert values (rising sawtooth)
        assert np.allclose(saw.output(0.0), [-1.0])
        assert np.allclose(saw.output(1.0), [0.0])
        assert np.allclose(saw.output(1.99), [0.99])
        assert np.allclose(saw.output(2.0), [-1.0])

        sys = System()
        sys.add(saw)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                t_rel = ti % 2.0
                y_ref[i] = -1.0 + 2.0 * (t_rel / 2.0)

        # Assert simulation
        assert check_signal_similarity(res.t, res[saw[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_sawtooth_falling():
        t_final = 4.0
        t_sample = 0.01

        # Verify falling sawtooth (width = 0.0)
        saw = Sawtooth(period=2.0, width=0.0, amplitude=1.0, bias=0.0)

        # Assert values
        assert np.allclose(saw.output(0.0), [1.0])
        assert np.allclose(saw.output(1.0), [0.0])
        assert np.allclose(saw.output(1.99), [-0.99])
        assert np.allclose(saw.output(2.0), [1.0])

        sys = System()
        sys.add(saw)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                t_rel = ti % 2.0
                y_ref[i] = 1.0 - 2.0 * (t_rel / 2.0)

        # Assert simulation
        assert check_signal_similarity(res.t, res[saw[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_sawtooth_vector():
        t_final = 2.0
        t_sample = 0.01

        # Verify vector configuration
        saw = Sawtooth(period=2.0, amplitude=[1.0, 3.0], phase_delay=0.5, bias=[0.0, 1.0], width=1.0)

        assert saw.num_outputs == 2

        sys = System()
        sys.add(saw)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref0 = np.zeros_like(t_ref)
        y_ref1 = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                if ti < 0.5:
                        y_ref0[i] = -1.0
                        y_ref1[i] = -2.0
                else:
                        t_rel = (ti - 0.5) % 2.0
                        y_ref0[i] = -1.0 + 2.0 * (t_rel / 2.0)
                        y_ref1[i] = -2.0 + 6.0 * (t_rel / 2.0)

        assert check_signal_similarity(res.t, res[saw[0]], t_ref, y_ref0)
        assert check_signal_similarity(res.t, res[saw[1]], t_ref, y_ref1)

def test_sawtooth_invalid_inputs():
        # Type error in amplitude
        with pytest.raises(TypeError):
                Sawtooth(amplitude="bad")

        # Mismatch in iterable argument lengths
        with pytest.raises(ValueError):
                Sawtooth(amplitude=[1.0, 2.0], bias=[0.0])

def test_sawtooth_outputs_validation():
        # Valid outputs list matching num_outputs
        saw = Sawtooth(amplitude=[1.0, 2.0], outputs=[("outA", None), ("outB", None)])

        # Assert class variables
        assert saw.num_outputs == 2
        assert saw.outputs[0].name == "outA"
        assert saw.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Sawtooth(amplitude=[1.0, 2.0], outputs=[("outA", None)])
