import numpy as np
import pytest
from khimsim import System, Simulator, Chirp
from khimsim.auxiliar import check_signal_similarity

def test_chirp_default_params():
        t_final = 5.0
        t_sample = 0.01

        # Verify constructor defaults
        chirp = Chirp()

        # Assert class variables
        assert chirp.f0 == 0.0
        assert chirp.f1 == 10.0
        assert chirp.t1 == 10.0
        assert np.allclose(chirp.amplitude, [1.0])
        assert np.allclose(chirp.phase, [0.0])
        assert np.allclose(chirp.bias, [0.0])
        assert chirp.num_outputs == 1

        sys = System()
        sys.add(chirp)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                theta = 2.0 * np.pi * (0.0 * ti + 0.5 * (10.0 - 0.0) / 10.0 * ti**2)
                y_ref[i] = np.sin(theta)

        # Assert simulation
        assert check_signal_similarity(res.t, res[chirp[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_chirp_scalar():
        t_final = 2.0
        t_sample = 0.01

        # Verify custom frequency sweep parameters
        chirp = Chirp(f0=1.0, f1=5.0, t1=2.0, amplitude=2.0, phase=np.pi/4, bias=-0.5)

        sys = System()
        sys.add(chirp)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                theta = 2.0 * np.pi * (1.0 * ti + 0.5 * (5.0 - 1.0) / 2.0 * ti**2) + np.pi/4
                y_ref[i] = 2.0 * np.sin(theta) - 0.5

        assert check_signal_similarity(res.t, res[chirp[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_chirp_vector():
        t_final = 1.0
        t_sample = 0.01

        # Verify vector amplitude and bias configuration
        chirp = Chirp(f0=0.0, f1=2.0, t1=1.0, amplitude=[1.0, 3.0], phase=[0.0, np.pi/2], bias=[0.0, 1.0])

        assert chirp.num_outputs == 2

        sys = System()
        sys.add(chirp)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref0 = np.zeros_like(t_ref)
        y_ref1 = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                theta = 2.0 * np.pi * (0.5 * 2.0 * ti**2)
                y_ref0[i] = np.sin(theta)
                y_ref1[i] = 3.0 * np.sin(theta + np.pi/2) + 1.0

        assert check_signal_similarity(res.t, res[chirp[0]], t_ref, y_ref0)
        assert check_signal_similarity(res.t, res[chirp[1]], t_ref, y_ref1)

def test_chirp_invalid_inputs():
        # Type error in amplitude
        with pytest.raises(TypeError):
                Chirp(amplitude="bad")

        # Mismatch in iterable argument lengths
        with pytest.raises(ValueError):
                Chirp(amplitude=[1.0, 2.0], bias=[0.0])

def test_chirp_outputs_validation():
        # Valid outputs list matching num_outputs
        chirp = Chirp(amplitude=[1.0, 2.0], outputs=[("outA", None), ("outB", None)])

        # Assert class variables
        assert chirp.num_outputs == 2
        assert chirp.outputs[0].name == "outA"
        assert chirp.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Chirp(amplitude=[1.0, 2.0], outputs=[("outA", None)])
