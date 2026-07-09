import numpy as np
import pytest
from khimsim import System, Simulator, Triangular
from khimsim.auxiliar import check_signal_similarity

def test_triangular_default_params():
        t_final = 4.0
        t_sample = 0.01

        # Verify constructor defaults
        tri = Triangular()

        # Assert the class variables
        assert tri.period == 2.0
        assert tri.width == 0.5
        assert np.allclose(tri.amplitude, [1.0])
        assert tri.phase_delay == 0.0
        assert np.allclose(tri.bias, [0.0])
        assert tri.num_outputs == 1

        # Assert values
        assert np.allclose(tri.output(0.0), [-1.0])
        assert np.allclose(tri.output(1.0), [1.0])
        assert np.allclose(tri.output(2.0), [-1.0])

        sys = System()
        sys.add(tri)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                t_rel = ti % 2.0
                if t_rel < 1.0:
                        y_ref[i] = -1.0 + 2.0 * t_rel
                else:
                        y_ref[i] = 1.0 - 2.0 * (t_rel - 1.0)

        # Assert the simulation
        assert check_signal_similarity(res.t, res[tri[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_triangular_scalar():
        t_final = 3.0
        t_sample = 0.01

        # Verify custom width (asymmetrical triangle) and phase delay
        tri = Triangular(period=2.0, amplitude=2.0, phase_delay=0.5, bias=1.0, width=0.25)

        # Assert the class variables
        assert tri.period == 2.0
        assert tri.width == 0.25
        assert np.allclose(tri.amplitude, [2.0])
        assert tri.phase_delay == 0.5
        assert np.allclose(tri.bias, [1.0])

        # Assert values
        assert np.allclose(tri.output(0.0), [-1.0]) # before phase_delay: bias - amplitude
        assert np.allclose(tri.output(0.5), [-1.0]) # start of cycle: bias - amplitude = -1.0
        assert np.allclose(tri.output(1.0), [3.0])  # peak (phase_delay + period * width = 0.5 + 0.5 = 1.0): bias + amplitude = 3.0
        assert np.allclose(tri.output(2.5), [-1.0]) # end of cycle (phase_delay + period = 2.5): bias - amplitude = -1.0

        sys = System()
        sys.add(tri)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                if ti < 0.5:
                        y_ref[i] = -1.0
                else:
                        t_rel = (ti - 0.5) % 2.0
                        if t_rel < 0.5:
                                y_ref[i] = -1.0 + 4.0 * (t_rel / 0.5)
                        else:
                                y_ref[i] = 3.0 - 4.0 * ((t_rel - 0.5) / 1.5)

        assert check_signal_similarity(res.t, res[tri[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_triangular_vector():
        t_final = 2.0
        t_sample = 0.01

        # Verify vector amplitude and bias configuration
        tri = Triangular(period=2.0, amplitude=[1.0, 5.0], phase_delay=0.0, bias=[0.0, 10.0])

        # Assert the class variables
        assert tri.num_outputs == 2

        sys = System()
        sys.add(tri)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref0 = np.zeros_like(t_ref)
        y_ref1 = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                t_rel = ti % 2.0
                # port 0
                if t_rel < 1.0:
                        y_ref0[i] = -1.0 + 2.0 * t_rel
                else:
                        y_ref0[i] = 1.0 - 2.0 * (t_rel - 1.0)
                # port 1
                if t_rel < 1.0:
                        y_ref1[i] = 5.0 + 10.0 * t_rel # range 5.0 to 15.0
                else:
                        y_ref1[i] = 15.0 - 10.0 * (t_rel - 1.0)

        assert check_signal_similarity(res.t, res[tri[0]], t_ref, y_ref0)
        assert check_signal_similarity(res.t, res[tri[1]], t_ref, y_ref1)

def test_triangular_invalid_inputs():
        # Type error in amplitude
        with pytest.raises(TypeError):
                Triangular(amplitude="bad")

        # Mismatch in iterable argument lengths
        with pytest.raises(ValueError):
                Triangular(amplitude=[1.0, 2.0], bias=[0.0])

def test_triangular_outputs_validation():
        # Valid outputs list matching num_outputs
        tri = Triangular(amplitude=[1.0, 2.0], outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert tri.num_outputs == 2
        assert tri.outputs[0].name == "outA"
        assert tri.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Triangular(amplitude=[1.0, 2.0], outputs=[("outA", None)])
