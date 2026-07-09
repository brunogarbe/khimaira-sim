import numpy as np
import pytest
from khimsim import System, Simulator, Ramp
from khimsim.auxiliar import check_signal_similarity

def test_ramp_default_params():
        t_final = 5.0
        t_sample = 0.01

        # Verify constructor defaults
        ramp = Ramp()

        # Assert the class variables
        assert np.allclose(ramp.slope, [1.0])
        assert np.allclose(ramp.start_time, [0.0])
        assert np.allclose(ramp.initial_value, [0.0])
        assert ramp.num_outputs == 1

        # Assert the values
        assert np.allclose(ramp.output(0.0), [0.0])
        assert np.allclose(ramp.output(2.5), [2.5])

        sys = System()
        sys.add(ramp)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = t_ref

        # Assert the simulation
        assert check_signal_similarity(res.t, res[ramp[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

# =====================================================================================================================
def test_ramp_scalar():
        t_final = 3.0
        t_sample = 0.01

        # Verify scalar configuration
        ramp = Ramp(slope=2.0, start_time=1.0, initial_value=-0.5)

        # Assert the class variables
        assert np.allclose(ramp.slope, [2.0])
        assert np.allclose(ramp.start_time, [1.0])
        assert np.allclose(ramp.initial_value, [-0.5])
        assert ramp.num_outputs == 1

        # Assert the values
        assert np.allclose(ramp.output(0.0), [-0.5])
        assert np.allclose(ramp.output(1.0), [-0.5])
        assert np.allclose(ramp.output(2.0), [1.5])

        sys = System()
        sys.add(ramp)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.where(t_ref < 1.0, -0.5, -0.5 + 2.0 * (t_ref - 1.0))

        # Assert the simulation
        assert check_signal_similarity(res.t, res[ramp[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_ramp_vector():
        t_final = 2.0
        t_sample = 0.01

        # Verify vector configuration
        ramp = Ramp(
                slope=[1.0, -2.0],
                start_time=[0.5, 1.0],
                initial_value=[0.0, 1.5]
        )

        # Assert the class variables
        assert np.allclose(ramp.slope, [1.0, -2.0])
        assert np.allclose(ramp.start_time, [0.5, 1.0])
        assert np.allclose(ramp.initial_value, [0.0, 1.5])
        assert ramp.num_outputs == 2

        # Assert the values
        assert np.allclose(ramp.output(0.0), [0.0, 1.5])
        assert np.allclose(ramp.output(0.7), [0.2, 1.5])
        assert np.allclose(ramp.output(1.5), [1.0, 0.5])

        sys = System()
        sys.add(ramp)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        
        # Assert the simulation
        # Port 0
        y_ref0 = np.where(t_ref < 0.5, 0.0, 1.0 * (t_ref - 0.5))
        assert check_signal_similarity(res.t, res[ramp[0]], t_ref, y_ref0)

        # Port 1
        y_ref1 = np.where(t_ref < 1.0, 1.5, 1.5 - 2.0 * (t_ref - 1.0))
        assert check_signal_similarity(res.t, res[ramp[1]], t_ref, y_ref1)

def test_ramp_invalid_inputs():
        # Length mismatch between iterables
        with pytest.raises(ValueError):
                Ramp(slope=[1.0, 2.0], start_time=[1.0])

        # Wrong types
        with pytest.raises(TypeError):
                Ramp(slope="invalid")

def test_ramp_outputs_validation():
        # Valid outputs list matching num_outputs
        ramp = Ramp(slope=[1.0, 2.0], outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert ramp.num_outputs == 2
        assert ramp.outputs[0].name == "outA"
        assert ramp.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Ramp(slope=[1.0, 2.0], outputs=[("outA", None)])
