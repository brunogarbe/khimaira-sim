import numpy as np
import pytest
from khimsim import System, Simulator, Constant
from khimsim.auxiliar import check_signal_similarity

def test_constant_default_params():
        t_final = 5.0
        t_sample = 0.1

        # Verify constructor defaults
        const = Constant()

        # Assert the class variables
        assert np.allclose(const.value, [1.0])
        assert const.num_outputs == 1

        # Assert the values
        assert np.allclose(const.output(0.0), [1.0])
        assert np.allclose(const.output(t_final), [1.0])

        sys = System()
        sys.add(const)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.ones_like(t_ref)

        # Assert the simulation
        assert check_signal_similarity(res.t, res[const[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

# =====================================================================================================================
def test_constant_scalar():
        t_final = 3.0
        t_sample = 0.01

        # Verify scalar configuration
        const = Constant(value=2.5)

        # Assert the class variables
        assert np.allclose(const.value, [2.5])
        assert const.num_outputs == 1

        # Assert the values
        assert np.allclose(const.output(0.0), [2.5])
        assert np.allclose(const.output(t_final), [2.5])

        sys = System()
        sys.add(const)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.full_like(t_ref, 2.5)

        # Assert the simulation
        assert check_signal_similarity(res.t, res[const[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_constant_vector():
        t_final = 2.0
        t_sample = 0.01

        # Verify vector configuration
        const = Constant(value=[1.0, 2.0, -3.5])

        # Assert the class variables
        assert np.allclose(const.value, [1.0, 2.0, -3.5])
        assert const.num_outputs == 3

        # Assert the values
        assert np.allclose(const.output(0.0), [1.0, 2.0, -3.5])
        assert np.allclose(const.output(t_final), [1.0, 2.0, -3.5])

        sys = System()
        sys.add(const)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        
        # Assert the simulation
        # Port 0
        y_ref0 = np.full_like(t_ref, 1.0)
        assert check_signal_similarity(res.t, res[const[0]], t_ref, y_ref0)

        # Port 1
        y_ref1 = np.full_like(t_ref, 2.0)
        assert check_signal_similarity(res.t, res[const[1]], t_ref, y_ref1)

        # Port 2
        y_ref2 = np.full_like(t_ref, -3.5)
        assert check_signal_similarity(res.t, res[const[2]], t_ref, y_ref2)

def test_constant_invalid_inputs():
        # Wrong types
        with pytest.raises(TypeError):
                Constant(value="invalid")

def test_constant_outputs_validation():
        # Valid outputs list matching num_outputs
        const = Constant(value=[1.0, 2.0], outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert const.num_outputs == 2
        assert const.outputs[0].name == "outA"
        assert const.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Constant(value=[1.0, 2.0], outputs=[("outA", None)])
