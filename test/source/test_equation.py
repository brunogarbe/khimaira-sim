import numpy as np
import pytest
from khimsim import System, Simulator, Equation
from khimsim.auxiliar import check_signal_similarity

def test_equation_default_params():
        t_final = 5.0
        t_sample = 0.01

        # Verify constructor defaults
        func = lambda t: 2.0 * t
        eq = Equation(func=func)

        # Assert the class variables
        assert eq.func == func
        assert eq.num_outputs == 1

        # Assert the values
        assert np.allclose(eq.output(0.0), [0.0])
        assert np.allclose(eq.output(2.5), [5.0])

        sys = System()
        sys.add(eq)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = 2.0 * t_ref

        # Assert the simulation
        assert check_signal_similarity(res.t, res[eq[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

# =====================================================================================================================
def test_equation_scalar():
        t_final = 3.0
        t_sample = 0.01

        # Verify scalar configuration with sine equation
        func = lambda t: np.sin(t)
        eq = Equation(func=func, num_outputs=1)

        # Assert the class variables
        assert eq.func == func
        assert eq.num_outputs == 1

        # Assert the values
        assert np.allclose(eq.output(0.0), [0.0])
        assert np.allclose(eq.output(np.pi / 2), [1.0])

        sys = System()
        sys.add(eq)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.sin(t_ref)

        # Assert the simulation
        assert check_signal_similarity(res.t, res[eq[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_equation_vector():
        t_final = 2.0
        t_sample = 0.01

        # Verify vector configuration: returns multiple signals
        func = lambda t: [2.0 * t, t**2]
        eq = Equation(func=func, num_outputs=2)

        # Assert the class variables
        assert eq.func == func
        assert eq.num_outputs == 2

        # Assert the values
        assert np.allclose(eq.output(0.0), [0.0, 0.0])
        assert np.allclose(eq.output(2.0), [4.0, 4.0])

        sys = System()
        sys.add(eq)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        
        # Assert the simulation
        # Port 0
        y_ref0 = 2.0 * t_ref
        assert check_signal_similarity(res.t, res[eq[0]], t_ref, y_ref0)

        # Port 1
        y_ref1 = t_ref**2
        assert check_signal_similarity(res.t, res[eq[1]], t_ref, y_ref1)

def test_equation_outputs_validation():
        # Valid outputs list matching num_outputs
        func = lambda t: [t, -t]
        eq = Equation(func=func, num_outputs=2, outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert eq.num_outputs == 2
        assert eq.outputs[0].name == "outA"
        assert eq.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Equation(func=func, num_outputs=2, outputs=[("outA", None)])
