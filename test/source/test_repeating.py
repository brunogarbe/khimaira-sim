import numpy as np
import pytest
from khimsim import System, Simulator, Repeating
from khimsim.auxiliar import check_signal_similarity

def test_repeating_default_params():
        t_final = 5.0
        t_sample = 0.01

        # Verify constructor defaults
        rep = Repeating()

        # Assert the class variables
        assert np.allclose(rep.times, [0.0, 1.0])
        assert np.allclose(rep.values, [[0.0], [1.0]])
        assert rep.period == 1.0
        assert rep.num_outputs == 1

        # Assert the values
        assert np.allclose(rep.output(0.0), [0.0])
        assert np.allclose(rep.output(0.5), [0.5])
        assert np.allclose(rep.output(1.5), [0.5])

        sys = System()
        sys.add(rep)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = t_ref % 1.0

        # Assert the simulation
        assert check_signal_similarity(res.t, res[rep[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

# =====================================================================================================================
def test_repeating_scalar():
        t_final = 3.0
        t_sample = 0.01

        # Verify custom scalar repeating signal
        rep = Repeating(times=[0.0, 1.0, 2.0], values=[-1.0, 2.0, -1.0])

        # Assert the class variables
        assert np.allclose(rep.times, [0.0, 1.0, 2.0])
        assert np.allclose(rep.values, [[-1.0], [2.0], [-1.0]])
        assert rep.period == 2.0
        assert rep.num_outputs == 1

        # Assert the values
        assert np.allclose(rep.output(0.0), [-1.0])
        assert np.allclose(rep.output(0.5), [0.5])
        assert np.allclose(rep.output(1.0), [2.0])
        assert np.allclose(rep.output(1.5), [0.5])
        assert np.allclose(rep.output(2.5), [0.5])

        sys = System()
        sys.add(rep)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                t_rel = ti % 2.0
                y_ref[i] = np.interp(t_rel, [0.0, 1.0, 2.0], [-1.0, 2.0, -1.0])

        # Assert the simulation
        assert check_signal_similarity(res.t, res[rep[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_repeating_vector():
        t_final = 2.0
        t_sample = 0.01

        # Verify vector configuration
        # Columns in values represent outputs
        rep = Repeating(
                times=[0.0, 1.0],
                values=[[0.0, 10.0], [2.0, -10.0]]
        )

        # Assert the class variables
        assert np.allclose(rep.times, [0.0, 1.0])
        assert np.allclose(rep.values, [[0.0, 10.0], [2.0, -10.0]])
        assert rep.period == 1.0
        assert rep.num_outputs == 2

        # Assert the values
        assert np.allclose(rep.output(0.0), [0.0, 10.0])
        assert np.allclose(rep.output(0.5), [1.0, 0.0])
        assert np.allclose(rep.output(1.5), [1.0, 0.0])

        sys = System()
        sys.add(rep)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        
        # Assert the simulation
        # Port 0
        y_ref0 = 2.0 * (t_ref % 1.0)
        assert check_signal_similarity(res.t, res[rep[0]], t_ref, y_ref0)

        # Port 1
        y_ref1 = 10.0 - 20.0 * (t_ref % 1.0)
        assert check_signal_similarity(res.t, res[rep[1]], t_ref, y_ref1)

def test_repeating_invalid_inputs():
        # Length mismatch between times and values
        with pytest.raises(ValueError):
                Repeating(times=[0.0, 1.0, 2.0], values=[0.0, 1.0])

        # Less than two points
        with pytest.raises(ValueError):
                Repeating(times=[0.0], values=[0.0])

        # Ending time not greater
        with pytest.raises(ValueError):
                Repeating(times=[1.0, 0.0], values=[1.0, 2.0])

def test_repeating_outputs_validation():
        # Valid outputs list matching num_outputs
        rep = Repeating(times=[0.0, 1.0], values=[[0.0, 10.0], [2.0, -10.0]], outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert rep.num_outputs == 2
        assert rep.outputs[0].name == "outA"
        assert rep.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Repeating(times=[0.0, 1.0], values=[[0.0, 10.0], [2.0, -10.0]], outputs=[("outA", None)])
