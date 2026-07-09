import numpy as np
import pytest
from khimsim import System, Simulator, RepeatingStair
from khimsim.auxiliar import check_signal_similarity

def test_repeating_stair_default_params():
        t_final = 3.0
        t_sample = 0.01

        # Verify constructor defaults
        stair = RepeatingStair()

        # Assert class variables
        assert np.allclose(stair.durations, [1.0, 1.0])
        assert np.allclose(stair.values, [[0.0], [1.0]])
        assert stair.period == 2.0
        assert stair.num_outputs == 1

        # Assert values
        assert np.allclose(stair.output(0.0), [0.0])
        assert np.allclose(stair.output(0.5), [0.0])
        assert np.allclose(stair.output(1.0), [1.0])
        assert np.allclose(stair.output(1.5), [1.0])
        assert np.allclose(stair.output(2.0), [0.0])

        sys = System()
        sys.add(stair)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                t_rel = ti % 2.0
                y_ref[i] = 0.0 if t_rel < 1.0 - 1e-9 else 1.0

        # Assert simulation
        assert check_signal_similarity(res.t, res[stair[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_repeating_stair_scalar():
        t_final = 5.0
        t_sample = 0.01

        # Custom durations and values
        stair = RepeatingStair(durations=[1.0, 2.0, 1.0], values=[5.0, 6.0, 7.0])

        assert np.allclose(stair.durations, [1.0, 2.0, 1.0])
        assert np.allclose(stair.values, [[5.0], [6.0], [7.0]])
        assert stair.period == 4.0

        sys = System()
        sys.add(stair)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                t_rel = ti % 4.0
                if t_rel < 1.0 - 1e-9:
                        y_ref[i] = 5.0
                elif t_rel < 3.0 - 1e-9:
                        y_ref[i] = 6.0
                else:
                        y_ref[i] = 7.0

        assert check_signal_similarity(res.t, res[stair[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_repeating_stair_vector():
        t_final = 3.0
        t_sample = 0.01

        # Vector output (multiple output ports)
        stair = RepeatingStair(durations=[1.0, 1.0], values=[[1.0, 10.0], [2.0, 20.0]])

        assert stair.num_outputs == 2

        sys = System()
        sys.add(stair)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref0 = np.zeros_like(t_ref)
        y_ref1 = np.zeros_like(t_ref)
        for i, ti in enumerate(t_ref):
                t_rel = ti % 2.0
                if t_rel < 1.0 - 1e-9:
                        y_ref0[i] = 1.0
                        y_ref1[i] = 10.0
                else:
                        y_ref0[i] = 2.0
                        y_ref1[i] = 20.0

        assert check_signal_similarity(res.t, res[stair[0]], t_ref, y_ref0)
        assert check_signal_similarity(res.t, res[stair[1]], t_ref, y_ref1)

def test_repeating_stair_invalid_inputs():
        # Mismatched durations and values
        with pytest.raises(ValueError):
                RepeatingStair(durations=[1.0, 2.0], values=[1.0, 2.0, 3.0])

        # Sum of durations <= 0
        with pytest.raises(ValueError):
                RepeatingStair(durations=[0.0, 0.0], values=[1.0, 2.0])

def test_repeating_stair_outputs_validation():
        # Valid outputs list matching num_outputs
        stair = RepeatingStair(durations=[1.0, 1.0], values=[[1.0, 10.0], [2.0, 20.0]], outputs=[("outA", None), ("outB", None)])

        # Assert class variables
        assert stair.num_outputs == 2
        assert stair.outputs[0].name == "outA"
        assert stair.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                RepeatingStair(durations=[1.0, 1.0], values=[[1.0, 10.0], [2.0, 20.0]], outputs=[("outA", None)])
