import numpy as np
import pytest
from khimsim import System, Simulator, FromFile
from khimsim.auxiliar import check_signal_similarity

def test_from_file_scalar(tmp_path):
        t_final = 2.0
        t_sample = 0.01

        # Create temporary data file
        filepath = tmp_path / "data.txt"
        # Columns: t, y
        np.savetxt(filepath, np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 4.0]]))

        # Verify constructor with defaults
        ff = FromFile(filepath=str(filepath), initial_value=-1.0)

        # Assert the class variables
        assert ff.filepath == str(filepath)
        assert np.allclose(ff.initial_value, [-1.0])
        assert ff.num_outputs == 1

        # Assert the values (direct call)
        # Before file start time, should be initial_value
        assert np.allclose(ff.output(-0.5), [-1.0])
        # Interpolations
        assert np.allclose(ff.output(0.0), [1.0])
        assert np.allclose(ff.output(0.5), [1.5])
        assert np.allclose(ff.output(1.5), [3.0])

        sys = System()
        sys.add(ff)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        y_ref = np.interp(t_ref, [0.0, 1.0, 2.0], [1.0, 2.0, 4.0])

        # Assert the simulation
        assert check_signal_similarity(res.t, res[ff[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_from_file_vector(tmp_path):
        t_final = 1.0
        t_sample = 0.01

        # Create temporary data file with multiple signals
        filepath = tmp_path / "data_mult.txt"
        # Columns: t, y0, y1
        np.savetxt(filepath, np.array([[0.0, 0.0, 10.0], [1.0, 2.0, 20.0]]))

        # Verify constructor
        ff = FromFile(filepath=str(filepath), initial_value=[1.0, 2.0])

        # Assert the class variables
        assert ff.filepath == str(filepath)
        assert np.allclose(ff.initial_value, [1.0, 2.0])
        assert ff.num_outputs == 2

        # Assert the values
        assert np.allclose(ff.output(-0.1), [1.0, 2.0])
        assert np.allclose(ff.output(0.0), [0.0, 10.0])
        assert np.allclose(ff.output(0.5), [1.0, 15.0])

        sys = System()
        sys.add(ff)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref = np.arange(0, t_final + t_sample, t_sample)
        
        # Assert the simulation
        # Port 0
        y_ref0 = np.interp(t_ref, [0.0, 1.0], [0.0, 2.0])
        assert check_signal_similarity(res.t, res[ff[0]], t_ref, y_ref0)

        # Port 1
        y_ref1 = np.interp(t_ref, [0.0, 1.0], [10.0, 20.0])
        assert check_signal_similarity(res.t, res[ff[1]], t_ref, y_ref1)

def test_from_file_invalid_inputs(tmp_path):
        # Create a file with only 1 column (no signals)
        filepath = tmp_path / "bad.txt"
        np.savetxt(filepath, np.array([0.0, 1.0, 2.0]))

        with pytest.raises(ValueError):
                FromFile(filepath=str(filepath))

        # Initial value length mismatch
        filepath_ok = tmp_path / "ok.txt"
        np.savetxt(filepath_ok, np.array([[0.0, 1.0, 2.0], [1.0, 3.0, 4.0]]))
        with pytest.raises(ValueError):
                FromFile(filepath=str(filepath_ok), initial_value=[1.0])

        # Initial value bad type
        with pytest.raises(TypeError):
                FromFile(filepath=str(filepath_ok), initial_value="bad")

def test_from_file_outputs_validation(tmp_path):
        filepath = tmp_path / "data_out.txt"
        np.savetxt(filepath, np.array([[0.0, 1.0, 2.0], [1.0, 3.0, 4.0]]))

        # Valid outputs list matching num_outputs
        ff = FromFile(filepath=str(filepath), outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert ff.num_outputs == 2
        assert ff.outputs[0].name == "outA"
        assert ff.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                FromFile(filepath=str(filepath), outputs=[("outA", None)])
