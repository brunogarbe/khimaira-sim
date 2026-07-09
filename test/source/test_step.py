import numpy as np
import pytest
from khimsim import System, Simulator, Step
from khimsim.auxiliar import check_signal_similarity

def generate_step_signal(step_time, step_value, dt, t_end=None, initial_value=0.0):
        """
        Generates a step (staircase) signal array.
        """
        # Ensure input is iterable or sequence for zip/looping
        times = list(step_time) if isinstance(step_time, (list, tuple, np.ndarray)) else [step_time]
        vals = list(step_value) if isinstance(step_value, (list, tuple, np.ndarray)) else [step_value]

        if len(times) != len(vals):
                raise ValueError("step_time and step_value must have the same length.")

        # Determine the end time if not provided
        if t_end is None:
                t_end = max(times) * 1.2 if max(times) > 0 else 10.0

        # Create the time array
        t = np.arange(0, t_end + dt, dt)

        # Initialize the output array with initial_value
        y = np.full_like(t, initial_value)

        # Apply the step values using boolean indexing
        for time_point, value in zip(times, vals):
                y[t >= time_point] = value

        return t, y

# =====================================================================================================================
def test_step_default_params():
        t_final = 5.0
        t_sample = 0.01

        # Verify constructor defaults
        step = Step()

        # Assert the class variables
        assert step.step_time == 0.0
        assert step.step_value == 1.0
        assert step.initial_value is None
        assert step.num_outputs == 1

        # Assert the values
        assert np.allclose(step.output(0.0), [1.0])
        assert np.allclose(step.output(t_final), [1.0])

        sys = System()
        sys.add(step)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref, y_ref = generate_step_signal(
                step_time=[0.0],
                step_value=[1.0],
                dt=t_sample,
                t_end=t_final,
                initial_value=0.0
        )

        # Assert the simulation
        assert check_signal_similarity(res.t, res[step[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

# =====================================================================================================================
def test_step_scalar_simulation():
        t_final = 3.0
        t_sample = 0.01

        # Verify scalar configuration
        step = Step(step_time=1.5, step_value=3.5, initial_value=-2.0)

        # Assert the class variables
        assert step.step_time == 1.5
        assert step.step_value == 3.5
        assert step.initial_value == -2.0
        assert step.num_outputs == 1

        # Assert the values
        assert np.allclose(step.output(0.0), [-2.0])
        assert np.allclose(step.output(1.0), [-2.0])
        assert np.allclose(step.output(1.5), [3.5])
        assert np.allclose(step.output(t_final), [3.5])

        sys = System()
        sys.add(step)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref, y_ref = generate_step_signal(
                step_time=[1.5],
                step_value=[3.5],
                dt=t_sample,
                t_end=t_final,
                initial_value=-2.0
        )

        # Assert the simulation
        assert check_signal_similarity(res.t, res[step[0]], t_ref, y_ref, rtol=1e-5, atol=1e-8)

def test_step_single_time_multiple_values_simulation():
        t_final = 2.0
        t_sample = 0.01

        # Verify single step time with multiple outputs, default initial values (None)
        step = Step(step_time=1.0, step_value=[2.0, -1.0, 4.0], initial_value=None)

        # Assert the class variables
        assert step.step_time == 1.0
        assert step.step_value == [2.0, -1.0, 4.0]
        assert step.initial_value is None
        assert step.num_outputs == 3

        # Assert the values
        assert np.allclose(step.output(0.0), [0.0, 0.0, 0.0])
        assert np.allclose(step.output(1.0), [2.0, -1.0, 4.0])
        assert np.allclose(step.output(t_final), [2.0, -1.0, 4.0])

        sys = System()
        sys.add(step)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        # Assert the simulation
        # Port 0
        t_ref0, y_ref0 = generate_step_signal([1.0], [2.0], t_sample, t_final, 0.0)
        assert check_signal_similarity(res.t, res[step[0]], t_ref0, y_ref0)

        # Port 1
        t_ref1, y_ref1 = generate_step_signal([1.0], [-1.0], t_sample, t_final, 0.0)
        assert check_signal_similarity(res.t, res[step[1]], t_ref1, y_ref1)

        # Port 2
        t_ref2, y_ref2 = generate_step_signal([1.0], [4.0], t_sample, t_final, 0.0)
        assert check_signal_similarity(res.t, res[step[2]], t_ref2, y_ref2)

def test_step_single_time_multiple_values_scalar_init_simulation():
        t_final = 2.0
        t_sample = 0.01

        # Verify single step time with multiple outputs, scalar initial value
        step = Step(step_time=1.0, step_value=[2.0, -1.0, 4.0], initial_value=0.5)

        # Assert the class variables
        assert step.step_time == 1.0
        assert step.step_value == [2.0, -1.0, 4.0]
        assert step.initial_value == 0.5
        assert step.num_outputs == 3

        # Assert the values
        assert np.allclose(step.output(0.0), [0.5, 0.5, 0.5])
        assert np.allclose(step.output(1.0), [2.0, -1.0, 4.0])
        assert np.allclose(step.output(t_final), [2.0, -1.0, 4.0])

        sys = System()
        sys.add(step)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        # Assert the simulation
        # Port 0
        t_ref0, y_ref0 = generate_step_signal([1.0], [2.0], t_sample, t_final, 0.5)
        assert check_signal_similarity(res.t, res[step[0]], t_ref0, y_ref0)

        # Port 1
        t_ref1, y_ref1 = generate_step_signal([1.0], [-1.0], t_sample, t_final, 0.5)
        assert check_signal_similarity(res.t, res[step[1]], t_ref1, y_ref1)

        # Port 2
        t_ref2, y_ref2 = generate_step_signal([1.0], [4.0], t_sample, t_final, 0.5)
        assert check_signal_similarity(res.t, res[step[2]], t_ref2, y_ref2)

def test_step_single_time_multiple_values_list_init_simulation():
        t_final = 2.0
        t_sample = 0.01

        # Verify single step time with multiple outputs, list initial values
        step = Step(step_time=1.0, step_value=[2.0, -1.0, 4.0], initial_value=[0.1, 0.2, 0.3])

        # Assert the class variables
        assert step.step_time == 1.0
        assert step.step_value == [2.0, -1.0, 4.0]
        assert step.initial_value == [0.1, 0.2, 0.3]
        assert step.num_outputs == 3

        # Assert the values
        assert np.allclose(step.output(0.0), [0.1, 0.2, 0.3])
        assert np.allclose(step.output(1.0), [2.0, -1.0, 4.0])
        assert np.allclose(step.output(t_final), [2.0, -1.0, 4.0])

        sys = System()
        sys.add(step)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        # Assert the simulation
        # Port 0
        t_ref0, y_ref0 = generate_step_signal([1.0], [2.0], t_sample, t_final, 0.1)
        assert check_signal_similarity(res.t, res[step[0]], t_ref0, y_ref0)

        # Port 1
        t_ref1, y_ref1 = generate_step_signal([1.0], [-1.0], t_sample, t_final, 0.2)
        assert check_signal_similarity(res.t, res[step[1]], t_ref1, y_ref1)

        # Port 2
        t_ref2, y_ref2 = generate_step_signal([1.0], [4.0], t_sample, t_final, 0.3)
        assert check_signal_similarity(res.t, res[step[2]], t_ref2, y_ref2)

def test_step_multiple_times_single_value_simulation():
        t_final = 3.0
        t_sample = 0.01

        # Verify multiple step times with a single output
        step = Step(step_time=[1.0, 2.0], step_value=[3.0, 4.0], initial_value=0.0)

        # Assert the class variables
        assert step.step_time == [1.0, 2.0]
        assert step.step_value == [3.0, 4.0]
        assert step.initial_value == 0.0
        assert step.num_outputs == 1

        # Assert the values
        assert np.allclose(step.output(0.0), [0.0])
        assert np.allclose(step.output(1.0), [3.0])
        assert np.allclose(step.output(1.5), [3.0])
        assert np.allclose(step.output(2.0), [4.0])
        assert np.allclose(step.output(t_final), [4.0])

        sys = System()
        sys.add(step)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref, y_ref = generate_step_signal([1.0, 2.0], [3.0, 4.0], t_sample, t_final, 0.0)

        # Assert the simulation
        assert check_signal_similarity(res.t, res[step[0]], t_ref, y_ref)

def test_step_multiple_times_multiple_values_simulation():
        t_final = 3.0
        t_sample = 0.01

        # Verify multiple step times with multiple outputs
        step = Step(step_time=[1.0, 2.0], step_value=[[3.0, 5.0], [4.0, 6.0]], initial_value=[0.0, -1.0])

        # Assert the class variables
        assert step.step_time == [1.0, 2.0]
        assert step.step_value == [[3.0, 5.0], [4.0, 6.0]]
        assert step.initial_value == [0.0, -1.0]
        assert step.num_outputs == 2

        # Assert the values
        assert np.allclose(step.output(0.0), [0.0, -1.0])
        assert np.allclose(step.output(1.0), [3.0, 5.0])
        assert np.allclose(step.output(2.0), [4.0, 6.0])
        assert np.allclose(step.output(t_final), [4.0, 6.0])

        sys = System()
        sys.add(step)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        # Assert the simulation
        # Port 0: steps at 1.0 to 3.0, at 2.0 to 4.0, init 0.0
        t_ref0, y_ref0 = generate_step_signal([1.0, 2.0], [3.0, 4.0], t_sample, t_final, 0.0)
        assert check_signal_similarity(res.t, res[step[0]], t_ref0, y_ref0)

        # Port 1: steps at 1.0 to 5.0, at 2.0 to 6.0, init -1.0
        t_ref1, y_ref1 = generate_step_signal([1.0, 2.0], [5.0, 6.0], t_sample, t_final, -1.0)
        assert check_signal_similarity(res.t, res[step[1]], t_ref1, y_ref1)

def test_step_unsorted_times_simulation():
        t_final = 3.0
        t_sample = 0.01

        # Verify unsorted step times
        step = Step(step_time=[2.0, 1.0], step_value=[4.0, 3.0], initial_value=0.0)

        # Assert the class variables
        assert step.step_time == [2.0, 1.0]
        assert step.step_value == [4.0, 3.0]
        assert step.initial_value == 0.0
        assert step.num_outputs == 1

        # Assert the values
        assert np.allclose(step.output(0.0), [0.0])
        assert np.allclose(step.output(1.0), [3.0])
        assert np.allclose(step.output(1.5), [3.0])
        assert np.allclose(step.output(2.0), [4.0])
        assert np.allclose(step.output(t_final), [4.0])

        sys = System()
        sys.add(step)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        t_ref, y_ref = generate_step_signal([1.0, 2.0], [3.0, 4.0], t_sample, t_final, 0.0)

        # Assert the simulation
        assert check_signal_similarity(res.t, res[step[0]], t_ref, y_ref)

def test_step_invalid_inputs():
        # Length mismatch
        with pytest.raises(ValueError):
                Step(step_time=[1.0, 2.0], step_value=[3.0])

        # Wrong types
        with pytest.raises(TypeError):
                Step(step_time="invalid", step_value=1.0)

        with pytest.raises(TypeError):
                Step(step_time=1.0, step_value="invalid")

        # Wrong list elements type
        with pytest.raises(TypeError):
                Step(step_time=[1.0, "invalid"], step_value=[2.0, 3.0])

def test_step_outputs_validation():
        # Valid outputs list matching num_outputs
        step = Step(step_time=1.0, step_value=[2.0, 3.0], outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert step.num_outputs == 2
        assert step.outputs[0].name == "outA"
        assert step.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Step(step_time=1.0, step_value=[2.0, 3.0], outputs=[("outA", None)])
