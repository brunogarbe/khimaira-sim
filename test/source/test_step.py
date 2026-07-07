import pytest
import numpy as np
from khimsim import System, Simulator, Step
from khimsim.auxiliar import check_signal_similirarity

def generate_step_signal(step_times, step_values, dt, t_end=None):
        """
        Generates a step (staircase) signal array.

        Parameters:
        - step_times: list or array of times when the signal changes value.
        - step_values: list or array of the absolute values the signal jumps to at each step_time.
        - dt: the time resolution (step size) for the time array 't'.
        - t_end: the final time for the array. If None, it adds a 10% buffer after the last step.
        - plot: boolean, if True, plots the result using matplotlib.

        Returns:
        - t: numpy array of time points.
        - y: numpy array of the step signal values.
        """
        if len(step_times) != len(step_values):
                raise ValueError("step_times and step_values must have the same length.")

        # Determine the end time if not provided
        if t_end is None:
                t_end = max(step_times) * 1.2 if max(step_times) > 0 else 10.0

        # Create the time array
        t = np.arange(0, t_end + dt, dt)

        # Initialize the output array (starting at 0)
        y = np.zeros_like(t)

        # Apply the step values using boolean indexing
        for time_point, value in zip(step_times, step_values):
                y[t >= time_point] = value

        return t, y

def test_step_default_params():
    # Verify constructor defaults: step_time=1.0, initial_value=0.0, final_value=1.0
    step = Step()
    assert step.step_time == 1.0
    assert step.initial_value == 0.0
    assert step.final_value == 1.0
    assert step.num_inputs == 0
    assert step.num_outputs == 1

# def test_step_output_direct():
#     step = Step(step_time=1.5, initial_value=-2.0, final_value=3.5)

#     # Test output before step_time
#     assert np.allclose(step.output(0.0), [-2.0])
#     assert np.allclose(step.output(1.499), [-2.0])

#     # Test output at and after step_time
#     assert np.allclose(step.output(1.5), [3.5])
#     assert np.allclose(step.output(2.0), [3.5])

def test_step_simulation():
        sys = System()
        step = Step(step_time=0.0, initial_value=0.0, final_value=1.0)
        sys.add(step)
        sys.compile()

        sim = Simulator(sys)
        t, y = sim.run(0.0, 5.0, dt_max=0.1)

        # The signal changes at seconds
        times = [0.0]

        # The absolute values the signal jumps to at those times
        values = [1.0]

        t_ref, y_ref = generate_step_signal(
                step_times=times,
                step_values=values,
                dt=0.01,
                t_end=5.0,
        )


        assert(check_signal_similirarity(t, y, t_ref, y_ref, rtol=1e-5, atol=1e-8))
