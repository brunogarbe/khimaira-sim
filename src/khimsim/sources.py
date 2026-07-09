import numpy as np
from typing import Any
from .core import Block, Clock, PeriodicClock, ListClock

__all__ = ['Constant', 'Equation', 'FromFile', 'Pulse', 'Ramp', 'Random', 'Repeating', 'Sine', 'Step', 'Square', 'Triangular', 'Sawtooth', 'Chirp', 'BandLimitedWhiteNoise', 'RepeatingStair']

from collections.abc import Callable, Iterable

def is_iterable_of_floats(obj) -> bool:
        """Checks if an object is an iterable containing only float or integer values.

        Args:
                obj: The object to verify.

        Returns:
                True if the object is an Iterable and all its elements are floats or
                integers, and it is not a string. Otherwise False.
        """
        if not isinstance(obj, Iterable) or isinstance(obj, str):
                return False
        return all(isinstance(x, (float, int)) for x in obj)


def is_iterable_iterable_of_floats(obj, n: int) -> bool:
        """Checks if an object is an iterable of iterables, each containing exactly n floats/integers.

        Args:
                obj: The object to verify.
                n: The expected length of each inner iterable.

        Returns:
                True if all conditions are met, otherwise False.
        """
        if not isinstance(obj, Iterable) or isinstance(obj, str):
                return False
        obj_list = list(obj)
        if len(obj_list) == 0:
                return False
        for sub in obj_list:
                if not isinstance(sub, Iterable) or isinstance(sub, str):
                        return False
                sub_list = list(sub)
                if len(sub_list) != n:
                        return False
                if not all(isinstance(x, (float, int)) for x in sub_list):
                        return False
        return True


class Constant(Block):
        """Constant output signal block.

        Attributes:
                value (np.ndarray): The constant value(s) of the output signals.
        """
        def __init__(
                self,
                value: float | Iterable[float] = 1.0,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Constant block.

                Args:
                        value: The constant output value(s). Can be a float, an iterable of floats,
                                or a numpy array.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If `value` is not a float, iterable of floats, or numpy array.
                        ValueError: If `outputs` length does not match the dimensions of `value`.
                """
                if isinstance(value, (float, int)):
                        num_outputs = 1
                        self.value = np.array([float(value)], dtype=float)
                elif is_iterable_of_floats(value):
                        self.value = np.array([float(v) for v in value], dtype=float)
                        num_outputs = len(self.value)
                elif isinstance(value, np.ndarray):
                        self.value = np.atleast_1d(value).astype(float)
                        num_outputs = len(self.value)
                else:
                        raise TypeError("value must be a float, an iterable of floats, or a numpy array")

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

        def output(self, t):
                """Returns the constant output at the current time.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the constant value(s).
                """
                return self.value


class Step(Block):
        """Step input block.

        Generates a step signal supporting single/multiple output ports and single/multiple
        step time transitions per port. The step times are fixed at construction, so the
        transitions are scheduled exactly with a one-shot ListClock.

        Attributes:
                step_time (float | Iterable[float]): The time transition(s) where the step(s) occur.
                step_value (float | Iterable[float] | Iterable[Iterable[float]]): The value(s) of the step(s).
                initial_value (float | Iterable[float] | None): The initial value(s) of the output before any step.
                port_times (list[list[float]]): Time transitions for each output port.
                port_values (list[list[float]]): Value transitions (including initial value) for each output port.
                clock (ListClock): The bound clock scheduling transition events.
        """

        def __init__(
                self,
                step_time:      float | Iterable[float] = 0.0,
                step_value:     float | Iterable[float] | Iterable[Iterable[float]] = 1.0,
                initial_value:  float | Iterable[float] | None = None,
                name:           str | None = None,
                outputs:        list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Step block.

                Args:
                        step_time: The transition time(s). Can be a float or an iterable of floats.
                        step_value: The step value(s). Can be a float, iterable of floats, or iterable of iterables.
                        initial_value: The initial output value(s) before transition. Defaults to 0.0.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If parameter types do not match the expected specifications.
                        ValueError: If length or size mismatches occur between parameters.
                """
                self.step_time = step_time
                self.step_value = step_value
                self.initial_value = initial_value

                # Parse step_time
                if isinstance(step_time, (float, int)):
                        times_list = [float(step_time)]
                        is_times_single = True
                elif is_iterable_of_floats(step_time):
                        times_list = [float(t) for t in step_time]
                        is_times_single = False
                else:
                        raise TypeError("step_time must be a float or an iterable of floats")

                num_step_changes = len(times_list)

                # Parse step_value and determine num_outputs:
                if is_times_single:
                        if isinstance(step_value, (float, int)):
                                num_outputs = 1
                                values_list = [[float(step_value)]]
                        elif is_iterable_of_floats(step_value):
                                num_outputs = len(list(step_value))
                                values_list = [[float(v) for v in step_value]]
                        elif isinstance(step_value, Iterable) and not isinstance(step_value, str):
                                val_list = list(step_value)
                                if len(val_list) == 1 and is_iterable_of_floats(val_list[0]):
                                        num_outputs = len(list(val_list[0]))
                                        values_list = [[float(v) for v in val_list[0]]]
                                else:
                                        raise ValueError("Invalid combination of step_time and step_value")
                        else:
                                raise TypeError("step_value must be a float, an iterable of floats, or an iterable of iterables of floats")
                else:
                        if not isinstance(step_value, Iterable) or isinstance(step_value, str):
                                raise TypeError("step_value must be an iterable of the same length as step_time")
                        val_list = list(step_value)
                        if len(val_list) != num_step_changes:
                                raise ValueError("The length of step_time and step_value must be the same")

                        if is_iterable_of_floats(val_list):
                                num_outputs = 1
                                values_list = [[float(v)] for v in val_list]
                        else:
                                if len(val_list) > 0 and isinstance(val_list[0], Iterable) and not isinstance(val_list[0], str):
                                        n = len(list(val_list[0]))
                                        if is_iterable_iterable_of_floats(val_list, n):
                                                num_outputs = n
                                                values_list = [[float(x) for x in sub] for sub in val_list]
                                        else:
                                                raise ValueError("All elements of step_value must be iterables of the same length containing floats")
                                else:
                                        raise TypeError("step_value must be an iterable of floats or an iterable of iterables of floats")

                # Parse initial_value
                if initial_value is None:
                        if num_outputs == 1:
                                initial_values_list = [0.0]
                        else:
                                initial_values_list = [0.0] * num_outputs
                else:
                        if isinstance(initial_value, (float, int)):
                                initial_values_list = [float(initial_value)] * num_outputs
                        elif is_iterable_of_floats(initial_value):
                                initial_values_list = [float(v) for v in initial_value]
                                if len(initial_values_list) != num_outputs:
                                        raise ValueError("The length of initial_value must match num_outputs")
                        else:
                                raise TypeError("initial_value must be a float, an iterable of floats, or None")

                # Check the output ports
                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                # Sort times and corresponding values
                sorted_pairs = sorted(zip(times_list, values_list), key=lambda x: x[0])
                sorted_times = [p[0] for p in sorted_pairs]
                sorted_values = [p[1] for p in sorted_pairs]

                self.port_times = []
                self.port_values = []
                all_clock_times = set()

                for i in range(num_outputs):
                        self.port_times.append(sorted_times)

                        vals_i = [initial_values_list[i]]
                        for j in range(len(sorted_times)):
                                vals_i.append(sorted_values[j][i])
                        self.port_values.append(vals_i)

                for t in sorted_times:
                        all_clock_times.add(t)

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

                clock_times = sorted(list(all_clock_times))
                if clock_times:
                        self.clock = ListClock(times=clock_times, name=f"{self.name}_clock")
                        self.clock.bind(self)

        def output(self, t):
                """Returns the step output values at the current simulation time.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the computed step value(s) at time `t`.
                """
                if not self.port_times or not self.port_times[0]:
                        return np.array([self.port_values[i][0] for i in range(self.num_outputs)], dtype=float)

                times = self.port_times[0]
                idx = 0
                for tj in times:
                        if t >= tj:
                                idx += 1
                        else:
                                break

                out = np.array([self.port_values[i][idx] for i in range(self.num_outputs)], dtype=float)
                return out


class Sine(Block):
        """Sine wave generator block.

        Generates one or more sine waves of the form:
            y = amplitude * sin(frequency * t + phase) + bias

        Attributes:
                amplitude (np.ndarray): The amplitude of each sine wave output.
                frequency (np.ndarray): The frequency (rad/s) of each sine wave.
                phase (np.ndarray): The phase offset (rad) of each sine wave.
                bias (np.ndarray): The bias/offset value of each sine wave.
        """
        def __init__(
                self,
                amplitude: float | Iterable[float] = 1.0,
                frequency: float | Iterable[float] = 1.0,
                phase: float | Iterable[float] = 0.0,
                bias: float | Iterable[float] = 0.0,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Sine wave block.

                Args:
                        amplitude: The sine amplitude(s). Can be a float or an iterable of floats.
                        frequency: The sine frequency/frequencies. Can be a float or an iterable of floats.
                        phase: The phase offset(s). Can be a float or an iterable of floats.
                        bias: The bias offset(s). Can be a float or an iterable of floats.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If parameters are not float, iterables of floats, or numpy arrays.
                        ValueError: If there is a length mismatch between multiple iterable parameters,
                                or if the length of `outputs` does not match `num_outputs`.
                """
                # Determine num_outputs based on lengths of iterable arguments
                lengths = []
                for val in (amplitude, frequency, phase, bias):
                        if is_iterable_of_floats(val):
                                lengths.append(len(list(val)))
                        elif isinstance(val, np.ndarray):
                                lengths.append(len(val))

                if len(lengths) > 0:
                        if not all(l == lengths[0] for l in lengths):
                                raise ValueError("All iterable arguments of Sine must have the same length")
                        num_outputs = lengths[0]
                else:
                        num_outputs = 1

                def expand_val(val, num):
                        if isinstance(val, (float, int)):
                                return np.full(num, float(val))
                        elif is_iterable_of_floats(val):
                                return np.array([float(x) for x in val])
                        elif isinstance(val, np.ndarray):
                                return val.astype(float)
                        else:
                                raise TypeError("Arguments must be floats, iterables of floats, or numpy arrays")

                self.amplitude = expand_val(amplitude, num_outputs)
                self.frequency = expand_val(frequency, num_outputs)
                self.phase = expand_val(phase, num_outputs)
                self.bias = expand_val(bias, num_outputs)

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        if num_outputs == 1:
                                resolved_outputs = [("y", None)]
                        else:
                                resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

        def output(self, t):
                """Calculates and returns the sine wave output(s) at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the computed sine wave value(s).
                """
                return self.amplitude * np.sin(self.frequency * t + self.phase) + self.bias


class FromFile(Block):
        """Reads signal data from a text file and interpolates values at the current time.

        The file format should have columns separated by space, tab, or comma.
        The first column must be time, and subsequent columns are output signal values.

        Attributes:
                filepath (str): Path to the loaded text file.
                time_data (np.ndarray): The time array loaded from the first column.
                val_data (np.ndarray): The output signal array loaded from the remaining columns.
                initial_value (np.ndarray): The initial value(s) before the file's start time.
        """
        def __init__(
                self,
                filepath: str,
                initial_value: float | Iterable[float] | None = None,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the FromFile block.

                Args:
                        filepath: Path to the text file containing columns of data.
                        initial_value: Optional initial value(s) before the start time.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        ValueError: If the file data contains fewer than two columns,
                                if the length of `initial_value` does not match `num_outputs`,
                                or if the length of `outputs` does not match `num_outputs`.
                        TypeError: If `initial_value` is not a float, iterable of floats, or None.
                """
                self.filepath = filepath
                data = np.loadtxt(filepath)
                if data.ndim == 1:
                        # If the file has a single row or is just a flat array, raise error
                        raise ValueError("File data must contain at least two columns (time and at least one signal).")

                self.time_data = data[:, 0]
                self.val_data = data[:, 1:]
                if self.val_data.ndim == 1:
                        self.val_data = self.val_data.reshape(-1, 1)

                num_outputs = self.val_data.shape[1]

                if initial_value is None:
                        self.initial_value = np.zeros(num_outputs, dtype=float)
                elif isinstance(initial_value, (float, int)):
                        self.initial_value = np.full(num_outputs, float(initial_value))
                elif is_iterable_of_floats(initial_value):
                        self.initial_value = np.array([float(v) for v in initial_value])
                        if len(self.initial_value) != num_outputs:
                                raise ValueError("The length of initial_value must match num_outputs")
                elif isinstance(initial_value, np.ndarray):
                        self.initial_value = np.atleast_1d(initial_value).astype(float)
                        if len(self.initial_value) != num_outputs:
                                raise ValueError("The length of initial_value must match num_outputs")
                else:
                        raise TypeError("initial_value must be a float, an iterable of floats, or None")

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

        def output(self, t):
                """Calculates and returns the interpolated values at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the interpolated output values.
                """
                if t < self.time_data[0]:
                        return self.initial_value

                y = np.zeros(self.num_outputs)
                for i in range(self.num_outputs):
                        y[i] = np.interp(t, self.time_data, self.val_data[:, i])
                return y


class Ramp(Block):
        """Generates a ramp signal starting at a specified time.

        Supports multi-dimensional output ports if any parameter is a vector.

        Attributes:
                slope (np.ndarray): The slope of the ramp(s).
                start_time (np.ndarray): The starting time(s) of the ramp(s).
                initial_value (np.ndarray): The initial value(s) before the start time.
        """
        def __init__(
                self,
                slope: float | Iterable[float] = 1.0,
                start_time: float | Iterable[float] = 0.0,
                initial_value: float | Iterable[float] = 0.0,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Ramp block.

                Args:
                        slope: The slope(s) of the ramp. Can be a float or an iterable of floats.
                        start_time: The starting time(s) of the ramp. Can be a float or an iterable of floats.
                        initial_value: The initial output value(s) before the start time. Can be a float or an iterable of floats.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If parameters are not float, iterables of floats, or numpy arrays.
                        ValueError: If there is a length mismatch between multiple iterable parameters,
                                or if the length of `outputs` does not match `num_outputs`.
                """
                # Determine num_outputs based on lengths of iterable arguments
                lengths = []
                for val in (slope, start_time, initial_value):
                        if is_iterable_of_floats(val):
                                lengths.append(len(list(val)))
                        elif isinstance(val, np.ndarray):
                                lengths.append(len(val))

                if len(lengths) > 0:
                        if not all(l == lengths[0] for l in lengths):
                                raise ValueError("All iterable arguments of Ramp must have the same length")
                        num_outputs = lengths[0]
                else:
                        num_outputs = 1

                def expand_val(val, num):
                        if isinstance(val, (float, int)):
                                return np.full(num, float(val))
                        elif is_iterable_of_floats(val):
                                return np.array([float(x) for x in val])
                        elif isinstance(val, np.ndarray):
                                return val.astype(float)
                        else:
                                raise TypeError("Arguments must be floats, iterables of floats, or numpy arrays")

                self.slope = expand_val(slope, num_outputs)
                self.start_time = expand_val(start_time, num_outputs)
                self.initial_value = expand_val(initial_value, num_outputs)

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        if num_outputs == 1:
                                resolved_outputs = [("y", None)]
                        else:
                                resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

        def output(self, t):
                """Calculates and returns the ramp output(s) at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the computed ramp value(s).
                """
                mask = t < self.start_time
                val = self.initial_value + self.slope * (t - self.start_time)
                val[mask] = self.initial_value[mask]
                return val









class Repeating(Block):
        """Generates a repeating sequence by periodic modulo lookup.

        Attributes:
                times (np.ndarray): The time points defining the sequence period.
                values (np.ndarray): The output signal values at the corresponding time points.
                period (float): The sequence period length.
        """
        def __init__(
                self,
                times: Iterable[float] = (0.0, 1.0),
                values: Iterable[float] | Iterable[Iterable[float]] = (0.0, 1.0),
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Repeating block.

                Args:
                        times: The time points of the sequence period.
                        values: The values corresponding to each time point.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        ValueError: If there are fewer than two points in `times`,
                                if `times` does not define a positive period,
                                if the length of `times` and `values` do not match,
                                or if the length of `outputs` does not match `num_outputs`.
                """
                self.times = np.asarray(times, dtype=float)
                self.values = np.asarray(values, dtype=float)

                if len(self.times) < 2:
                        raise ValueError("Repeating sequence requires at least two points in time.")

                self.period = self.times[-1] - self.times[0]
                if self.period <= 0:
                        raise ValueError("Ending time must be greater than starting time to define a period.")

                if self.values.ndim == 1:
                        self.values = self.values.reshape(-1, 1)

                if len(self.times) != len(self.values):
                        raise ValueError("The length of times and values must match.")

                num_outputs = self.values.shape[1]

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

        def output(self, t):
                """Calculates and returns the periodic lookup value at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the interpolated periodic value(s).
                """
                if t < self.times[0]:
                        return self.values[0]

                t_rel = (t - self.times[0]) % self.period
                t_lookup = self.times[0] + t_rel

                y = np.zeros(self.num_outputs)
                for i in range(self.num_outputs):
                        y[i] = np.interp(t_lookup, self.times, self.values[:, i])
                return y


class Random(Block):
        """Generates discrete random (Gaussian) noise updated at clock ticks.

        Attributes:
                mean (np.ndarray): The mean value(s) of the normal distribution.
                std (np.ndarray): The standard deviation(s) of the normal distribution.
                rng (np.random.Generator): The random number generator instance.
                y_hold (np.ndarray): The current state/output value of the random noise.
        """
        def __init__(
                self,
                mean: float | Iterable[float] = 0.0,
                std: float | Iterable[float] = 1.0,
                period: float = 0.1,
                clock: Clock | None = None,
                seed: int | None = None,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Random noise block.

                Args:
                        mean: The mean value(s) of the Gaussian noise.
                        std: The standard deviation(s) of the Gaussian noise.
                        period: The update period if no clock is supplied.
                        clock: Optional custom Clock to schedule updates.
                        seed: Optional seed for the random number generator.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If parameters are not float, iterables of floats, or numpy arrays.
                        ValueError: If there is a length mismatch between mean and std,
                                or if the length of `outputs` does not match `num_outputs`.
                """
                # Determine num_outputs based on lengths of iterable arguments
                lengths = []
                for val in (mean, std):
                        if is_iterable_of_floats(val):
                                lengths.append(len(list(val)))
                        elif isinstance(val, np.ndarray):
                                lengths.append(len(val))

                if len(lengths) > 0:
                        if not all(l == lengths[0] for l in lengths):
                                raise ValueError("All iterable arguments of Random must have the same length")
                        num_outputs = lengths[0]
                else:
                        num_outputs = 1

                def expand_val(val, num):
                        if isinstance(val, (float, int)):
                                return np.full(num, float(val))
                        elif is_iterable_of_floats(val):
                                return np.array([float(x) for x in val])
                        elif isinstance(val, np.ndarray):
                                return val.astype(float)
                        else:
                                raise TypeError("Arguments must be floats, iterables of floats, or numpy arrays")

                self.mean = expand_val(mean, num_outputs)
                self.std = expand_val(std, num_outputs)
                self.rng = np.random.default_rng(seed)

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        if num_outputs == 1:
                                resolved_outputs = [("y", None)]
                        else:
                                resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        num_discrete=num_outputs,
                        clock=clock,
                        name=name,
                        outputs=resolved_outputs,
                )

                if self.clock is None:
                        self.clock = PeriodicClock(period=period, start=0.0, name=f"{self.name}_clock")
                self.clock.bind(self)

                self.y_hold = self.rng.normal(self.mean, self.std)

        def output(self, t):
                """Returns the current held random noise value.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the current random noise values.
                """
                return self.y_hold

        def update(self, t):
                """Updates the held random noise state by sampling from the normal distribution.

                Args:
                        t: The current simulation time.
                """
                self.y_hold = self.rng.normal(self.mean, self.std)


class _PulseEdgeClock(Clock):
        """Ticks at both edges of a periodic pulse (rising, then falling, each cycle).

        Allows Region splitting in the Simulator to stop solve_ivp exactly at
        every transition instead of letting the adaptive stepper step over it.

        Attributes:
                period (float): The pulse period.
                offsets (list[float]): Offsets representing the rising and falling edges.
                phase_delay (float): The phase delay offset.
                name (str): Name of the clock.
                counter (int): Current tick counter.
        """
        def __init__(self, period, duty_cycle, phase_delay=0.0, name=None):
                """Initializes the Pulse edge clock.

                Args:
                        period: The pulse period.
                        duty_cycle: The pulse duty cycle.
                        phase_delay: The pulse phase delay.
                        name: Optional clock name.
                """
                super().__init__()
                self.period = period
                self.offsets = [0.0, duty_cycle * period]
                self.phase_delay = phase_delay
                self.name = name or f"PulseClock_{id(self) % 10000}"
                self.counter = 0

        def next_tick(self):
                """Advances the clock's tick counter."""
                self.counter += 1

        def actual_tick(self) -> float:
                """Calculates and returns the timestamp of the current tick.

                Returns:
                        The timestamp of the current tick.
                """
                n = len(self.offsets)
                cycle, phase = divmod(self.counter, n)
                return self.phase_delay + cycle * self.period + self.offsets[phase]

        def end(self):
                """Returns whether the clock has finished scheduling ticks.

                Returns:
                        Always False (infinite periodic clock).
                """
                return False


class Pulse(Block):
        """Generates a periodic pulse train.

        period, duty_cycle and phase_delay are all fixed at construction, so
        both edges of every pulse are known in advance. A _PulseEdgeClock
        schedules exact stops at them.

        Attributes:
                period (float): The pulse period.
                duty_cycle (float): The pulse duty cycle.
                phase_delay (float): The pulse phase delay.
                amplitude (np.ndarray): The pulse amplitude(s).
                clock (_PulseEdgeClock): Bound edge-clock if duty_cycle is between (0, 1).
        """
        def __init__(
                self,
                period: float = 2.0,
                duty_cycle: float = 0.5,
                amplitude: float | Iterable[float] = 1.0,
                phase_delay: float = 0.0,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Pulse block.

                Args:
                        period: The period of the pulse.
                        duty_cycle: The duty cycle of the pulse.
                        amplitude: The amplitude(s) of the pulse.
                        phase_delay: The phase delay of the pulse.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If `amplitude` is not a float, iterable of floats, or numpy array.
                        ValueError: If the length of `outputs` does not match `num_outputs`.
                """
                if isinstance(amplitude, (float, int)):
                        self.amplitude = np.array([float(amplitude)], dtype=float)
                        num_outputs = 1
                elif is_iterable_of_floats(amplitude):
                        self.amplitude = np.array([float(a) for a in amplitude], dtype=float)
                        num_outputs = len(self.amplitude)
                elif isinstance(amplitude, np.ndarray):
                        self.amplitude = np.atleast_1d(amplitude).astype(float)
                        num_outputs = len(self.amplitude)
                else:
                        raise TypeError("amplitude must be a float, an iterable of floats, or a numpy array")

                self.period = period
                self.duty_cycle = duty_cycle
                self.phase_delay = phase_delay

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        if num_outputs == 1:
                                resolved_outputs = [("y", None)]
                        else:
                                resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

                if 0.0 < duty_cycle < 1.0:
                        self.clock = _PulseEdgeClock(period=period, duty_cycle=duty_cycle,
                                                                                  phase_delay=phase_delay, name=f"{self.name}_clock")
                        self.clock.bind(self)

        def update(self, t):
                """Dummy update method required by bound Clock transitions.

                Args:
                        t: The current simulation time.
                """
                pass  # no state to update; only here so the edge-clock ticks are legal

        def output(self, t):
                """Calculates and returns the pulse output at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the computed pulse value(s).
                """
                if t < self.phase_delay:
                        return np.zeros(self.num_outputs, dtype=float)

                t_rel = (t - self.phase_delay) % self.period
                if t_rel < self.period * self.duty_cycle:
                        return self.amplitude
                return np.zeros(self.num_outputs, dtype=float)


class Equation(Block):
        """Outputs a signal defined by an arbitrary callable equation of time t.

        Attributes:
                func (Callable[[float], float | Iterable[float]]): The callable equation.
        """
        def __init__(
                self,
                func: Callable[[float], float | Iterable[float]],
                num_outputs: int = 1,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Equation block.

                Args:
                        func: The callable function mapping time `t` to output value(s).
                        num_outputs: The number of outputs generated by the function.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        ValueError: If the length of `outputs` does not match `num_outputs`.
                """
                self.func = func

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

        def output(self, t):
                """Calculates and returns the equation output at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the evaluated equation values.
                """
                val = self.func(t)
                return np.atleast_1d(val).astype(float)


class Square(Block):
        """Generates a periodic square wave.

        Attributes:
                period (float): The wave period.
                duty_cycle (float): The wave duty cycle (fraction of period when wave is high).
                phase_delay (float): Phase delay in seconds.
                amplitude (np.ndarray): Amplitude of each square wave output.
                bias (np.ndarray): Bias/offset of each square wave output.
                clock (_PulseEdgeClock): Bound edge-clock if duty_cycle is between (0, 1).
        """
        def __init__(
                self,
                period: float = 2.0,
                duty_cycle: float = 0.5,
                amplitude: float | Iterable[float] = 1.0,
                phase_delay: float = 0.0,
                bias: float | Iterable[float] = 0.0,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Square wave block.

                Args:
                        period: Period of the wave.
                        duty_cycle: Duty cycle of the wave (0 to 1).
                        amplitude: Amplitude of the wave. Can be a float or an iterable of floats.
                        phase_delay: Phase delay in seconds.
                        bias: Bias offset of the wave. Can be a float or an iterable of floats.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If amplitude/bias are not float, iterable, or numpy array.
                        ValueError: If there is a length mismatch between iterable amplitude/bias,
                                or if the length of `outputs` does not match `num_outputs`.
                """
                lengths = []
                for val in (amplitude, bias):
                        if is_iterable_of_floats(val):
                                lengths.append(len(list(val)))
                        elif isinstance(val, np.ndarray):
                                lengths.append(len(val))

                if len(lengths) > 0:
                        if not all(l == lengths[0] for l in lengths):
                                raise ValueError("All iterable arguments of Square must have the same length")
                        num_outputs = lengths[0]
                else:
                        num_outputs = 1

                def expand_val(val, num):
                        if isinstance(val, (float, int)):
                                return np.full(num, float(val))
                        elif is_iterable_of_floats(val):
                                return np.array([float(x) for x in val])
                        elif isinstance(val, np.ndarray):
                                return val.astype(float)
                        else:
                                raise TypeError("Arguments must be floats, iterables of floats, or numpy arrays")

                self.amplitude = expand_val(amplitude, num_outputs)
                self.bias = expand_val(bias, num_outputs)
                self.period = period
                self.duty_cycle = duty_cycle
                self.phase_delay = phase_delay

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        if num_outputs == 1:
                                resolved_outputs = [("y", None)]
                        else:
                                resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

                if 0.0 < duty_cycle < 1.0:
                        self.clock = _PulseEdgeClock(period=period, duty_cycle=duty_cycle,
                                                                                  phase_delay=phase_delay, name=f"{self.name}_clock")
                        self.clock.bind(self)

        def update(self, t):
                """Dummy update method required by bound Clock transitions.

                Args:
                        t: The current simulation time.
                """
                pass

        def output(self, t):
                """Calculates and returns the square wave output at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the computed square wave value(s).
                """
                if t < self.phase_delay:
                        return self.bias - self.amplitude

                t_rel = (t - self.phase_delay) % self.period
                if t_rel < self.period * self.duty_cycle:
                        return self.bias + self.amplitude
                return self.bias - self.amplitude


class Triangular(Block):
        """Generates a periodic triangular wave.

        Attributes:
                period (float): The wave period.
                phase_delay (float): Phase delay in seconds.
                width (float): Duty cycle / rising width fraction of the triangle (0 to 1).
                amplitude (np.ndarray): Amplitude of each triangular wave output.
                bias (np.ndarray): Bias/offset of each triangular wave output.
                clock (_PulseEdgeClock): Bound edge-clock if width is between (0, 1).
        """
        def __init__(
                self,
                period: float = 2.0,
                amplitude: float | Iterable[float] = 1.0,
                phase_delay: float = 0.0,
                bias: float | Iterable[float] = 0.0,
                width: float = 0.5,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Triangular wave block.

                Args:
                        period: Period of the wave.
                        amplitude: Amplitude of the wave. Can be a float or an iterable of floats.
                        phase_delay: Phase delay in seconds.
                        bias: Bias offset of the wave. Can be a float or an iterable of floats.
                        width: Rise duration fraction of period (0.5 is symmetric triangle).
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If amplitude/bias are not float, iterable, or numpy array.
                        ValueError: If there is a length mismatch between iterable amplitude/bias,
                                or if the length of `outputs` does not match `num_outputs`.
                """
                lengths = []
                for val in (amplitude, bias):
                        if is_iterable_of_floats(val):
                                lengths.append(len(list(val)))
                        elif isinstance(val, np.ndarray):
                                lengths.append(len(val))

                if len(lengths) > 0:
                        if not all(l == lengths[0] for l in lengths):
                                raise ValueError("All iterable arguments of Triangular must have the same length")
                        num_outputs = lengths[0]
                else:
                        num_outputs = 1

                def expand_val(val, num):
                        if isinstance(val, (float, int)):
                                return np.full(num, float(val))
                        elif is_iterable_of_floats(val):
                                return np.array([float(x) for x in val])
                        elif isinstance(val, np.ndarray):
                                return val.astype(float)
                        else:
                                raise TypeError("Arguments must be floats, iterables of floats, or numpy arrays")

                self.amplitude = expand_val(amplitude, num_outputs)
                self.bias = expand_val(bias, num_outputs)
                self.period = period
                self.phase_delay = phase_delay
                self.width = width

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        if num_outputs == 1:
                                resolved_outputs = [("y", None)]
                        else:
                                resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

                if 0.0 < width < 1.0:
                        self.clock = _PulseEdgeClock(period=period, duty_cycle=width,
                                                                                  phase_delay=phase_delay, name=f"{self.name}_clock")
                        self.clock.bind(self)

        def update(self, t):
                """Dummy update method required by bound Clock transitions.

                Args:
                        t: The current simulation time.
                """
                pass

        def output(self, t):
                """Calculates and returns the triangular wave output at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the computed triangular wave value(s).
                """
                if t < self.phase_delay:
                        return self.bias - self.amplitude

                t_rel = (t - self.phase_delay) % self.period
                w = self.width
                if w <= 0.0:
                        return self.bias + self.amplitude - 2 * self.amplitude * (t_rel / self.period)
                elif w >= 1.0:
                        return self.bias - self.amplitude + 2 * self.amplitude * (t_rel / self.period)
                else:
                        t_switch = self.period * w
                        if t_rel < t_switch:
                                return self.bias - self.amplitude + 2 * self.amplitude * (t_rel / t_switch)
                        else:
                                return self.bias + self.amplitude - 2 * self.amplitude * ((t_rel - t_switch) / (self.period - t_switch))


class Sawtooth(Block):
        """Generates a periodic sawtooth wave.

        Attributes:
                period (float): The wave period.
                phase_delay (float): Phase delay in seconds.
                width (float): Duty cycle / rising width fraction of the sawtooth (0 to 1).
                amplitude (np.ndarray): Amplitude of each sawtooth wave output.
                bias (np.ndarray): Bias/offset of each sawtooth wave output.
                clock (_PulseEdgeClock): Bound edge-clock if width is between (0, 1).
        """
        def __init__(
                self,
                period: float = 2.0,
                amplitude: float | Iterable[float] = 1.0,
                phase_delay: float = 0.0,
                bias: float | Iterable[float] = 0.0,
                width: float = 1.0,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Sawtooth wave block.

                Args:
                        period: Period of the wave.
                        amplitude: Amplitude of the wave. Can be a float or an iterable of floats.
                        phase_delay: Phase delay in seconds.
                        bias: Bias offset of the wave. Can be a float or an iterable of floats.
                        width: Rise duration fraction of period (1.0 is standard rising sawtooth).
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If amplitude/bias are not float, iterable, or numpy array.
                        ValueError: If there is a length mismatch between iterable amplitude/bias,
                                or if the length of `outputs` does not match `num_outputs`.
                """
                lengths = []
                for val in (amplitude, bias):
                        if is_iterable_of_floats(val):
                                lengths.append(len(list(val)))
                        elif isinstance(val, np.ndarray):
                                lengths.append(len(val))

                if len(lengths) > 0:
                        if not all(l == lengths[0] for l in lengths):
                                raise ValueError("All iterable arguments of Sawtooth must have the same length")
                        num_outputs = lengths[0]
                else:
                        num_outputs = 1

                def expand_val(val, num):
                        if isinstance(val, (float, int)):
                                return np.full(num, float(val))
                        elif is_iterable_of_floats(val):
                                return np.array([float(x) for x in val])
                        elif isinstance(val, np.ndarray):
                                return val.astype(float)
                        else:
                                raise TypeError("Arguments must be floats, iterables of floats, or numpy arrays")

                self.amplitude = expand_val(amplitude, num_outputs)
                self.bias = expand_val(bias, num_outputs)
                self.period = period
                self.phase_delay = phase_delay
                self.width = width

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        if num_outputs == 1:
                                resolved_outputs = [("y", None)]
                        else:
                                resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

                if 0.0 < width < 1.0:
                        self.clock = _PulseEdgeClock(period=period, duty_cycle=width,
                                                                                  phase_delay=phase_delay, name=f"{self.name}_clock")
                        self.clock.bind(self)
                elif width == 1.0 or width == 0.0:
                        self.clock = PeriodicClock(period=period, start=phase_delay, name=f"{self.name}_clock")
                        self.clock.bind(self)

        def update(self, t):
                """Dummy update method required by bound Clock transitions.

                Args:
                        t: The current simulation time.
                """
                pass

        def output(self, t):
                """Calculates and returns the sawtooth wave output at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the computed sawtooth wave value(s).
                """
                if t < self.phase_delay:
                        return self.bias - self.amplitude

                t_rel = (t - self.phase_delay) % self.period
                w = self.width
                if w <= 0.0:
                        return self.bias + self.amplitude - 2 * self.amplitude * (t_rel / self.period)
                elif w >= 1.0:
                        return self.bias - self.amplitude + 2 * self.amplitude * (t_rel / self.period)
                else:
                        t_switch = self.period * w
                        if t_rel < t_switch:
                                return self.bias - self.amplitude + 2 * self.amplitude * (t_rel / t_switch)
                        else:
                                return self.bias + self.amplitude - 2 * self.amplitude * ((t_rel - t_switch) / (self.period - t_switch))


class Chirp(Block):
        """Generates a frequency sweep (chirp) signal.

        theta(t) = 2 * pi * (f0 * t + 0.5 * (f1 - f0) / t1 * t^2) + phase
        y = amplitude * sin(theta(t)) + bias

        Attributes:
                f0 (float): Start frequency in Hz.
                f1 (float): End frequency in Hz.
                t1 (float): Sweep time in seconds.
                amplitude (np.ndarray): Amplitude of each chirp output.
                phase (np.ndarray): Initial phase offset of each chirp output in radians.
                bias (np.ndarray): Bias/offset of each chirp output.
        """
        def __init__(
                self,
                f0: float = 0.0,
                f1: float = 10.0,
                t1: float = 10.0,
                amplitude: float | Iterable[float] = 1.0,
                phase: float | Iterable[float] = 0.0,
                bias: float | Iterable[float] = 0.0,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Chirp block.

                Args:
                        f0: Start frequency in Hz.
                        f1: End frequency in Hz.
                        t1: Sweep time in seconds.
                        amplitude: Amplitude(s) of the chirp. Can be a float or an iterable of floats.
                        phase: Initial phase offset(s) in radians. Can be a float or an iterable of floats.
                        bias: Bias offset(s) of the chirp. Can be a float or an iterable of floats.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If amplitude/phase/bias are not float, iterable, or numpy array.
                        ValueError: If there is a length mismatch between iterable amplitude/phase/bias,
                                or if the length of `outputs` does not match `num_outputs`.
                """
                lengths = []
                for val in (amplitude, phase, bias):
                        if is_iterable_of_floats(val):
                                lengths.append(len(list(val)))
                        elif isinstance(val, np.ndarray):
                                lengths.append(len(val))

                if len(lengths) > 0:
                        if not all(l == lengths[0] for l in lengths):
                                raise ValueError("All iterable arguments of Chirp must have the same length")
                        num_outputs = lengths[0]
                else:
                        num_outputs = 1

                def expand_val(val, num):
                        if isinstance(val, (float, int)):
                                return np.full(num, float(val))
                        elif is_iterable_of_floats(val):
                                return np.array([float(x) for x in val])
                        elif isinstance(val, np.ndarray):
                                return val.astype(float)
                        else:
                                raise TypeError("Arguments must be floats, iterables of floats, or numpy arrays")

                self.amplitude = expand_val(amplitude, num_outputs)
                self.phase = expand_val(phase, num_outputs)
                self.bias = expand_val(bias, num_outputs)
                self.f0 = f0
                self.f1 = f1
                self.t1 = t1

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        if num_outputs == 1:
                                resolved_outputs = [("y", None)]
                        else:
                                resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

        def output(self, t):
                """Calculates and returns the chirp output at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the computed chirp value(s).
                """
                theta = 2.0 * np.pi * (self.f0 * t + 0.5 * (self.f1 - self.f0) / self.t1 * t**2) + self.phase
                return self.amplitude * np.sin(theta) + self.bias


class _StairClock(Clock):
        """Ticks at transition times of a repeating sequence staircase.

        Attributes:
                durations (np.ndarray): The durations of each staircase level.
                period (float): Total period of one sequence cycle.
                offsets (np.ndarray): Transition times within one period cycle.
                name (str): Name of the clock.
                counter (int): Current tick counter.
        """
        def __init__(self, durations, name=None):
                """Initializes the Stair Clock.

                Args:
                        durations: The durations of each level.
                        name: Optional clock name.
                """
                super().__init__()
                self.durations = np.asarray(durations, dtype=float)
                self.period = np.sum(self.durations)
                self.offsets = np.concatenate([[0.0], np.cumsum(self.durations)[:-1]])
                self.name = name or f"StairClock_{id(self) % 10000}"
                self.counter = 0

        def next_tick(self):
                """Advances the clock's tick counter."""
                self.counter += 1

        def actual_tick(self) -> float:
                """Calculates and returns the timestamp of the current tick.

                Returns:
                        The timestamp of the current tick.
                """
                n = len(self.offsets)
                cycle, phase = divmod(self.counter, n)
                return cycle * self.period + self.offsets[phase]

        def end(self):
                """Returns whether the clock has finished scheduling ticks.

                Returns:
                        Always False (infinite periodic clock).
                """
                return False


class RepeatingStair(Block):
        """Generates a repeating sequence staircase.

        Attributes:
                durations (np.ndarray): Durations of each staircase level.
                values (np.ndarray): Values of the staircase at each level.
                period (float): Total period of one sequence cycle.
                offsets (np.ndarray): Transition times within one period cycle.
                clock (_StairClock): Bound stair clock scheduling transitions.
        """
        def __init__(
                self,
                durations: Iterable[float] = (1.0, 1.0),
                values: Iterable[float] | Iterable[Iterable[float]] = (0.0, 1.0),
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the RepeatingStair block.

                Args:
                        durations: The durations of each level.
                        values: The values corresponding to each level.
                        name: Optional block name.
                        outputs: Optional output port specs.

                Raises:
                        ValueError: If length of durations and values do not match,
                                or if duration sum is not positive,
                                or if outputs length does not match num_outputs.
                """
                self.durations = np.asarray(durations, dtype=float)
                self.values = np.asarray(values, dtype=float)

                if self.values.ndim == 1:
                        self.values = self.values.reshape(-1, 1)

                if len(self.durations) != len(self.values):
                        raise ValueError("The length of durations and values must match.")

                self.period = np.sum(self.durations)
                if self.period <= 0.0:
                        raise ValueError("The sum of durations must be greater than zero.")

                self.offsets = np.concatenate([[0.0], np.cumsum(self.durations)[:-1]])
                num_outputs = self.values.shape[1]

                if outputs is not None:
                        if len(outputs) != num_outputs:
                                raise ValueError(f"Length of outputs ({len(outputs)}) does not match num_outputs ({num_outputs})")
                        resolved_outputs = outputs
                else:
                        resolved_outputs = [(f"y{i}", None) for i in range(num_outputs)]

                super().__init__(
                        num_inputs=0,
                        num_outputs=num_outputs,
                        name=name,
                        outputs=resolved_outputs,
                )

                self.clock = _StairClock(durations=self.durations, name=f"{self.name}_clock")
                self.clock.bind(self)

        def update(self, t):
                """Dummy update method required by bound Clock transitions.

                Args:
                        t: The current simulation time.
                """
                pass

        def output(self, t):
                """Calculates and returns the staircase output at time t.

                Args:
                        t: The current simulation time.

                Returns:
                        A numpy array containing the computed staircase value(s).
                """
                t_rel = t % self.period
                idx = 0
                for tj in self.offsets:
                        if t_rel >= tj - 1e-9:
                                idx += 1
                        else:
                                break
                active_idx = idx - 1
                return self.values[active_idx]


class BandLimitedWhiteNoise(Random):
        """Generates band limited white noise with specified PSD and sample time.

        Attributes:
                psd (np.ndarray): Power Spectral Density / Noise power of the noise.
                sample_time (float): Correlation / sample time of the noise.
        """
        def __init__(
                self,
                psd: float | Iterable[float] = 0.1,
                sample_time: float = 0.1,
                seed: int | None = None,
                name: str | None = None,
                outputs: list[tuple[str, Any]] | None = None,
        ):
                """Initializes the Band Limited White Noise block.

                Args:
                        psd: Power Spectral Density. Can be a float or an iterable of floats.
                        sample_time: Correlation / sample time.
                        seed: Optional seed for the random number generator.
                        name: Optional block name.
                        outputs: Optional output port configuration specs.

                Raises:
                        TypeError: If `psd` is not a float, iterable of floats, or numpy array.
                """
                if isinstance(psd, (float, int)):
                        self.psd = np.array([float(psd)])
                        num_outputs = 1
                elif is_iterable_of_floats(psd):
                        self.psd = np.array([float(p) for p in psd])
                        num_outputs = len(self.psd)
                elif isinstance(psd, np.ndarray):
                        self.psd = np.atleast_1d(psd).astype(float)
                        num_outputs = len(self.psd)
                else:
                        raise TypeError("psd must be a float, an iterable of floats, or a numpy array")

                self.sample_time = sample_time
                std_noise = np.sqrt(self.psd / sample_time)

                super().__init__(
                        mean=0.0,
                        std=std_noise,
                        period=sample_time,
                        seed=seed,
                        name=name,
                        outputs=outputs,
                )
