import numpy as np
from .core import Block, Clock, PeriodicClock, ListClock

class Constant(Block):
    """
    Constant output block.
    """
    def __init__(self, value=1.0, name=None):
        self.value = np.atleast_1d(value).astype(float)
        super().__init__(
            num_inputs=0,
            num_outputs=len(self.value),
            name=name,
            outputs=[(f"y{i}", None) for i in range(len(self.value))],
        )

    def output(self, t):
        return self.value


class FromFile(Block):
    """
    Reads signal data from a text file and interpolates values at the current time.
    File format: columns separated by space, tab, or comma.
    First column is time, subsequent columns are output values.
    """
    def __init__(self, filepath, initial_value=0.0, name=None):
        data = np.loadtxt(filepath)
        if data.ndim == 1:
            # If the file has a single row or is just a flat array, raise error
            raise ValueError("File data must contain at least two columns (time and at least one signal).")
            
        self.time_data = data[:, 0]
        self.val_data = data[:, 1:]
        if self.val_data.ndim == 1:
            self.val_data = self.val_data.reshape(-1, 1)
            
        num_out = self.val_data.shape[1]
        self.initial_value = np.atleast_1d(initial_value).astype(float)
        if len(self.initial_value) == 1 and num_out > 1:
            self.initial_value = np.repeat(self.initial_value, num_out)
            
        super().__init__(
            num_inputs=0,
            num_outputs=num_out,
            name=name,
            outputs=[(f"y{i}", None) for i in range(num_out)],
        )

    def output(self, t):
        if t < self.time_data[0]:
            return self.initial_value
            
        y = np.zeros(self.num_outputs)
        for i in range(self.num_outputs):
            y[i] = np.interp(t, self.time_data, self.val_data[:, i])
        return y


class Ramp(Block):
    """
    Generates a ramp signal starting at a specified time.
    """
    def __init__(self, slope=1.0, start_time=0.0, initial_value=0.0, name=None):
        self.slope = slope
        self.start_time = start_time
        self.initial_value = initial_value
        super().__init__(
            num_inputs=0,
            num_outputs=1,
            name=name,
            outputs=[("y", None)],
        )

    def output(self, t):
        if t < self.start_time:
            return np.array([self.initial_value], dtype=float)
        return np.array([self.initial_value + self.slope * (t - self.start_time)], dtype=float)


class Sine(Block):
    """
    Generates a sine wave.
    y = amplitude * sin(frequency * t + phase) + bias
    """
    def __init__(self, amplitude=1.0, frequency=1.0, phase=0.0, bias=0.0, name=None):
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase
        self.bias = bias
        super().__init__(
            num_inputs=0,
            num_outputs=1,
            name=name,
            outputs=[("y", None)],
        )

    def output(self, t):
        return np.array([self.amplitude * np.sin(self.frequency * t + self.phase) + self.bias], dtype=float)


class Step(Block):
    """
    Generates a step signal.

    step_time is fixed and known ahead of time, so the discontinuity is
    scheduled with a one-shot ListClock rather than left for the adaptive
    solver to step over blindly. output() is unchanged -- the clock only
    forces solve_ivp to stop exactly at step_time.
    """
    def __init__(self, step_time=1.0, initial_value=0.0, final_value=1.0, name=None):
        self.step_time = step_time
        self.initial_value = initial_value
        self.final_value = final_value
        super().__init__(
            num_inputs=0,
            num_outputs=1,
            name=name,
            outputs=[("y", None)],
        )
        self.clock = ListClock(times=[step_time], name=f"{self.name}_clock")
        self.clock.bind(self)

    def update(self, t):
        pass  # no state to update; only here so the clock tick is legal

    def output(self, t):
        val = self.final_value if t >= self.step_time else self.initial_value
        return np.array([val], dtype=float)


class Repeating(Block):
    """
    Generates a repeating sequence by periodic modulo lookup.
    """
    def __init__(self, times=(0.0, 1.0), values=(0.0, 1.0), name=None):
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
            
        num_out = self.values.shape[1]
        super().__init__(
            num_inputs=0,
            num_outputs=num_out,
            name=name,
            outputs=[(f"y{i}", None) for i in range(num_out)],
        )

    def output(self, t):
        if t < self.times[0]:
            return self.values[0]
            
        t_rel = (t - self.times[0]) % self.period
        t_lookup = self.times[0] + t_rel
        
        y = np.zeros(self.num_outputs)
        for i in range(self.num_outputs):
            y[i] = np.interp(t_lookup, self.times, self.values[:, i])
        return y


class Random(Block):
    """
    Generates discrete random (Gaussian) noise updated at clock ticks.
    """
    def __init__(self, mean=0.0, std=1.0, period=0.1, clock=None, seed=None, name=None):
        self.mean = mean
        self.std = std
        self.rng = np.random.default_rng(seed)
        
        super().__init__(
            num_inputs=0,
            num_outputs=1,
            num_discrete=1,
            clock=clock,
            name=name,
            outputs=[("y", None)],
        )
        
        if self.clock is None:
            self.clock = PeriodicClock(period=period, start=0.0, name=f"{self.name}_clock")
        self.clock.bind(self)
        
        self.y_hold = np.array([self.rng.normal(self.mean, self.std)], dtype=float)

    def output(self, t):
        return self.y_hold

    def update(self, t):
        self.y_hold = np.array([self.rng.normal(self.mean, self.std)], dtype=float)


class _PulseEdgeClock(Clock):
    """
    Ticks at both edges of a periodic pulse (rising, then falling, each
    cycle) so Region splitting in the Simulator stops solve_ivp exactly at
    every transition instead of letting the adaptive stepper step over it.
    Both edges are fixed constants known ahead of time (Pulse has no
    input), so a Clock is sufficient here -- no event/root-finding needed.
    """
    def __init__(self, period, duty_cycle, phase_delay=0.0, name=None):
        super().__init__()
        self.period = period
        self.offsets = [0.0, duty_cycle * period]
        self.phase_delay = phase_delay
        self.name = name or f"PulseClock_{id(self) % 10000}"
        self.counter = 0

    def next_tick(self):
        self.counter += 1

    def actual_tick(self) -> float:
        n = len(self.offsets)
        cycle, phase = divmod(self.counter, n)
        return self.phase_delay + cycle * self.period + self.offsets[phase]

    def end(self):
        return False


class Pulse(Block):
    """
    Generates a periodic pulse train.

    period, duty_cycle and phase_delay are all fixed at construction, so
    both edges of every pulse are known in advance -- a _PulseEdgeClock
    schedules exact stops at them instead of leaving the adaptive solver
    to blur or (for narrow pulses) miss them entirely. output() is
    unchanged; the clock only sharpens *when* the solver stops. No clock
    is needed when duty_cycle is at or beyond the (0, 1) bounds, since the
    output is then a constant (always off, or always on) with no edges.
    """
    def __init__(self, period=2.0, duty_cycle=0.5, amplitude=1.0, phase_delay=0.0, name=None):
        self.period = period
        self.duty_cycle = duty_cycle
        self.amplitude = amplitude
        self.phase_delay = phase_delay
        super().__init__(
            num_inputs=0,
            num_outputs=1,
            name=name,
            outputs=[("y", None)],
        )
        if 0.0 < duty_cycle < 1.0:
            self.clock = _PulseEdgeClock(period=period, duty_cycle=duty_cycle,
                                          phase_delay=phase_delay, name=f"{self.name}_clock")
            self.clock.bind(self)

    def update(self, t):
        pass  # no state to update; only here so the edge-clock ticks are legal

    def output(self, t):
        if t < self.phase_delay:
            return np.zeros(1, dtype=float)

        t_rel = (t - self.phase_delay) % self.period
        if t_rel < self.period * self.duty_cycle:
            return np.array([self.amplitude], dtype=float)
        return np.zeros(1, dtype=float)


class Equation(Block):
    """
    Outputs a signal defined by an arbitrary callable equation of time t.
    """
    def __init__(self, func, num_outputs=1, name=None):
        self.func = func
        super().__init__(
            num_inputs=0,
            num_outputs=num_outputs,
            name=name,
            outputs=[(f"y{i}", None) for i in range(num_outputs)],
        )

    def output(self, t):
        val = self.func(t)
        return np.atleast_1d(val).astype(float)
