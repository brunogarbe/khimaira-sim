"""
FMU import (Functional Mock-up Interface) via the optional `fmpy` package.

Install the extra to use it:  pip install khimsim[fmu]   (or: pip install fmpy)

FMUs come in two flavors, each wrapped by its own block:

* FMUCoSimulation  -- the FMU carries its own solver and is advanced with
  doStep() at fixed communication points (a clocked, held-output block).
* FMUModelExchange -- the FMU exposes raw dynamics (continuous states and
  derivatives) and khimsim's solver integrates them like any other
  continuous block.
"""
import os
from ctypes import POINTER, c_double

import numpy as np
from .core import Block, PeriodicClock, StopSimulation
from ._logging import get_logger

__all__ = ['FMUCoSimulation', 'FMUModelExchange']

log = get_logger("fmu")

_FMPY_HINT = ("this feature requires the optional 'fmpy' package "
              "(pip install fmpy, or pip install khimsim[fmu])")

#: FMI variable types mapped to khimsim's (float) signal ports
_REAL_TYPES = {"Real", "Float64", "Float32"}


def _real_ptr(arr):
    """ctypes double* view of a contiguous float64 numpy array."""
    return arr.ctypes.data_as(POINTER(c_double))


class _FMURealAccess:
        """Shared Real-variable plumbing for the FMU blocks (expects
        self.md, self.fmu, self.name, self.start_values)."""

        def _get_reals(self, refs):
                if not refs:
                        return []
                if self.md.fmiVersion == "3.0":
                        return self.fmu.getFloat64(refs)
                return self.fmu.getReal(refs)

        def _set_reals(self, refs, values):
                if not refs:
                        return
                if self.md.fmiVersion == "3.0":
                        self.fmu.setFloat64(refs, values)
                else:
                        self.fmu.setReal(refs, values)

        def _apply_start_values(self):
                if not self.start_values:
                        return
                by_name = {v.name: v for v in self.md.modelVariables}
                refs, vals = [], []
                for var_name, value in self.start_values.items():
                        var = by_name.get(var_name)
                        if var is None:
                                raise KeyError(
                                        f"{self.name}: FMU has no variable "
                                        f"'{var_name}'")
                        if var.type not in _REAL_TYPES:
                                raise TypeError(
                                        f"{self.name}: start value '{var_name}' has "
                                        f"FMI type {var.type}; only Real variables "
                                        f"are supported")
                        refs.append(var.valueReference)
                        vals.append(float(value))
                self._set_reals(refs, vals)


class FMUCoSimulation(_FMURealAccess, Block):
    """
    Wraps an FMI Co-Simulation FMU (FMI 2.0 / 3.0) as a clocked block.

    The FMU advances itself with its own internal solver: at every tick of
    the block's clock (period = the co-simulation communication step) the
    held outputs are refreshed and doStep() is called. Between ticks the
    outputs hold, exactly like a ZeroOrderHolder -- so the block has no
    direct feedthrough and can sit inside feedback loops.

    Timing convention: at tick t the ports expose the FMU's state AT t
    (outputs are read BEFORE stepping), and the inputs sampled at t drive
    the step over [t, t + period). This matches the sampling semantics of
    the other clocked blocks (ZOH, discrete controllers).

    Ports: every Real/Float64 variable with causality "input"/"output" is
    mapped, in modelDescription order, keeping the FMI names and units --
    so named-port wiring works: `src.y >> motor.torque_in`.

    Parameters
    ----------
    path         : the .fmu file
    period       : communication step = tick period of the internal clock
    clock        : share an existing Clock instead (period is then unused)
    start_values : {variable name: value} Real parameters/initial values,
                   applied during FMU initialization
    start_time   : experiment start time announced to the FMU; must equal
                   the Simulator's t_start (default 0.0)

    Notes
    -----
    * The FMU is instantiated lazily in initialize(); running the same
      Simulator again resets the FMU (fmi Reset) instead of re-instantiating.
    * Non-Real variables (Integer/Boolean/String/Enumeration) are not
      mapped to ports and cannot be set via start_values.
    """

    def __init__(self, path, period=0.1, clock=None, start_values=None,
                 start_time=0.0, name=None):
        try:
            from fmpy import read_model_description, extract
        except ImportError as exc:
            raise ImportError(_FMPY_HINT) from exc

        self.path = path
        self.period = period
        self.start_values = dict(start_values or {})
        self.start_time = start_time

        self.md = read_model_description(path)
        if self.md.coSimulation is None:
            raise ValueError(
                f"'{path}' does not implement Co-Simulation "
                f"(Model Exchange FMUs are not supported yet)")
        if self.md.fmiVersion not in ("2.0", "3.0"):
            raise ValueError(
                f"unsupported FMI version {self.md.fmiVersion!r} "
                f"(supported: 2.0, 3.0)")
        self.unzip_dir = extract(path)

        in_vars = [v for v in self.md.modelVariables
                   if v.causality == "input" and v.type in _REAL_TYPES]
        out_vars = [v for v in self.md.modelVariables
                    if v.causality == "output" and v.type in _REAL_TYPES]
        self._in_refs = [v.valueReference for v in in_vars]
        self._out_refs = [v.valueReference for v in out_vars]

        super().__init__(
            num_inputs=len(in_vars),
            num_outputs=len(out_vars),
            num_discrete=len(out_vars),
            clock=clock,
            name=name or os.path.splitext(os.path.basename(path))[0],
            inputs=[(v.name, v.unit) for v in in_vars],
            outputs=[(v.name, v.unit) for v in out_vars],
        )
        if self.clock is None:
            self.clock = PeriodicClock(period=self.period, start=start_time,
                                       name=f"{self.name}_clock")
        self.clock.bind(self)

        self.fmu = None
        self.y_hold = np.zeros(self.num_outputs)

    # ---- engine hooks --------------------------------------------------------
    def initialize(self):
        super().initialize()
        if self.fmu is None:
            from fmpy import instantiate_fmu
            log.debug("%s: instantiate CS FMU (FMI %s)", self.name,
                      self.md.fmiVersion)
            self.fmu = instantiate_fmu(self.unzip_dir, self.md,
                                       fmi_type="CoSimulation")
        else:
            log.debug("%s: reset CS FMU", self.name)
            self.fmu.reset()          # same System simulated again
        if self.md.fmiVersion == "3.0":
            self._apply_start_values()
            self.fmu.enterInitializationMode(startTime=self.start_time)
        else:
            self.fmu.setupExperiment(startTime=self.start_time)
            self._apply_start_values()
            self.fmu.enterInitializationMode()
        self.fmu.exitInitializationMode()
        self.y_hold = np.array(self._get_reals(self._out_refs), dtype=float)

    def output(self, t):              # no 'u': breaks feedthrough loops
        return self.y_hold

    def update(self, t, u):
        # expose the FMU state at t, then step towards the next tick
        # driven by the inputs sampled at t
        self.y_hold = np.array(self._get_reals(self._out_refs), dtype=float)
        if self.num_inputs:
            self._set_reals(self._in_refs, [float(v) for v in u])
        self.fmu.doStep(t, self.period)      # FMI3 returns a tuple; ignored

    def finish(self):
        super().finish()
        if self.fmu is not None:
            try:
                self.fmu.terminate()
            except Exception:
                pass                  # already terminated / FMU misbehaving

    def __del__(self):
        try:
            if getattr(self, "fmu", None) is not None:
                self.fmu.freeInstance()
        except Exception:
            pass


class FMUModelExchange(_FMURealAccess, Block):
    """
    Wraps an FMI 2.0 Model Exchange FMU as a CONTINUOUS block: the FMU
    supplies the states, derivatives and outputs, and khimsim's solver
    integrates them exactly like any hand-written Block -- adaptive steps,
    solver-grade accuracy, no communication-step staircase.

    Contrast with FMUCoSimulation: outputs here are live algebraic
    functions of (t, x, u), so a zero-state FMU passes its inputs through
    with NO delay (and correctly reports direct feedthrough); an FMU with
    states is integrated together with the rest of the diagram in one
    global state vector.

    Ports: every Real variable with causality "input"/"output" is mapped,
    in modelDescription order, keeping FMI names and units (named-port
    wiring works). start_values sets Real parameters/initial values during
    FMU initialization; the FMU's initial continuous states (after its
    initialization-mode event iteration) become the block's x0.

    Events: fully hybrid.
    * Every FMI EVENT INDICATOR is registered as a khimsim zero-crossing
      event, so the solver stops exactly on the FMU's discontinuities;
      the handler runs the FMI event-mode protocol (newDiscreteStates
      iteration) and splices any changed continuous states back into the
      global state vector.
    * FMI TIME EVENTS (eventInfo.nextEventTime) are located through a
      synthesized guard g(t) = t_next - t: the next instant is only known
      at runtime, after the previous event, so it cannot be scheduled on
      a khimsim Clock -- but as a zero-crossing it needs no advance
      notice.
    * An FMU requesting termination (terminateSimulation) raises
      StopSimulation, ending the run cleanly with history intact.

    Limitations (deliberate, for now):
    * FMI 2.0 only.
    * Only CONTINUOUS-variability Real inputs become ports (setting a
      discrete input requires event mode per the FMI state machine).
    * Step events (completedIntegratorStep) are not surfaced by the scipy
      solver backend.
    """

    def __init__(self, path, start_values=None, start_time=0.0, name=None):
        try:
            from fmpy import read_model_description, extract
        except ImportError as exc:
            raise ImportError(_FMPY_HINT) from exc

        self.path = path
        self.start_values = dict(start_values or {})
        self.start_time = start_time

        self.md = read_model_description(path)
        if self.md.modelExchange is None:
            raise ValueError(
                f"'{path}' does not implement Model Exchange "
                f"(use FMUCoSimulation instead)")
        if self.md.fmiVersion != "2.0":
            raise ValueError(
                f"FMUModelExchange supports FMI 2.0 only "
                f"(got {self.md.fmiVersion!r})")
        self.unzip_dir = extract(path)

        # only CONTINUOUS inputs can legally be set while the FMU is in
        # continuous-time mode (FMI 2.0); discrete-variability inputs would
        # need event mode, which arrives with event support
        in_vars = [v for v in self.md.modelVariables
                   if v.causality == "input" and v.type in _REAL_TYPES
                   and v.variability == "continuous"]
        out_vars = [v for v in self.md.modelVariables
                    if v.causality == "output" and v.type in _REAL_TYPES]
        self._in_refs = [v.valueReference for v in in_vars]
        self._out_refs = [v.valueReference for v in out_vars]
        self._nx = self.md.numberOfContinuousStates
        self._nz = self.md.numberOfEventIndicators

        super().__init__(
            num_inputs=len(in_vars),
            num_outputs=len(out_vars),
            num_states=self._nx,
            name=name or os.path.splitext(os.path.basename(path))[0],
            inputs=[(v.name, v.unit) for v in in_vars],
            outputs=[(v.name, v.unit) for v in out_vars],
        )

        self.fmu = None
        self._fmu_ready = False
        self._next_time_event = None
        self.x0 = np.zeros(self._nx)

        # every FMI event indicator is a khimsim zero-crossing; all share
        # the one handler that runs the FMI event-mode protocol
        for k in range(self._nz):
            self.add_event(self._make_indicator(k), self._handle_fmi_event,
                           direction=0, name=f"fmi_indicator_{k}")
        # time events: g(t) = t_next - t falls through zero at the
        # scheduled instant (constant +1 while none is scheduled)
        self.add_event(self._time_event_guard, self._handle_fmi_event,
                       direction=-1, name="fmi_time_event")

    # ---- FMU lifecycle -------------------------------------------------------
    def _init_fmu(self):
        """Bring the FMU to continuous-time mode and capture x0. Idempotent
        within one run; finish() re-arms it so the next run resets the FMU."""
        if self._fmu_ready:
            return
        if self.fmu is None:
            from fmpy import instantiate_fmu
            log.debug("%s: instantiate ME FMU (%d states, %d indicators)",
                      self.name, self._nx, self._nz)
            self.fmu = instantiate_fmu(self.unzip_dir, self.md,
                                       fmi_type="ModelExchange")
        else:
            log.debug("%s: reset ME FMU", self.name)
            self.fmu.reset()
        self._next_time_event = None
        self.fmu.setupExperiment(startTime=self.start_time)
        self._apply_start_values()
        self.fmu.enterInitializationMode()
        self.fmu.exitInitializationMode()

        # initial event iteration (FMI 2.0 protocol)
        while True:
            (needed, terminate, _nominals_changed, _values_changed,
             next_event_defined, next_event_time) = self.fmu.newDiscreteStates()
            if terminate:
                raise RuntimeError(
                        f"{self.name}: FMU requested termination during "
                        f"initialization")
            if not needed:
                break
        self._next_time_event = next_event_time if next_event_defined else None
        self.fmu.enterContinuousTimeMode()

        if self._nx:
            x = np.zeros(self._nx)
            self.fmu.getContinuousStates(_real_ptr(x), self._nx)
            self.x0 = x
        self._fmu_ready = True

    # ---- FMI events ------------------------------------------------------------
    def _make_indicator(self, k):
        """Zero-crossing function for the k-th FMI event indicator."""
        def indicator(t, x, u):
            self._sync(t, x, u)
            z = np.zeros(self._nz)
            self.fmu.getEventIndicators(_real_ptr(z), self._nz)
            return z[k]
        indicator.__name__ = f"fmi_indicator_{k}"
        return indicator

    def _time_event_guard(self, t):
        if self._next_time_event is None:
            return 1.0                    # nothing scheduled: constant sign
        return self._next_time_event - t

    def _run_event_iteration(self):
        """FMI 2.0 event iteration; returns True when the FMU changed its
        continuous states. Updates the scheduled time event."""
        values_changed = False
        while True:
            (needed, terminate, _nominals_changed, changed,
             next_event_defined, next_event_time) = self.fmu.newDiscreteStates()
            values_changed = values_changed or changed
            if terminate:
                raise StopSimulation      # clean end-of-run, history kept
            if not needed:
                break
        self._next_time_event = next_event_time if next_event_defined else None
        return values_changed

    def _handle_fmi_event(self, t, x, u):
        """Run the FMI event-mode protocol at a located event instant.
        Returns the new continuous states when the FMU changed them (the
        engine splices them into the global state vector), else None.

        Two subtleties, both benign by construction:
        * The engine's simultaneous-event sweep calls every handler whose
          guard sits at zero, so this may run again right after the state
          jump -- the FMI iteration is then a no-op (no condition pending).
        * Root-finding may stop a hair BEFORE the crossing, where the
          FMU's own event condition (e.g. `h <= 0 && v < 0`) does not
          hold yet: the iteration is a no-op and the indicator would
          re-fire forever (the engine's Zeno guard would abort). Standard
          FMI-master practice: retry from a state nudged an epsilon ALONG
          THE FLOW, past the crossing. The nudge only takes effect if the
          FMU's condition actually holds there, so a genuinely spurious
          call still changes nothing.
        """
        self._sync(t, x, u)
        self.fmu.enterEventMode()
        changed = self._run_event_iteration()
        self.fmu.enterContinuousTimeMode()

        if not changed:
            eps = 1e-10 * max(1.0, abs(t))
            if self._nx and x is not None and len(x):
                dx = np.zeros(self._nx)
                self.fmu.getDerivatives(_real_ptr(dx), self._nx)
                x_eps = np.asarray(x, dtype=float) + eps * dx
            else:
                x_eps = x
            self._sync(t + eps, x_eps, u)
            self.fmu.enterEventMode()
            changed = self._run_event_iteration()
            self.fmu.enterContinuousTimeMode()

        if changed and self._nx:
            x_new = np.zeros(self._nx)
            self.fmu.getContinuousStates(_real_ptr(x_new), self._nx)
            log.debug("%s: FMI event at t=%g -> state jump", self.name, t)
            return x_new
        return None

    def _sync(self, t, x, u):
        self.fmu.setTime(t)
        if self._nx and x is not None:
            xa = np.ascontiguousarray(x, dtype=float)
            self.fmu.setContinuousStates(_real_ptr(xa), self._nx)
        if self.num_inputs and u is not None:
            self._set_reals(self._in_refs, [float(v) for v in u])

    # ---- engine hooks ----------------------------------------------------------
    def initial(self):
        # simulate_scipy asks for x0 BEFORE initialize() runs, so the FMU
        # must be brought up here already
        self._init_fmu()
        return self.x0

    def initialize(self):
        super().initialize()
        self._init_fmu()          # covers zero-state FMUs (initial() not called)

    def derivative(self, t, x, u):
        self._sync(t, x, u)
        dx = np.zeros(self._nx)
        self.fmu.getDerivatives(_real_ptr(dx), self._nx)
        return dx

    def output(self, t, x, u):
        self._sync(t, x, u)
        return np.array(self._get_reals(self._out_refs), dtype=float)

    def finish(self):
        super().finish()
        self._fmu_ready = False
        if self.fmu is not None:
            try:
                self.fmu.terminate()
            except Exception:
                pass

    def __del__(self):
        try:
            if getattr(self, "fmu", None) is not None:
                self.fmu.freeInstance()
        except Exception:
            pass
