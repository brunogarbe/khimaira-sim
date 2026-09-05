"""
Distributed / co-simulation framework for khimsim.

Splits a model into several independently-solved partitions coupled by their
boundary signals, and advances them with WAVEFORM RELAXATION (a Picard
iteration over the whole time interval): each sweep re-runs every partition
from its true initial state, driving its boundary inputs with the PREVIOUS
sweep's peer output trajectories, until the boundary signals stop changing.

Why this shape:
  * Each partition is an ordinary `System`, run by an ordinary `Simulator`
    with its OWN `Solver` -- so the user chooses a different integrator per
    partition (a stiff ESDIRK-style scipy method for one, the scipy-free
    ClaudeSolver for another, ...). Mixed-solver simulation falls out for
    free.
  * The partitions in a Jacobi sweep are independent, so a sweep parallelises
    across an executor (thread/process pool).
  * NOTHING in the core library is altered: this module only imports and
    composes System / Simulator / Solver / Block / SimulationResult, plus one
    new Block subclass (BoundaryInput) for the coupling ports.

Trade-offs (be honest): waveform relaxation converges superlinearly on
finite intervals for weakly/moderately coupled systems, but slowly for
strong coupling or long horizons (that is what windowed co-simulation
addresses -- not implemented here, since it needs cross-window state
carry-over the public API does not expose). Cut partitions across
NON-feedthrough edges (a state between the two sides) so the coupling is
well posed; a direct-feedthrough cut is an algebraic loop across partitions
and will not converge.
"""

from abc import ABC, abstractmethod

import numpy as np

from .core import (
    Block,
    System,
    Simulator,
    PortRef,
    Solver,
    ScipySolver,
    SolverResult,
    SimulationResult,
)
from ._logging import get_logger

__all__ = [
    "BoundaryInput",
    "DistributedSystem",
    "DistributedSimulator",
    "DistributedResult",
    "CouplingStrategy",
    "GaussSeidelCoupling",
    "JacobiCoupling",
]

log = get_logger("distributed")


# ==============================================================================
# BoundaryInput: a source standing in for a signal from another partition
# ==============================================================================
class BoundaryInput(Block):
    """
    A source block representing a signal produced by ANOTHER partition. It
    holds a trajectory (t, y) that the DistributedSimulator refreshes between
    relaxation sweeps; output(t) linearly interpolates it (held flat before
    the first / after the last sample). Being a pure source (no `u`), it has
    no direct feedthrough, so a cut through a BoundaryInput never forms an
    algebraic loop across the partition boundary.
    """

    def __init__(self, width=1, initial_value=0.0, name=None):
        self.width = int(width)
        init = np.atleast_1d(initial_value).astype(float)
        if init.size == 1 and self.width > 1:
            init = np.repeat(init, self.width)
        self._t = np.array([0.0])
        self._y = init.reshape(self.width, 1)
        super().__init__(
            num_inputs=0,
            num_outputs=self.width,
            name=name,
            outputs=[(f"y{i}", None) for i in range(self.width)],
        )

    def set_trajectory(self, t_arr, y_arr):
        """Update the driving trajectory. y_arr is (width, len(t)) or, for a
        width-1 boundary, a 1-D array."""
        y_arr = np.atleast_2d(y_arr)
        if y_arr.shape[0] != self.width:
            y_arr = y_arr.reshape(self.width, -1)
        self._t = np.asarray(t_arr, dtype=float)
        self._y = y_arr

    def output(self, t):
        return np.array(
            [np.interp(t, self._t, self._y[i]) for i in range(self.width)], dtype=float
        )


# ==============================================================================
# _StateCapturingSolver: transparently records a partition's final state
# ==============================================================================
class _StateCapturingSolver(Solver):
    """Wraps any Solver and remembers the last state vector it produced.

    A partition's Simulator calls integrate() once per region segment; after
    a run, `last_y` holds the partition's final continuous state -- which is
    how windowed co-simulation carries state from one window into the next,
    WITHOUT the base Simulator/System exposing it (it never has to). Being a
    Solver subclass, this alters no existing class."""

    def __init__(self, inner):
        self.inner = inner
        self.last_y = None

    def prepare(self, system, t_span=None):
        # the partition's Simulator prepares this wrapper; the backend
        # that can actually use the diagram is the one inside
        self.inner.prepare(system, t_span)

    def integrate(self, fun, t_span, y0, events=None, max_step=np.inf) -> SolverResult:
        res = self.inner.integrate(fun, t_span, y0, events=events, max_step=max_step)
        if res.y.size:
            self.last_y = res.y[:, -1].copy()
        return res


# ==============================================================================
# DistributedSystem: partitions + the links between them
# ==============================================================================
class _Link:
    __slots__ = ("src_part", "src_block", "src_port", "boundary", "channel")

    def __init__(self, src_part, src_block, src_port, boundary, channel):
        self.src_part = src_part
        self.src_block = src_block
        self.src_port = src_port
        self.boundary = boundary
        self.channel = channel


class DistributedSystem:
    """
    A collection of named partitions (ordinary `System`s), each optionally
    assigned its own `Solver`, plus the links carrying one partition's block
    output into another partition's BoundaryInput.
    """

    def __init__(self):
        self.partitions = {}  # name -> System
        self.solvers = {}  # name -> Solver | None
        self.links = []  # list[_Link]
        self._owner = {}  # BoundaryInput -> partition name (cache)

    def add_partition(self, name, system, solver=None):
        """Register a partition. `solver` (a Solver instance) is used to build
        this partition's Simulator -- pass different solvers to different
        partitions for mixed-solver co-simulation."""
        if name in self.partitions:
            raise ValueError(f"partition '{name}' already exists")
        if not isinstance(system, System):
            raise TypeError("a partition must be a System")
        self.partitions[name] = system
        self.solvers[name] = solver
        return system

    def _partition_of(self, block):
        if block in self._owner:
            return self._owner[block]
        for pname, sysm in self.partitions.items():
            if block in sysm.blocks or block in getattr(sysm, "_expanded", {}):
                self._owner[block] = pname
                return pname
        # not compiled yet: search registered blocks list directly
        for pname, sysm in self.partitions.items():
            if block in sysm.blocks:
                self._owner[block] = pname
                return pname
        raise ValueError(
            f"block '{getattr(block, 'name', block)}' is not in "
            f"any registered partition"
        )

    def link(self, source, boundary, channel=0):
        """Feed a partition block output into a BoundaryInput of another
        partition.

        source   : a PortRef `block[port]` naming the driving output
        boundary : the BoundaryInput block that receives it (must already be
                   added to some partition's System and wired locally)
        channel  : which channel of a multi-width boundary to drive (0)
        """
        if isinstance(source, Block):
            source = source[0]
        if not isinstance(source, PortRef):
            raise TypeError("source must be a block or a port ref block[i]")
        if not isinstance(boundary, BoundaryInput):
            raise TypeError("boundary must be a BoundaryInput block")
        src_block, src_port = source._as_source()
        src_part = self._partition_of(src_block)
        self.links.append(_Link(src_part, src_block, src_port, boundary, channel))
        return self


# ==============================================================================
# Coupling strategies (the "distributed solver": how sweeps are coordinated)
# ==============================================================================
class CouplingStrategy(ABC):
    """How one relaxation sweep runs the partitions and exchanges boundary
    signals. Subclass to implement Gauss-Seidel, Jacobi, or a custom scheme."""

    @abstractmethod
    def sweep(self, dsim):
        """Run one sweep over dsim's partitions; return {partition: result}."""


class GaussSeidelCoupling(CouplingStrategy):
    """Sequential: partitions run in registration order, and each one's fresh
    output immediately updates the boundaries that depend on it, so later
    partitions in the same sweep already see the new data. Typically converges
    in fewer sweeps than Jacobi, but is not parallel."""

    def sweep(self, dsim):
        results = {}
        for pname in dsim.dsys.partitions:
            results[pname] = dsim._run_partition(pname)
            dsim._refresh_boundaries_from(pname, results)
        return results


class JacobiCoupling(CouplingStrategy):
    """Parallel: every partition runs against the boundary trajectories frozen
    from the PREVIOUS sweep, so the partitions are independent and may run
    concurrently (pass an executor to DistributedSimulator). Boundaries are
    refreshed only after the whole sweep completes. Converges in more sweeps
    than Gauss-Seidel but is embarrassingly parallel."""

    def sweep(self, dsim):
        names = list(dsim.dsys.partitions)
        if dsim.executor is not None:
            futs = {n: dsim.executor.submit(dsim._run_partition, n) for n in names}
            results = {n: f.result() for n, f in futs.items()}
        else:
            results = {n: dsim._run_partition(n) for n in names}
        for pname in names:  # refresh AFTER all ran
            dsim._refresh_boundaries_from(pname, results)
        return results


# ==============================================================================
# DistributedResult
# ==============================================================================
class DistributedResult:
    """Per-partition SimulationResults plus convergence metadata.

    res["plant"]              -> that partition's SimulationResult
    res["plant"][block]       -> a signal, as usual
    res.sweeps                -> relaxation sweeps performed
    res.residual              -> final max boundary change (convergence)
    res.converged             -> whether residual < tol
    """

    def __init__(self, results, sweeps, residual, tol):
        self._results = results
        self.sweeps = sweeps
        self.residual = residual
        self.tol = tol
        self.converged = residual < tol

    def __getitem__(self, partition_name):
        return self._results[partition_name]

    def __iter__(self):
        return iter(self._results.items())

    def __repr__(self):
        return (
            f"DistributedResult({len(self._results)} partitions, "
            f"{self.sweeps} sweeps, residual={self.residual:.2e}, "
            f"converged={self.converged})"
        )


# ==============================================================================
# DistributedSimulator
# ==============================================================================
class DistributedSimulator:
    """
    Co-simulation driver. Runs each partition with its own Simulator/Solver
    and couples them by waveform relaxation until the boundary signals
    converge (or `max_sweeps` is reached).

    coupling   : a CouplingStrategy (default GaussSeidelCoupling)
    max_sweeps : relaxation-iteration cap
    tol        : convergence tolerance on the max boundary-signal change
    executor   : optional concurrent.futures Executor; with JacobiCoupling
                 the partitions of a sweep run through it (real speedup needs
                 a ProcessPoolExecutor and picklable partitions; a
                 ThreadPoolExecutor is correct but GIL-bound)
    grid       : number of points for the convergence-residual sampling
    window     : macro-step H for WINDOWED co-simulation. None (default) ->
                 full-interval waveform relaxation. When set, the interval is
                 marched in windows of size H, each solved with `window_sweeps`
                 relaxation passes and the partitions' continuous state carried
                 across windows. Small H bounds the coupling error and lets
                 long horizons run without needing many global sweeps. NOTE:
                 windowing carries CONTINUOUS state only; a partition holding
                 internal discrete/mode state that resets in initialize()
                 (ZOH, an FSM block, an FMU) is not continued across windows --
                 keep such blocks inside a single partition and use
                 full-interval relaxation for it.
    window_sweeps : relaxation passes per window (1 = plain staggered ZOH
                 co-simulation, O(H) coupling error; more = windowed waveform
                 relaxation, higher accuracy per window).
    """

    def __init__(
        self,
        dsys,
        coupling=None,
        max_sweeps=25,
        tol=1e-6,
        executor=None,
        grid=200,
        window=None,
        window_sweeps=1,
    ):
        self.dsys = dsys
        self.coupling = coupling or GaussSeidelCoupling()
        self.max_sweeps = max_sweeps
        self.tol = tol
        self.executor = executor
        self.grid = grid
        self.window = window
        self.window_sweeps = window_sweeps
        self._sims = {}
        self._cap = {}  # name -> _StateCapturingSolver
        self._prev_boundary = {}  # id(boundary) -> sampled trajectory

    # ---- per-partition run --------------------------------------------------
    def _run_partition(self, pname):
        sim = self._sims[pname]
        return sim.run(self._t_start, self._t_final, dt_max=self._dt_max)

    def _refresh_boundaries_from(self, pname, results):
        """Push partition `pname`'s fresh outputs into every BoundaryInput it
        drives."""
        res = results[pname]
        for lk in self.dsys.links:
            if lk.src_part != pname:
                continue
            y = res[lk.src_block[lk.src_port]]  # 1-D trajectory
            bnd = lk.boundary
            if bnd.width == 1:
                bnd.set_trajectory(res.t, y)
            else:  # update one channel
                cur = np.array(
                    [np.interp(res.t, bnd._t, bnd._y[i]) for i in range(bnd.width)]
                )
                cur[lk.channel] = y
                bnd.set_trajectory(res.t, cur)

    # ---- convergence residual ----------------------------------------------
    def _sample_boundaries(self):
        g = np.linspace(self._t_start, self._t_final, self.grid)
        snap = {}
        for lk in self.dsys.links:
            b = lk.boundary
            snap[id(b)] = np.array(
                [np.interp(g, b._t, b._y[i]) for i in range(b.width)]
            )
        return snap

    def _residual(self, prev, cur):
        if not prev:
            return np.inf
        worst = 0.0
        for k, arr in cur.items():
            worst = max(worst, float(np.max(np.abs(arr - prev[k]))))
        return worst

    # ---- driver -------------------------------------------------------------
    def run(self, t_start=0.0, t_final=10.0, dt_max=np.inf):
        if self.window is None:
            return self._run_relaxation(t_start, t_final, dt_max)
        return self._run_windowed(t_start, t_final, dt_max)

    def _run_relaxation(self, t_start, t_final, dt_max):
        """Full-interval waveform relaxation (each sweep re-runs every
        partition over the whole interval from its true initial state)."""
        self._t_start, self._t_final, self._dt_max = t_start, t_final, dt_max
        # build one Simulator per partition, honouring its chosen solver
        self._sims = {
            name: Simulator(sysm, solver=self.dsys.solvers.get(name))
            for name, sysm in self.dsys.partitions.items()
        }
        log.info(
            "distributed run: %d partitions, coupling=%s, executor=%s",
            len(self._sims),
            type(self.coupling).__name__,
            type(self.executor).__name__ if self.executor else "none",
        )

        prev_snap = {}
        results = {}
        residual = np.inf
        sweeps = 0
        for sweeps in range(1, self.max_sweeps + 1):
            results = self.coupling.sweep(self)
            cur_snap = self._sample_boundaries()
            residual = self._residual(prev_snap, cur_snap)
            log.debug("sweep %d: boundary residual %.3e", sweeps, residual)
            prev_snap = cur_snap
            if residual < self.tol:
                break

        log.info(
            "distributed done: %d sweeps, residual %.2e (converged=%s)",
            sweeps,
            residual,
            residual < self.tol,
        )
        return DistributedResult(results, sweeps, residual, self.tol)

    # ---- windowed co-simulation --------------------------------------------
    def _restore_state(self, name, state, orig):
        """Set a partition's block x0 to `state` (its global continuous-state
        vector), or back to the original x0 when state is None."""
        sysm = self.dsys.partitions[name]
        if state is None:
            for blk, x in orig[name].items():
                blk.x0 = x.copy()
        else:
            for blk in sysm.blocks:
                if blk.has_states:
                    blk.x0 = state[sysm.blocks_spec[blk].state_index].copy()

    def _sample_window_boundaries(self, a, b):
        g = np.linspace(a, b, max(4, self.grid // 8))
        snap = {}
        for lk in self.dsys.links:
            bnd = lk.boundary
            snap[id(bnd)] = np.array(
                [np.interp(g, bnd._t, bnd._y[i]) for i in range(bnd.width)]
            )
        return snap

    def _run_windowed(self, t_start, t_final, dt_max):
        self._dt_max = dt_max
        names = list(self.dsys.partitions)
        jacobi = isinstance(self.coupling, JacobiCoupling)

        # wrap each partition's chosen solver so we can read its final state
        self._cap = {
            n: _StateCapturingSolver(self.dsys.solvers.get(n) or ScipySolver())
            for n in names
        }
        self._sims = {
            n: Simulator(self.dsys.partitions[n], solver=self._cap[n]) for n in names
        }
        log.info(
            "windowed run: %d partitions, H=%g, sweeps/window=%d, coupling=%s",
            len(names),
            self.window,
            self.window_sweeps,
            "Jacobi" if jacobi else "GaussSeidel",
        )

        # snapshot original x0 so we (a) start window 0 from it and (b) leave
        # the user's blocks untouched afterwards
        orig = {
            n: {
                blk: blk.x0.copy()
                for blk in self.dsys.partitions[n].blocks
                if blk.has_states
            }
            for n in names
        }
        carried = {n: None for n in names}  # None -> use original x0
        t_chunks = {n: [] for n in names}
        y_chunks = {n: [] for n in names}

        eps = 1e-9
        t = t_start
        first = True
        total_sweeps = 0
        worst_res = 0.0
        try:
            while t < t_final - eps:
                t_end = min(t + self.window, t_final)
                results = {}
                prev_bsnap = {}
                win_res = np.inf
                for _ in range(self.window_sweeps):
                    for name in names:
                        self._restore_state(name, carried[name], orig)
                        results[name] = self._sims[name].run(t, t_end, dt_max=dt_max)
                        if not jacobi:  # Gauss-Seidel: refresh now
                            self._refresh_boundaries_from(name, results)
                    if jacobi:  # Jacobi: refresh after all
                        for name in names:
                            self._refresh_boundaries_from(name, results)
                    total_sweeps += 1
                    bsnap = self._sample_window_boundaries(t, t_end)
                    win_res = self._residual(prev_bsnap, bsnap)
                    prev_bsnap = bsnap
                    if win_res < self.tol:
                        break
                worst_res = max(worst_res, win_res if np.isfinite(win_res) else 0.0)

                # commit the window: carry final state, append (trim overlap)
                for name in names:
                    if self._cap[name].last_y is not None:
                        carried[name] = self._cap[name].last_y.copy()
                    rt, ry = results[name].t, results[name].y
                    if not first and rt.size:
                        rt, ry = rt[1:], ry[:, 1:]  # drop duplicate joint
                    t_chunks[name].append(rt)
                    y_chunks[name].append(ry)
                first = False
                t = t_end
        finally:
            for name in names:  # leave x0 untouched
                self._restore_state(name, None, orig)

        merged = {}
        for name, sysm in self.dsys.partitions.items():
            t_all = np.concatenate(t_chunks[name])
            y_all = np.hstack(y_chunks[name])
            merged[name] = SimulationResult(
                t_all, y_all, sysm, events=[], channels=None
            )
        log.info(
            "windowed done: %d windows, %d total sweeps, worst window residual %.2e",
            sum(1 for _ in t_chunks[names[0]]),
            total_sweeps,
            worst_res,
        )
        return DistributedResult(merged, total_sweeps, worst_res, self.tol)
