"""
System analysis: steady-state trimming, linearization and parameter
sensitivities.

* trim()         -- find (x, u) with dx/dt = 0 and optional output targets
                    (exact least-squares solve, verified residuals)
* steady_state() -- trim() without free inputs: the equilibrium of the
                    system exactly as wired
* linearize()    -- central-difference (A, B, C, D) around an operating
                    point, with per-variable scaled steps
* sensitivity()  -- parameter sensitivities d y(t) / d p of a whole
                    simulation by central differences over factory-built
                    systems (returns a SensitivityResult)

Free inputs for trim/linearize are injected through
System._output_override: the named block output ports are forced to the
candidate values during evaluation, overriding whatever the block would
compute -- so any source block (typically a Constant) can serve as a
trimmable input without rewiring.
"""

import numpy as np
from typing import List, Tuple
from .core import System, Block, Simulator
from ._logging import get_logger

__all__ = ["trim", "steady_state", "linearize", "sensitivity", "SensitivityResult"]

log = get_logger("analysis")


def _with_override(system, inputs, u_val, fn):
    """Run fn() with the free-input ports forced to u_val."""
    if inputs:
        system._output_override = {}
        for (blk, idx), val in zip(inputs, u_val):
            system._output_override.setdefault(blk, {})[idx] = val
    try:
        return fn()
    finally:
        system._output_override = None


def trim(
    system: System,
    x_guess: np.ndarray,
    inputs: List[Tuple[Block, int]] = None,
    u_guess: np.ndarray = None,
    y_targets: List[Tuple[Block, int, float]] = None,
    t: float = 0.0,
    tol: float = 1e-6,
    target_weight: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Find a steady-state operating point (x_trim, u_trim): dx/dt = 0 with
    the listed output targets met.

    inputs        : [(block, output_port), ...] free inputs -- these ports
                    are FORCED to the candidate values during the solve
                    (any source block works; no rewiring needed)
    u_guess       : initial guess for the free inputs (zeros by default)
    y_targets     : [(block, output_port, target_value), ...]
    tol           : max |residual| accepted; RuntimeError above it
    target_weight : relative weight of target residuals vs. dx residuals
                    (only matters when no exact trim exists)

    Solved as a least-squares problem on the stacked residual
    [dx; w*(y - target)] -- when a consistent trim exists both groups are
    driven to zero exactly (machine precision), unlike a penalty method.
    """
    if not system.block_order:
        system.compile()

    n_x = system.total_num_states
    n_u = len(inputs) if inputs else 0
    if u_guess is None:
        u_guess = np.zeros(n_u)
    x_guess = np.asarray(x_guess, dtype=float)
    u_guess = np.asarray(u_guess, dtype=float)
    if x_guess.size != n_x:
        raise ValueError(
            f"x_guess has {x_guess.size} entries; the system has {n_x} states"
        )
    w = np.sqrt(target_weight)

    def residual(z):
        x_val, u_val = z[:n_x], z[n_x:]

        def evaluate():
            r = [system.derivative(t, x_val)]
            if y_targets:
                out = system.output(t, x_val)
                for blk, idx, target in y_targets:
                    gi = system.blocks_spec[blk].output_index[idx]
                    r.append(np.atleast_1d(w * (out[gi] - target)))
            return np.concatenate(r) if r else np.zeros(0)

        return _with_override(system, inputs, u_val, evaluate)

    z0 = np.concatenate([x_guess, u_guess])
    log.debug(
        "trim: %d states, %d free inputs, %d target(s)",
        n_x,
        n_u,
        len(y_targets) if y_targets else 0,
    )
    from scipy.optimize import least_squares

    res = least_squares(residual, z0, method="trf", xtol=1e-14, ftol=1e-14, gtol=1e-14)

    r_final = np.abs(residual(res.x))
    if r_final.size and np.max(r_final) > tol:
        raise RuntimeError(
            f"trim did not converge: max |residual| = {np.max(r_final):.3g} "
            f"(> tol={tol:g}). The targets may be unreachable with the "
            f"given free inputs, or the guess is in the wrong basin."
        )

    log.debug(
        "trim converged in %d evals: max|residual|=%.2e",
        res.nfev,
        np.max(r_final) if r_final.size else 0.0,
    )
    return res.x[:n_x], res.x[n_x:]


def steady_state(
    system: System,
    x_guess: np.ndarray,
    t: float = 0.0,
    tol: float = 1e-6,
) -> np.ndarray:
    """Equilibrium of the system exactly as wired (no free inputs, no
    targets): the x with dx/dt = 0 nearest the guess's basin."""
    x_trim, _ = trim(system, x_guess, t=t, tol=tol)
    return x_trim


def linearize(
    system: System,
    x0: np.ndarray,
    inputs: List[Tuple[Block, int]] = None,
    u0: np.ndarray = None,
    outputs: List[Tuple[Block, int]] = None,
    t: float = 0.0,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Linearize around (x0, u0) by central differences:

        dx/dt ~ A (x - x0) + B (u - u0)
        y     ~ C (x - x0) + D (u - u0)   + y0

    inputs/outputs select which ports form B, D and C, D. The finite-
    difference step is scaled per variable: eps * max(1, |value|).
    Returns (A, B, C, D) as plain arrays -- feed them to
    continuous.StateSpace or python-control's ss() for design work.
    """
    if not system.block_order:
        system.compile()

    x0 = np.asarray(x0, dtype=float)
    n_x = x0.size
    n_u = len(inputs) if inputs else 0
    n_y = len(outputs) if outputs else 0
    if u0 is None:
        u0 = np.zeros(n_u)
    u0 = np.asarray(u0, dtype=float)

    A = np.zeros((n_x, n_x))
    B = np.zeros((n_x, n_u))
    C = np.zeros((n_y, n_x))
    D = np.zeros((n_y, n_u))

    def eval_sys(x_val, u_val):
        def evaluate():
            dx = system.derivative(t, x_val)
            y_val = np.zeros(n_y)
            if outputs:
                out = system.output(t, x_val)
                for k, (blk, idx) in enumerate(outputs):
                    y_val[k] = out[system.blocks_spec[blk].output_index[idx]]
            return dx, y_val

        return _with_override(system, inputs, u_val, evaluate)

    for i in range(n_x):
        h = eps * max(1.0, abs(x0[i]))
        xp = x0.copy()
        xp[i] += h
        xm = x0.copy()
        xm[i] -= h
        dx_p, y_p = eval_sys(xp, u0)
        dx_m, y_m = eval_sys(xm, u0)
        A[:, i] = (dx_p - dx_m) / (2.0 * h)
        C[:, i] = (y_p - y_m) / (2.0 * h)

    for j in range(n_u):
        h = eps * max(1.0, abs(u0[j]))
        up = u0.copy()
        up[j] += h
        um = u0.copy()
        um[j] -= h
        dx_p, y_p = eval_sys(x0, up)
        dx_m, y_m = eval_sys(x0, um)
        B[:, j] = (dx_p - dx_m) / (2.0 * h)
        D[:, j] = (y_p - y_m) / (2.0 * h)

    return A, B, C, D


# ==============================================================================
# Parameter sensitivities of a whole simulation
# ==============================================================================
class SensitivityResult:
    """
    Result of sensitivity(): trajectories and their parameter gradients.

        res.t              nominal time base
        res.labels         channel names ("<block>.<port>")
        res.y              nominal trajectories, shape (n_channels, len(t))
        res.dy             {param_name: dy/dp matrix, same shape as y}
        res.channel(p, label)  one channel's sensitivity as a 1-D array
    """

    def __init__(self, t, labels, y, dy, params):
        self.t = t
        self.labels = list(labels)
        self.y = y
        self.dy = dy
        self.params = dict(params)

    def __repr__(self):
        return (
            f"SensitivityResult({len(self.t)} samples, "
            f"{len(self.labels)} channels, "
            f"params {sorted(self.dy)})"
        )

    def channel(self, param, label):
        return self.dy[param][self.labels.index(label), :]


def sensitivity(
    factory,
    params: dict,
    t_final: float,
    t_start: float = 0.0,
    dt_max: float = np.inf,
    record=None,
    rel_step: float = 1e-4,
    simulator_cls=None,
    **run_kwargs,
):
    """
    Central-difference sensitivities d y(t) / d p of a whole simulation.

    factory : callable(**params) -> System. Called once per evaluation
              with the (nominal or perturbed) parameter values; building
              a FRESH system per run makes any constructor parameter --
              gains, time constants, initial values, table data --
              differentiable without a reset protocol.
    params  : {name: nominal_value} parameters to differentiate against.
    record  : forwarded to run(); use block-NAME strings (the factory
              builds new block objects each call, so names are the stable
              identifiers).
    rel_step: relative perturbation; the step is rel_step*max(|p|, 1).
    simulator_cls : Simulator by default (SimulatorClaude also works).

    Perturbed runs are interpolated onto the nominal run's time base, so
    adaptive-step grids pose no problem. Returns a SensitivityResult.
    """
    sim_cls = simulator_cls or Simulator

    def run_once(values):
        system = factory(**values)
        res = sim_cls(system).run(
            t_start, t_final, dt_max=dt_max, record=record, **run_kwargs
        )
        return res

    res0 = run_once(dict(params))
    t_ref = res0.t
    labels = res0.labels

    def on_ref_grid(res):
        if res.labels != labels:
            raise ValueError(
                "factory produced different channels between runs "
                f"({res.labels} vs {labels}); block names must be stable"
            )
        return np.vstack(
            [np.interp(t_ref, res.t, res.y[i]) for i in range(res.y.shape[0])]
        )

    log.debug(
        "sensitivity: %d parameter(s) x 2 runs each (%s)",
        len(params),
        ", ".join(params),
    )
    dy = {}
    for name, p0 in params.items():
        h = rel_step * max(abs(float(p0)), 1.0)
        vp = dict(params)
        vp[name] = p0 + h
        vm = dict(params)
        vm[name] = p0 - h
        y_p = on_ref_grid(run_once(vp))
        y_m = on_ref_grid(run_once(vm))
        dy[name] = (y_p - y_m) / (2.0 * h)
        log.debug("sensitivity: d/d%s done (step %.2e)", name, h)

    return SensitivityResult(t_ref, labels, res0.y, dy, params)
