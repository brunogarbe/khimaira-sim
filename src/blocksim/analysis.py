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

Everything downstream of a linearization lives here too, and all of it
takes the (A, B, C, D) tuple `linearize()` returns, unchanged:

* poles/zeros/damp/dcgain     -- where the modes are and what they are
* frequency_response/bode     -- G(jw), magnitude and phase
* margins                     -- gain and phase margins, refined by
                                 root-finding rather than read off a grid
* step_response/step_info     -- exact linear step response; the shape
                                 metrics work on any (t, y), linear or not
* is_controllable/is_observable, gramians, hankel_singular_values
* balanced_reduction          -- truncate to the states the input/output
                                 map actually depends on
* lqr/lqe                     -- state feedback and the dual estimator
* series/parallel/append/feedback -- build one model out of several,
                                 with `static_gain` and `loop_gain`
                                 for the two everyone needs anyway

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

__all__ = [
    "LinearModel",
    "Margins",
    "SensitivityResult",
    "StepInfo",
    "append",
    "balanced_reduction",
    "bode",
    "controllability_matrix",
    "damp",
    "dcgain",
    "feedback",
    "frequency_response",
    "gramians",
    "hankel_singular_values",
    "is_controllable",
    "is_observable",
    "linearize",
    "loop_gain",
    "lqe",
    "lqr",
    "margins",
    "negate",
    "observability_matrix",
    "parallel",
    "poles",
    "sensitivity",
    "series",
    "static_gain",
    "steady_state",
    "step_info",
    "step_response",
    "trim",
    "zeros",
]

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
    """Find a steady-state operating point (x_trim, u_trim): dx/dt = 0 with
    the listed output targets met.
    
    inputs
        [(block, output_port), ...] free inputs -- these ports
        are FORCED to the candidate values during the solve
        (any source block works; no rewiring needed)
    
    u_guess
        initial guess for the free inputs (zeros by default)
    
    y_targets
        [(block, output_port, target_value), ...]
    
    tol
        max ``|residual|`` accepted; RuntimeError above it
    
    target_weight
        relative weight of target residuals vs. dx residuals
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
    """Linearize around (x0, u0) by central differences::
    
        dx/dt ~ A (x - x0) + B (u - u0)
        y     ~ C (x - x0) + D (u - u0)   + y0
    
    inputs/outputs select which ports form B, D and C, D. The finite-
    difference step is scaled per variable: eps * max(1, ``|value|``).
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
    """Central-difference sensitivities d y(t) / d p of a whole simulation.
    
    factory
        ``callable(**params)`` -> System. Called once per evaluation
        with the (nominal or perturbed) parameter values; building
        a FRESH system per run makes any constructor parameter --
        gains, time constants, initial values, table data --
        differentiable without a reset protocol.
    
    params
        {name: nominal_value} parameters to differentiate against.
    
    record
        forwarded to run(); use block-NAME strings (the factory
        builds new block objects each call, so names are the stable
        identifiers).
    
    rel_step
        relative perturbation; the step is rel_step*max(``|p|``, 1).
    
    simulator_cls
        Simulator by default (SimulatorClaude also works).
    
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


# ==============================================================================
# Linear analysis: everything downstream of linearize()
# ==============================================================================
# `linearize()` hands back (A, B, C, D) and, until now, nothing consumed it.
# These take that tuple straight back -- `bode(linearize(sys, x0, ...))` --
# so there is no model object to build and nothing to keep in sync.


class LinearModel:
    """(A, B, C, D) with its dimensions named.

    Every function below accepts either one of these or the plain tuple
    `linearize()` returns, so it is a convenience, never a requirement.
    """

    __slots__ = ("A", "B", "C", "D")

    def __init__(self, A, B, C, D=None):
        self.A = np.atleast_2d(np.asarray(A, dtype=float))
        self.B = np.atleast_2d(np.asarray(B, dtype=float))
        self.C = np.atleast_2d(np.asarray(C, dtype=float))
        n_y, n_u = self.C.shape[0], self.B.shape[1]
        self.D = (
            np.zeros((n_y, n_u))
            if D is None
            else np.atleast_2d(np.asarray(D, dtype=float))
        )
        if self.A.shape[0] != self.A.shape[1]:
            raise ValueError(f"A must be square, got {self.A.shape}")
        for name, mat, want in (
            ("B", self.B, (self.n_states, self.B.shape[1])),
            ("C", self.C, (self.C.shape[0], self.n_states)),
            ("D", self.D, (n_y, n_u)),
        ):
            if mat.shape != want:
                raise ValueError(f"{name} is {mat.shape}, expected {want}")

    @property
    def n_states(self):
        return self.A.shape[0]

    @property
    def n_inputs(self):
        return self.B.shape[1]

    @property
    def n_outputs(self):
        return self.C.shape[0]

    def __iter__(self):
        """So a LinearModel unpacks like the tuple it replaces."""
        return iter((self.A, self.B, self.C, self.D))

    def __repr__(self):
        return (
            f"LinearModel({self.n_states} states, "
            f"{self.n_inputs} inputs, {self.n_outputs} outputs)"
        )


def _model(model):
    """Accept a LinearModel, an (A, B, C, D) tuple, or (A, B, C)."""
    if isinstance(model, LinearModel):
        return model
    return LinearModel(*model)


def _siso(model, input=0, output=0):
    """One input/output channel of a possibly multivariable model."""
    m = _model(model)
    return LinearModel(
        m.A,
        m.B[:, [input]],
        m.C[[output], :],
        m.D[[output], :][:, [input]],
    )


# ---- modes -------------------------------------------------------------
def poles(model):
    """Eigenvalues of A: the model's modes."""
    return np.linalg.eigvals(_model(model).A)


def zeros(model, input=0, output=0):
    """Transmission zeros of one input/output channel.

    From the generalized eigenvalue problem of Rosenbrock's system
    pencil -- the finite eigenvalues of `[[A, B], [C, D]] - s [[I, 0],
    [0, 0]]` -- which stays right when D is zero and when the channel
    has fewer zeros than states, where forming a transfer function and
    rooting its numerator does not.
    """
    from scipy.linalg import eig

    m = _siso(model, input, output)
    n = m.n_states
    pencil = np.block([[m.A, m.B], [m.C, m.D]])
    mass = np.zeros_like(pencil)
    mass[:n, :n] = np.eye(n)

    alpha, beta = eig(pencil, mass, left=False, right=False, homogeneous_eigvals=True)
    finite = np.abs(beta) > 1e-12 * max(1.0, float(np.max(np.abs(alpha))))
    return alpha[finite] / beta[finite]


def damp(model):
    """Per-mode (pole, natural frequency, damping ratio, time constant).
    
    Natural frequency is ``|lambda|`` and damping ratio is -Re/``|lambda|``, so a
    real pole reads as zeta = 1 and an undamped pair as zeta = 0. Time
    constant is 1/``|Re|`` (inf on the imaginary axis).
    """
    lam = poles(model)
    wn = np.abs(lam)
    with np.errstate(divide="ignore", invalid="ignore"):
        zeta = np.where(wn > 0, -lam.real / np.where(wn > 0, wn, 1.0), 1.0)
        tau = np.where(np.abs(lam.real) > 0, 1.0 / np.abs(lam.real), np.inf)
    return lam, wn, zeta.real, tau


def dcgain(model):
    """y/u at steady state: D - C A^-1 B. inf where A is singular."""
    m = _model(model)
    try:
        return m.D - m.C @ np.linalg.solve(m.A, m.B)
    except np.linalg.LinAlgError:
        return np.full((m.n_outputs, m.n_inputs), np.inf)


# ---- frequency response ------------------------------------------------
def frequency_response(model, w, input=None, output=None):
    """G(jw) = C (jwI - A)^-1 B + D, evaluated at every w.

    Returns shape (n_outputs, n_inputs, len(w)), or (len(w),) when both
    `input` and `output` pick a single channel. Solved rather than
    inverted, one factorization per frequency.
    """
    m = _model(model)
    if input is not None or output is not None:
        m = _siso(m, input or 0, output or 0)

    w = np.atleast_1d(np.asarray(w, dtype=float))
    eye = np.eye(m.n_states)
    G = np.empty((m.n_outputs, m.n_inputs, w.size), dtype=complex)
    for k, wk in enumerate(w):
        G[:, :, k] = m.C @ np.linalg.solve(1j * wk * eye - m.A, m.B) + m.D

    if input is not None and output is not None:
        return G[0, 0, :]
    return G


def _auto_frequencies(model, decades=2, points=500):
    """A frequency grid that brackets the model's own dynamics."""
    interesting = np.abs(np.concatenate([poles(model), [1.0]]))
    interesting = interesting[interesting > 1e-12]
    lo = np.log10(interesting.min()) - decades
    hi = np.log10(interesting.max()) + decades
    return np.logspace(lo, hi, points)


def bode(model, w=None, input=0, output=0, unwrap=True):
    """(w, magnitude in dB, phase in degrees) for one channel.

    `w=None` picks a grid two decades either side of the model's own
    pole frequencies, which is almost always the plot you wanted.
    """
    if w is None:
        w = _auto_frequencies(model)
    w = np.atleast_1d(np.asarray(w, dtype=float))
    G = frequency_response(model, w, input=input, output=output)

    mag_db = 20.0 * np.log10(np.abs(G))
    phase = np.angle(G)
    if unwrap:
        phase = np.unwrap(phase)
    return w, mag_db, np.degrees(phase)


class Margins:
    """Stability margins of one open-loop channel.
    
    gain_margin
        linear factor the loop gain can grow by (inf when
        the phase never reaches -180 deg)
    
    gain_margin_db
        the same in dB
    
    phase_margin
        degrees of extra lag the loop tolerates (inf when
        the gain never reaches 1)
    
    w_gain_crossover
        where ``|G|`` = 1, the phase margin is read there
    
    w_phase_crossover
        where the phase is -180 deg, the gain margin is
        read there
    """

    __slots__ = (
        "gain_margin",
        "gain_margin_db",
        "phase_margin",
        "w_gain_crossover",
        "w_phase_crossover",
    )

    def __init__(self, gm, pm, w_gc, w_pc):
        self.gain_margin = gm
        self.gain_margin_db = 20.0 * np.log10(gm) if np.isfinite(gm) else np.inf
        self.phase_margin = pm
        self.w_gain_crossover = w_gc
        self.w_phase_crossover = w_pc

    def __repr__(self):
        return (
            f"Margins(gain={self.gain_margin_db:.3g} dB @ "
            f"{self.w_phase_crossover:.4g} rad/s, "
            f"phase={self.phase_margin:.3g} deg @ "
            f"{self.w_gain_crossover:.4g} rad/s)"
        )


def _crossing(f, w_lo, w_hi):
    """Refine a sign change of f between two frequencies."""
    from scipy.optimize import brentq

    return brentq(f, w_lo, w_hi, xtol=1e-14, rtol=1e-13)


def margins(model, w=None, input=0, output=0):
    """Gain and phase margins of the OPEN-loop channel `model`.

    The grid only brackets the crossings; each one is then refined by
    root-finding on the exact response, so the answer does not inherit
    the grid's resolution.
    """
    if w is None:
        w = _auto_frequencies(model, decades=3, points=2000)
    w = np.atleast_1d(np.asarray(w, dtype=float))

    def response(wk):
        return frequency_response(model, [wk], input=input, output=output)[0]

    G = frequency_response(model, w, input=input, output=output)
    mag = np.abs(G)
    phase = np.unwrap(np.angle(G))

    # phase margin, at the first |G| = 1
    pm, w_gc = np.inf, np.nan
    crossings = np.nonzero(np.diff(np.sign(mag - 1.0)))[0]
    if crossings.size:
        k = crossings[0]
        w_gc = _crossing(lambda x: np.abs(response(x)) - 1.0, w[k], w[k + 1])
        # the phase itself comes from the exact response, not from the
        # grid; the interpolated value only says which branch of it the
        # unwrapped curve is on
        principal = float(np.angle(response(w_gc)))
        approx = float(np.interp(w_gc, w, phase))
        turns = np.round((approx - principal) / (2.0 * np.pi))
        pm = 180.0 + np.degrees(principal + 2.0 * np.pi * turns)
        pm = (pm + 180.0) % 360.0 - 180.0

    # gain margin, at the first phase = -180 deg
    gm, w_pc = np.inf, np.nan
    target = phase + np.pi
    crossings = np.nonzero(np.diff(np.sign(target)))[0]
    if crossings.size:
        k = crossings[0]
        branch = 2.0 * np.pi * np.round((phase[k] + np.pi) / (2.0 * np.pi))

        def phase_error(x):
            local = np.angle(response(x))
            return (local + np.pi - branch + np.pi) % (2.0 * np.pi) - np.pi

        try:
            w_pc = _crossing(phase_error, w[k], w[k + 1])
            at_crossover = np.abs(response(w_pc))
            gm = np.inf if at_crossover == 0.0 else 1.0 / at_crossover
        except ValueError:  # the bracket did not survive refinement
            w_pc = w[k]
            gm = 1.0 / max(np.abs(response(w_pc)), 1e-300)

    return Margins(gm, pm, w_gc, w_pc)


# ---- time response -----------------------------------------------------
class StepInfo:
    """Shape of a step response: the numbers a spec is written in.
    
    rise_time
        `rise_band` low to high fraction of the final value
    
    settling_time
        last time ``|y - y_final|`` leaves `settling_band`
    
    overshoot
        percent above the final value
    
    peak, peak_time, steady_state
    """

    __slots__ = (
        "rise_time",
        "settling_time",
        "overshoot",
        "peak",
        "peak_time",
        "steady_state",
    )

    def __init__(self, rise, settle, overshoot, peak, peak_time, final):
        self.rise_time = rise
        self.settling_time = settle
        self.overshoot = overshoot
        self.peak = peak
        self.peak_time = peak_time
        self.steady_state = final

    def __repr__(self):
        return (
            f"StepInfo(rise={self.rise_time:.4g}, "
            f"settling={self.settling_time:.4g}, "
            f"overshoot={self.overshoot:.3g}%, "
            f"final={self.steady_state:.4g})"
        )


def step_info(t, y, final=None, rise_band=(0.1, 0.9), settling_band=0.02):
    """Step-response metrics from any (t, y) pair.

    Deliberately not tied to a linear model: hand it a channel of a
    nonlinear `SimulationResult` and the numbers mean the same thing.
    `final` defaults to the last sample, which assumes the run was long
    enough to settle -- pass it explicitly when it was not.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.size != y.size:
        raise ValueError(f"t has {t.size} samples, y has {y.size}")
    if t.size < 2:
        raise ValueError("need at least two samples")

    y_final = float(y[-1] if final is None else final)
    y0 = float(y[0])
    span = y_final - y0

    def crossing_time(level):
        """First time y reaches `level`, linearly interpolated."""
        rising = span >= 0
        hit = np.nonzero((y >= level) if rising else (y <= level))[0]
        if not hit.size:
            return np.nan
        k = hit[0]
        if k == 0:
            return float(t[0])
        y_lo, y_hi = y[k - 1], y[k]
        if y_hi == y_lo:
            return float(t[k])
        return float(t[k - 1] + (level - y_lo) * (t[k] - t[k - 1]) / (y_hi - y_lo))

    if span == 0.0:
        rise = np.nan
    else:
        rise = crossing_time(y0 + rise_band[1] * span) - crossing_time(
            y0 + rise_band[0] * span
        )

    tol = settling_band * abs(span if span else y_final)
    outside = np.nonzero(np.abs(y - y_final) > tol)[0]
    settle = float(t[outside[-1]]) if outside.size else float(t[0])

    peak_idx = int(np.argmax(y * np.sign(span if span else 1.0)))
    peak = float(y[peak_idx])
    overshoot = 100.0 * (peak - y_final) / abs(span) if span else 0.0

    return StepInfo(rise, settle, overshoot, peak, float(t[peak_idx]), y_final)


def step_response(model, t, input=0, output=0, x0=None):
    """Exact step response of a linear model, by matrix exponential.

    No integration and no step-size choice. Exponentiating the augmented
    `[[A, B], [0, 0]]` gives the transition matrix and the convolution
    of a held input in one shot, and a step *is* a held input -- so the
    answer is right to machine precision at every sample, not to a
    solver tolerance.

    On a uniformly spaced `t` the exponential is taken once and iterated;
    otherwise once per sample.
    """
    from scipy.linalg import expm

    m = _siso(model, input, output)
    t = np.atleast_1d(np.asarray(t, dtype=float))
    n = m.n_states
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).copy()

    aug = np.zeros((n + 1, n + 1))
    aug[:n, :n] = m.A
    aug[:n, n:] = m.B

    def advance(state, dt):
        if dt == 0.0:
            return state
        block = expm(aug * dt)
        return block[:n, :n] @ state + block[:n, n]

    steps = np.diff(t)
    uniform = steps.size and np.allclose(steps, steps[0], rtol=1e-12, atol=0.0)

    y = np.empty(t.size)
    x = advance(x, float(t[0]))
    y[0] = float((m.C @ x)[0] + m.D[0, 0])

    if uniform:
        block = expm(aug * float(steps[0]))
        transition, hold = block[:n, :n], block[:n, n]
        for k in range(1, t.size):
            x = transition @ x + hold
            y[k] = float((m.C @ x)[0] + m.D[0, 0])
    else:
        for k in range(1, t.size):
            x = advance(x, float(steps[k - 1]))
            y[k] = float((m.C @ x)[0] + m.D[0, 0])
    return y


# ---- structural properties ---------------------------------------------
def controllability_matrix(model):
    """[B, AB, ..., A^(n-1)B]."""
    m = _model(model)
    cols = [m.B]
    for _ in range(m.n_states - 1):
        cols.append(m.A @ cols[-1])
    return np.hstack(cols)


def observability_matrix(model):
    """[C; CA; ...; CA^(n-1)]."""
    m = _model(model)
    rows = [m.C]
    for _ in range(m.n_states - 1):
        rows.append(rows[-1] @ m.A)
    return np.vstack(rows)


def is_controllable(model, tol=None):
    """Full rank of the controllability matrix, by SVD rather than by a
    determinant -- the Kalman matrix is famously ill-conditioned."""
    m = _model(model)
    return np.linalg.matrix_rank(controllability_matrix(m), tol=tol) == m.n_states


def is_observable(model, tol=None):
    m = _model(model)
    return np.linalg.matrix_rank(observability_matrix(m), tol=tol) == m.n_states


def gramians(model):
    """(Wc, Wo) from the two Lyapunov equations. Requires a stable A."""
    from scipy.linalg import solve_continuous_lyapunov

    m = _model(model)
    if np.max(poles(m).real) >= 0.0:
        raise ValueError(
            "gramians need a stable A; this model has a pole with "
            f"Re = {np.max(poles(m).real):.3g} >= 0"
        )
    Wc = solve_continuous_lyapunov(m.A, -(m.B @ m.B.T))
    Wo = solve_continuous_lyapunov(m.A.T, -(m.C.T @ m.C))
    return Wc, Wo


def hankel_singular_values(model):
    """sqrt of the eigenvalues of Wc Wo -- how much each balanced state
    contributes to the input/output map."""
    Wc, Wo = gramians(model)
    lam = np.linalg.eigvals(Wc @ Wo).real
    return np.sqrt(np.sort(np.clip(lam, 0.0, None))[::-1])


def balanced_reduction(model, order):
    """Balanced truncation to `order` states.

    Balances so that the two gramians are equal and diagonal, then keeps
    the states with the largest Hankel singular values -- the ones the
    input/output map actually depends on. Returns (LinearModel, hsv).
    """
    from scipy.linalg import cholesky, svd

    m = _model(model)
    if not 0 < order <= m.n_states:
        raise ValueError(f"order must be in 1..{m.n_states}, got {order}")

    Wc, Wo = gramians(m)
    Lc = cholesky(Wc, lower=True)
    Lo = cholesky(Wo, lower=True)
    U, s, Vt = svd(Lo.T @ Lc)

    scale = np.diag(1.0 / np.sqrt(s))
    T = Lc @ Vt.T @ scale  # balancing transform
    Tinv = scale @ U.T @ Lo.T

    keep = slice(0, order)
    Ab = (Tinv @ m.A @ T)[keep, keep]
    Bb = (Tinv @ m.B)[keep, :]
    Cb = (m.C @ T)[:, keep]
    return LinearModel(Ab, Bb, Cb, m.D), s


# ---- synthesis ---------------------------------------------------------
def lqr(model, Q, R):
    """Optimal state feedback u = -K x for the cost
    int (x' Q x + u' R u) dt.

    Returns (K, S, closed_loop_poles), with S the solution of the
    algebraic Riccati equation.
    """
    from scipy.linalg import solve_continuous_are

    m = _model(model)
    Q = np.atleast_2d(np.asarray(Q, dtype=float))
    R = np.atleast_2d(np.asarray(R, dtype=float))
    S = solve_continuous_are(m.A, m.B, Q, R)
    K = np.linalg.solve(R, m.B.T @ S)
    return K, S, np.linalg.eigvals(m.A - m.B @ K)


def lqe(model, Qn, Rn):
    """Steady-state Kalman gain L for `dx = Ax + Bu + w`, `y = Cx + v`
    with covariances Qn (process, on the states) and Rn (measurement).

    The dual of `lqr`: returns (L, P, estimator_poles), with P the error
    covariance. Feed L to `control.KalmanFilter` or wire it by hand.
    """
    from scipy.linalg import solve_continuous_are

    m = _model(model)
    Qn = np.atleast_2d(np.asarray(Qn, dtype=float))
    Rn = np.atleast_2d(np.asarray(Rn, dtype=float))
    P = solve_continuous_are(m.A.T, m.C.T, Qn, Rn)
    L = np.linalg.solve(Rn, m.C @ P).T
    return L, P, np.linalg.eigvals(m.A - L @ m.C)


# ==============================================================================
# Interconnection: building one model out of several
# ==============================================================================
# Everything above analyses a model that came from somewhere. These build
# one. The frequency response is the check that keeps them honest --
# `series` must satisfy `G(jw) = G2(jw) G1(jw)` at every frequency, and
# the test file says so rather than trusting the block algebra.


def static_gain(K):
    """A `LinearModel` with no states: `y = K u`.

    A gain is a perfectly good system, and the interconnection functions
    take it like any other -- which is how a constant enters a loop
    without a special case.
    """
    K = np.atleast_2d(np.asarray(K, dtype=float))
    outputs, inputs = K.shape
    return LinearModel(
        np.zeros((0, 0)), np.zeros((0, inputs)), np.zeros((outputs, 0)), K
    )


def _stack(first, second, top_right, bottom_left):
    """[[A1, top_right], [bottom_left, A2]] -- the shape every one of
    these interconnections has, differing only in the corners."""
    return np.block([[first, top_right], [bottom_left, second]])


def series(*models):
    """`models[-1] @ ... @ models[0]`: each one feeding the next.

    Note the order. `series(g, h)` is h *after* g, which is how a signal
    flows through a diagram left to right -- and the opposite of how the
    matrix product reads. Getting that backwards is the classic way to
    build a loop that analyses beautifully and describes nothing.
    """
    if not models:
        raise ValueError("series needs at least one model")
    result = _model(models[0])
    for nxt in models[1:]:
        result = _series_pair(result, _model(nxt))
    return result


def _series_pair(first, second):
    if first.n_outputs != second.n_inputs:
        raise ValueError(
            f"cannot put a {second.n_inputs}-input model after a "
            f"{first.n_outputs}-output one"
        )
    A = _stack(
        first.A,
        second.A,
        np.zeros((first.n_states, second.n_states)),
        second.B @ first.C,
    )
    B = np.vstack([first.B, second.B @ first.D])
    C = np.hstack([second.D @ first.C, second.C])
    return LinearModel(A, B, C, second.D @ first.D)


def parallel(*models):
    """The same input into each, their outputs summed."""
    if not models:
        raise ValueError("parallel needs at least one model")
    result = _model(models[0])
    for nxt in models[1:]:
        result = _parallel_pair(result, _model(nxt))
    return result


def _parallel_pair(first, second):
    if (first.n_inputs, first.n_outputs) != (second.n_inputs, second.n_outputs):
        raise ValueError(
            f"parallel needs matching shapes, got "
            f"{first.n_outputs}x{first.n_inputs} and "
            f"{second.n_outputs}x{second.n_inputs}"
        )
    A = _stack(
        first.A,
        second.A,
        np.zeros((first.n_states, second.n_states)),
        np.zeros((second.n_states, first.n_states)),
    )
    return LinearModel(
        A,
        np.vstack([first.B, second.B]),
        np.hstack([first.C, second.C]),
        first.D + second.D,
    )


def append(*models):
    """Side by side: inputs and outputs stacked, nothing shared.

    The plant of a multivariable problem, assembled from the loops that
    were designed one at a time.
    """
    if not models:
        raise ValueError("append needs at least one model")
    result = _model(models[0])
    for nxt in models[1:]:
        result = _append_pair(result, _model(nxt))
    return result


def _append_pair(first, second):
    A = _stack(
        first.A,
        second.A,
        np.zeros((first.n_states, second.n_states)),
        np.zeros((second.n_states, first.n_states)),
    )
    B = _stack(
        first.B,
        second.B,
        np.zeros((first.n_states, second.n_inputs)),
        np.zeros((second.n_states, first.n_inputs)),
    )
    C = _stack(
        first.C,
        second.C,
        np.zeros((first.n_outputs, second.n_states)),
        np.zeros((second.n_outputs, first.n_states)),
    )
    D = _stack(
        first.D,
        second.D,
        np.zeros((first.n_outputs, second.n_inputs)),
        np.zeros((second.n_outputs, first.n_inputs)),
    )
    return LinearModel(A, B, C, D)


def negate(model):
    """`-G`, for building a summing junction out of `parallel`."""
    m = _model(model)
    return LinearModel(m.A, m.B, -m.C, -m.D)


def feedback(forward, backward=None, sign=-1):
    """Close a loop: `e = u + sign * H y`, `y = G e`.

    `backward=None` is unity feedback, the usual case. `sign=-1` is
    negative feedback, also the usual case -- so `feedback(g)` is the
    closed loop everyone means.

    The one thing that can fail is `I - sign * Dg * Dh` being singular,
    and it is worth knowing what that means rather than reading it as a
    numerical accident: it is an algebraic loop with no solution. Two
    direct-feedthrough blocks in a ring whose gains multiply to exactly
    one have no consistent signal, and no amount of conditioning
    produces one. `blocksim.core` refuses the same thing at runtime, from
    the other end.
    """
    forward = _model(forward)
    backward = (
        static_gain(np.eye(forward.n_outputs)) if backward is None else _model(backward)
    )
    if forward.n_outputs != backward.n_inputs:
        raise ValueError(
            f"the loop does not close: the forward path gives "
            f"{forward.n_outputs} signals, the return path takes "
            f"{backward.n_inputs}"
        )
    if backward.n_outputs != forward.n_inputs:
        raise ValueError(
            f"the loop does not close: the return path gives "
            f"{backward.n_outputs} signals, the forward path takes "
            f"{forward.n_inputs}"
        )
    sign = float(sign)

    coupling = np.eye(forward.n_outputs) - sign * forward.D @ backward.D
    if np.linalg.matrix_rank(coupling) < coupling.shape[0]:
        raise ValueError(
            "the loop is algebraically singular: with these feedthrough "
            "terms there is no consistent signal at all. A ring of direct "
            "feedthrough whose gains multiply to one does this."
        )
    solved = np.linalg.inv(coupling)

    # y  = solved (Cg x1 + sign Dg Ch x2 + Dg u)
    # e  = sign Dh solved Cg x1 + (sign Ch + Dh solved Dg Ch) x2
    #      + (I + sign Dh solved Dg) u
    y_x1 = solved @ forward.C
    y_x2 = sign * solved @ forward.D @ backward.C
    y_u = solved @ forward.D

    e_x1 = sign * backward.D @ y_x1
    e_x2 = sign * backward.C + sign * backward.D @ y_x2
    e_u = np.eye(forward.n_inputs) + sign * backward.D @ y_u

    A = _stack(
        forward.A + forward.B @ e_x1,
        backward.A + backward.B @ y_x2,
        forward.B @ e_x2,
        backward.B @ y_x1,
    )
    B = np.vstack([forward.B @ e_u, backward.B @ y_u])
    C = np.hstack([y_x1, y_x2])
    return LinearModel(A, B, C, y_u)


def loop_gain(plant, controller):
    """`L = P C`, the open loop a margin is measured on.

    A one-line function that exists because the order is the thing
    people get wrong, and `margins(loop_gain(p, c))` reads correctly
    while `margins(series(p, c))` reads as its opposite.
    """
    return series(_model(controller), _model(plant))
