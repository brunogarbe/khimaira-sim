"""
Example 03 -- System.fuse(): one expression instead of one call per block
========================================================================

# THE MODEL
    Three diagrams, each fused and compared against itself unfused:

    1. A closed loop with a genuine ALGEBRAIC LOOP -- a summing junction
       feeding a gain that feeds the junction back. The numeric engine
       resolves that with a Newton iteration at every derivative
       evaluation; the loop is linear in its own output, so fusion solves
       it in closed form once and the iteration disappears.
    2. A chain of N first-order lags, for N = 2 .. 40. Nothing clever,
       just block count.
    3. A SAMPLED-DATA loop: a zero-order hold driving a continuous plant.
       The hold is not written down -- it is the cut -- and the
       continuous subgraph around it is fused with the held value as a
       parameter.
    4. A table lookup and an interpolating hold, neither of which can be
       fused.

# WHY IT MATTERS
    khimsim evaluates a diagram the way it is drawn: a Python call per
    block per step, an input vector gathered, an output written back. For
    a small model that dispatch IS the cost -- the arithmetic is a handful
    of flops wrapped in a few hundred dictionary lookups.

    `fuse()` walks the compiled evaluation order substituting each block's
    symbolic output into whatever it feeds, and ends with one sympy
    expression per state derivative. Lambdified, a step costs one call.

    The second prize is the Jacobian. The same expressions differentiate,
    so the implicit solvers get an EXACT df/dx instead of one estimated
    with 2n extra model evaluations and a step-size error.

# HOW IT IS SOLVED
    `system.fuse()` returns a `FusedSystem` and remembers it on the
    system, so `Simulator` picks it up with no further ceremony --
    integration then runs on the fused right-hand side. Events and the
    clocked blocks themselves keep going through the ordinary path.

    A clocked block is the CUT. Its output is compiled in as a free
    parameter, and the engine re-reads it once per region -- after the
    tick, which is the only moment it can change. Inside a region a held
    value is a constant, which is the whole premise of the region split,
    so this is the same model and not an approximation of it.

    Needs sympy: uv sync --extra symbolic

# VERIFICATION
    1. `fused.verify()` samples random (t, x) and reports the largest
       disagreement with the unfused diagram. It comes back at ROUND-OFF:
       fusion is supposed to produce the same model, not a similar one.
    2. The analytic Jacobian matches central differences of the fused
       right-hand side.
    3. A full `Simulator.run()` of the fused system reproduces the unfused
       trajectory EXACTLY -- bitwise, not approximately, because the
       solver takes identical steps on an identical right-hand side.
    4. The speedup grows with block count, which is the signature of
       removing per-block dispatch rather than doing less arithmetic.
    5. The sampled-data loop runs 2x faster fused, on the SAME solver
       steps and the same `nfev`, and the interpreted output pass drops
       from once per stage to once per tick. Both runs land on the same
       trajectory to round-off.
    6. A diagram that cannot be fused is refused BY NAME. Silently falling
       back would be worse than failing: you would think you had the fast
       path and the exact Jacobian, and have neither. An INTERPOLATING
       hold is the sharp case: it looks exactly like a zero-order hold
       from outside, so its constancy is probed rather than assumed.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from khimsim import (
    Block,
    Gain,
    Integrator,
    LookupTable1D,
    PeriodicClock,
    Simulator,
    Sine,
    Step,
    Sum,
    System,
    TransferFunction,
    ZeroOrderHolder,
)
from khimsim.core import AlgebraicGroup
from khimsim.fusion import FusionError

CHAIN_SIZES = (2, 5, 10, 20, 40)
ROUNDOFF = 1e-11  # `verify()` should land far below this; see note 1
JAC_TOL = 1e-6  # central differences carry their own step-size error


def _require_sympy():
    try:
        import sympy  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "System.fuse() writes the diagram down with sympy: uv sync --extra symbolic"
        ) from exc


# ==============================================================================
# the three diagrams
# ==============================================================================
def loop_system():
    """A summing junction feeding a gain that feeds it back.

    `junc -> k -> junc` is a cycle of pure feedthrough blocks, so
    `compile()` condenses it into an `AlgebraicGroup` and the numeric
    engine runs Newton on it at every evaluation. It is linear in its own
    output, which is exactly the case fusion can solve in closed form.
    """
    s = System()
    src = s.add(Step(step_time=0.5, step_value=1.0, name="u"))
    junc = s.add(Sum(signs="+-", name="junc"))
    k = s.add(Gain(K=4.0, name="k"))
    plant = s.add(TransferFunction([1.0], [1.0, 0.6, 1.0], name="plant"))
    s.connect(src, 0, junc, 0)
    s.connect(k, 0, junc, 1)  # the loop
    s.connect(junc, 0, k, 0)
    s.connect(junc, 0, plant, 0)
    return s.compile(), plant


def lag_chain(n):
    """N first-order lags in series -- block count and nothing else."""
    s = System()
    prev = s.add(Sine(frequency=0.5, name="u"))
    for i in range(n):
        blk = s.add(TransferFunction([1.0], [0.5, 1.0], name=f"lag{i}"))
        s.connect(prev, 0, blk, 0)
        prev = blk
    return s.compile(), prev


def table_system():
    """Unfusible: a lookup table is data, not an expression."""
    s = System()
    u = s.add(Sine(name="u"))
    curve = s.add(LookupTable1D([0.0, 1.0, 2.0], [0.0, 1.0, 4.0], name="curve"))
    i = s.add(Integrator(name="i"))
    s.connect(u, 0, curve, 0)
    s.connect(curve, 0, i, 0)
    return s.compile()


def sampled_loop(period=0.005):
    """Fusible, with the hold as the cut.

    A zero-order hold does change the equations -- but only AT a tick,
    and the scheduler already stops there. Between two ticks the held
    value is a constant, so the plant behind it has one fixed set of
    equations and fuses like any other continuous subgraph.
    """
    s = System()
    u = s.add(Sine(frequency=0.7, name="u"))
    zoh = s.add(ZeroOrderHolder(period=period, initial_value=[0.0], name="zoh"))
    plant = s.add(TransferFunction([1.0], [1.0, 0.8, 1.0], name="plant"))
    lag = s.add(TransferFunction([1.0], [0.3, 1.0], name="lag"))
    k = s.add(Gain(K=1.5, name="k"))
    s.connect(u, 0, zoh, 0)
    s.connect(zoh, 0, plant, 0)
    s.connect(plant, 0, lag, 0)
    s.connect(lag, 0, k, 0)
    return s.compile(), k


class RampingHold(Block):
    """Unfusible: it holds, but it does not hold STILL.

    A first-order hold latches the sample and then ramps away from it
    between ticks. From outside it is indistinguishable from a
    `ZeroOrderHolder` -- same ports, same clock, same discrete state --
    and compiling its output in as a constant would silently integrate a
    staircase instead of a ramp. So `fuse()` measures the difference
    rather than trusting the shape of the class.
    """

    def __init__(self, period=0.1, slope=1.0, name=None):
        clock = PeriodicClock(period=period, name=f"{name}_clock")
        super().__init__(
            num_inputs=1, num_outputs=1, num_discrete=1, clock=clock, name=name
        )
        self.slope = float(slope)
        self.xd = np.zeros(1)
        self.t_tick = 0.0
        self.clock.bind(self)

    def update(self, t, u):
        self.t_tick = t
        self.xd = np.atleast_1d(np.asarray(u, dtype=float))

    def output(self, t):
        return self.xd + self.slope * (t - self.t_tick)


def ramping_hold_system():
    s = System()
    u = s.add(Sine(name="u"))
    foh = s.add(RampingHold(period=0.1, name="foh"))
    i = s.add(Integrator(name="i"))
    s.connect(u, 0, foh, 0)
    s.connect(foh, 0, i, 0)
    return s.compile()


# ==============================================================================
# measuring
# ==============================================================================
def _per_call_us(fn, t, x, repeats, trials=5):
    """Best of `trials` batches, not the mean.

    A mean measures this machine's background load as much as the code:
    anything that steals the CPU mid-batch only ever makes a timing
    LONGER, so the minimum is the closest estimate of the real cost and
    the only one that compares stably across sizes.
    """
    fn(t, x)  # warm the lambdified code and any caches
    best = float("inf")
    for _ in range(trials):
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn(t, x)
        best = min(best, (time.perf_counter() - t0) / repeats * 1e6)
    return best


def _algebraic_loops(system):
    return sum(1 for step in system.eval_plan if isinstance(step, AlgebraicGroup))


def create_system_and_simulate(show_plot=False):
    _require_sympy()

    # ---- 1. the algebraic loop --------------------------------------------
    sys_loop, _ = loop_system()
    n_loops = _algebraic_loops(sys_loop)
    fused_loop = sys_loop.fuse()
    dx_err, y_err = fused_loop.verify(samples=40, scale=2.0)

    t, x = 1.7, np.array([0.3, -0.2])
    loop_slow = _per_call_us(sys_loop.derivative, t, x, 2000)
    loop_fast = _per_call_us(fused_loop.derivative, t, x, 2000)

    print("1. an algebraic loop, solved in closed form")
    print(f"   the compiled diagram carries {n_loops} algebraic loop(s), which the")
    print("   numeric engine resolves with Newton at EVERY evaluation")
    print(f"   fused vs unfused: derivative {dx_err:.2e}, output {y_err:.2e}")
    print(f"   {loop_slow:7.1f} us/eval unfused")
    print(f"   {loop_fast:7.1f} us/eval fused   -> {loop_slow / loop_fast:.1f}x")
    assert dx_err < ROUNDOFF and y_err < ROUNDOFF, "fusion changed the model"

    # ---- 2. the exact Jacobian --------------------------------------------
    analytic = fused_loop.jacobian(t, x)
    numeric = np.zeros_like(analytic)
    step = 1e-6
    for j in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[j] += step
        xm[j] -= step
        numeric[:, j] = (
            fused_loop.derivative(t, xp) - fused_loop.derivative(t, xm)
        ) / (2 * step)
    jac_err = float(np.max(np.abs(analytic - numeric)))
    print("\n2. the Jacobian is differentiated, not estimated")
    print(f"   max |analytic - central differences| = {jac_err:.2e}")
    assert jac_err < JAC_TOL, f"analytic Jacobian disagrees by {jac_err:.3g}"

    # ---- 3. speedup against block count ------------------------------------
    print("\n3. the speedup is per-block dispatch going away")
    print("   blocks   unfused      fused    speedup")
    sizes, speedups = [], []
    for n in CHAIN_SIZES:
        sys_n, _ = lag_chain(n)
        fused_n = sys_n.fuse()
        xn = np.zeros(sys_n.total_num_states)
        slow = _per_call_us(sys_n.derivative, 1.0, xn, 600)
        fast = _per_call_us(fused_n.derivative, 1.0, xn, 600)
        sizes.append(n)
        speedups.append(slow / fast)
        print(f"   {n:6}  {slow:8.1f} us {fast:8.1f} us   {slow / fast:6.1f}x")
    # the claim being made: this is dispatch going away, so a bigger
    # diagram must gain MORE, not the same. If it ever stops growing, the
    # saving was something else and this example is measuring noise.
    assert speedups[-1] > speedups[0], (
        f"speedup did not grow with block count: {speedups[0]:.1f}x at "
        f"{sizes[0]} blocks, {speedups[-1]:.1f}x at {sizes[-1]}"
    )

    # ---- 4. the same trajectory, end to end --------------------------------
    sys_a, out_a = lag_chain(12)
    t0 = time.perf_counter()
    res_a = Simulator(sys_a).run(t_start=0.0, t_final=20.0)
    wall_a = time.perf_counter() - t0

    sys_b, out_b = lag_chain(12)
    sys_b.fuse()
    t0 = time.perf_counter()
    res_b = Simulator(sys_b).run(t_start=0.0, t_final=20.0)
    wall_b = time.perf_counter() - t0

    ya = np.asarray(res_a[out_a]).ravel()
    yb = np.asarray(res_b[out_b]).ravel()
    same_grid = res_a.t.shape == res_b.t.shape and np.array_equal(res_a.t, res_b.t)
    traj_err = float(np.max(np.abs(ya - yb))) if same_grid else float("nan")

    print("\n4. a whole run, fused and not")
    print(f"   unfused {wall_a * 1e3:7.1f} ms")
    print(f"   fused   {wall_b * 1e3:7.1f} ms   -> {wall_a / wall_b:.1f}x")
    print(f"   solver took the same steps: {same_grid}")
    print(f"   max |trajectory difference| = {traj_err:.3e}")
    assert same_grid, "the fused run took different steps"
    assert traj_err == 0.0, f"fused trajectory differs by {traj_err:.3g}"

    # ---- 5. the continuous subgraph between the clocked blocks -------------
    sys_c, out_c = sampled_loop()
    t0 = time.perf_counter()
    res_c = Simulator(sys_c).run(t_start=0.0, t_final=1.0)
    wall_c = time.perf_counter() - t0

    sys_d, out_d = sampled_loop()
    fused_sampled = sys_d.fuse()
    t0 = time.perf_counter()
    res_d = Simulator(sys_d).run(t_start=0.0, t_final=1.0)
    wall_d = time.perf_counter() - t0

    yc = np.asarray(res_c[out_c]).ravel()
    yd = np.asarray(res_d[out_d]).ravel()
    sampled_err = float(np.max(np.abs(yc - yd)))
    held = ", ".join(b.name for b in fused_sampled.held_blocks)

    print("\n5. a sampled-data loop: the hold is the cut, not a refusal")
    print(f"   held block(s): {held} -> parameter(s) {fused_sampled.p}")
    print(f"   dx/dt = {list(fused_sampled.derivative_expr)}")
    print(
        f"   unfused {wall_c * 1e3:7.1f} ms   {res_c.stats.output_passes:6d} output passes"
    )
    print(
        f"   fused   {wall_d * 1e3:7.1f} ms   {res_d.stats.output_passes:6d} output passes"
    )
    print(
        f"   -> {wall_c / wall_d:.1f}x, on {res_d.stats.regions} regions "
        f"and the same {res_d.stats.nfev} RHS evaluations"
    )
    print(f"   max |trajectory difference| = {sampled_err:.3e}")
    assert fused_sampled.n_held == 1, "the hold should be the only parameter"
    assert res_c.stats.nfev == res_d.stats.nfev, "the solver did different work"
    assert sampled_err < ROUNDOFF, f"the held run differs by {sampled_err:.3g}"
    # the point of the exercise: the interpreted pass survives only at
    # the ticks, where the sample is actually taken
    assert res_d.stats.output_passes < res_c.stats.output_passes / 5, (
        f"the output pass was not removed from the inner loop: "
        f"{res_c.stats.output_passes} -> {res_d.stats.output_passes}"
    )

    # ---- 6. what it refuses -------------------------------------------------
    print("\n6. what fusion refuses, and why it says so out loud")
    refusals = []
    for label, build in (
        ("a table lookup", table_system),
        ("an interpolating hold", ramping_hold_system),
    ):
        try:
            build().fuse()
        except FusionError as exc:
            refusals.append((label, str(exc)))
            print(f"   {label:22} {exc}")
        else:  # pragma: no cover - would be a real bug
            raise AssertionError(f"{label} should not be fusible")
    assert len(refusals) == 2

    _plot(sizes, speedups, res_a, ya, res_b, yb, show_plot=show_plot)
    return fused_loop, sizes, speedups


def _plot(sizes, speedups, res_a, ya, res_b, yb, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not available -- skipping the plot")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("System.fuse(): the same model, one expression instead of many calls")

    ax1.plot(res_a.t, ya, lw=2.4, label="unfused")
    ax1.plot(res_b.t, yb, "k--", lw=1.1, label="fused")
    ax1.set_xlabel("t [s]")
    ax1.set_ylabel("output of a 12-lag chain")
    ax1.set_title("1. identical trajectories\n(max difference exactly 0)", fontsize=9)
    ax1.legend(fontsize=8)

    ax2.plot(sizes, speedups, "o-", lw=2)
    ax2.set_xlabel("blocks in the diagram")
    ax2.set_ylabel("speedup, per derivative evaluation")
    ax2.set_title("2. the win is dispatch, so it grows\nwith block count", fontsize=9)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"\nplot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
