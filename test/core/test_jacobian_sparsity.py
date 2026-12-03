"""
Jacobian sparsity: the structure of df/dx read off the block diagram.

Every test here guards the one property an implicit solver actually
depends on -- the predicted pattern must be a SUPERSET of the true
one. A spurious entry only costs work; a missing entry would hand
scipy a wrong Jacobian and corrupt the step.
"""

import numpy as np
import pytest

from blocksim import (
    Constant,
    Gain,
    Integrator,
    ScipySolver,
    Simulator,
    StateSpace,
    Step,
    Sum,
    System,
    TransferFunction,
    WiringError,
)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def numerical_pattern(system, samples=15, tol=1e-9, seed=0):
    """Structure of df/dx measured by finite differences at random
    (t, x), unioned over several points so a single unlucky sample
    cannot hide a dependency behind a zero derivative."""
    n = system.total_num_states
    found = np.zeros((n, n), dtype=bool)
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        t = float(rng.uniform(0.0, 3.0))
        x = rng.normal(size=n)
        f0 = np.asarray(system.derivative(t, x), dtype=float)
        for j in range(n):
            xp = x.copy()
            h = 1e-6 * max(1.0, abs(x[j]))
            xp[j] += h
            fp = np.asarray(system.derivative(t, xp), dtype=float)
            found[:, j] |= np.abs(fp - f0) > tol
    return found


def assert_superset(system):
    """The predicted pattern covers everything finite differences see."""
    predicted = system.jacobian_sparsity()
    measured = numerical_pattern(system)
    missing = measured & ~predicted
    assert not missing.any(), (
        f"sparsity misses {int(missing.sum())} real dependencies at "
        f"{list(zip(*np.nonzero(missing)))}"
    )


def double_integrator_loop():
    """ref -> (+-) -> K -> 1/s -> 1/s -> y, y fed back."""
    sys = System()
    ref = Step(step_time=1.0, step_value=2.0, name="ref")
    err = Sum(signs="+-", name="err")
    ctl = Gain(K=4.0, name="ctl")
    i1 = Integrator(name="i1")
    i2 = Integrator(name="i2")
    for blk in (ref, err, ctl, i1, i2):
        sys.add(blk)
    sys.connect(ref, 0, err, 0)
    sys.connect(i2, 0, err, 1)
    sys.connect(err, 0, ctl, 0)
    sys.connect(ctl, 0, i1, 0)
    sys.connect(i1, 0, i2, 0)
    return sys.compile(), (i1, i2)


def lag_chain(n_lags, tau=0.3):
    """n first-order lags in series: a banded, obviously sparse system."""
    sys = System()
    src = Step(step_time=0.1, step_value=1.0, name="u")
    sys.add(src)
    lags = []
    upstream = src
    for k in range(n_lags):
        err = Sum(signs="+-", name=f"e{k}")
        gain = Gain(K=1.0 / tau, name=f"g{k}")
        integ = Integrator(name=f"x{k}")
        for blk in (err, gain, integ):
            sys.add(blk)
        sys.connect(upstream, 0, err, 0)
        sys.connect(integ, 0, err, 1)
        sys.connect(err, 0, gain, 0)
        sys.connect(gain, 0, integ, 0)
        lags.append(integ)
        upstream = integ
    return sys.compile(), lags


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------
def test_no_states_gives_empty_pattern():
    sys = System()
    src = Constant(value=1.0, name="c")
    gain = Gain(K=2.0, name="g")
    sys.add(src)
    sys.add(gain)
    sys.connect(src, 0, gain, 0)
    sys.compile()
    assert sys.jacobian_sparsity().shape == (0, 0)


def test_double_integrator_pattern_is_exact():
    sys, (i1, i2) = double_integrator_loop()
    a = sys.blocks_spec[i1].state_index[0]
    b = sys.blocks_spec[i2].state_index[0]

    pattern = sys.jacobian_sparsity()
    # dx_i1 = K*(ref - x_i2) -> depends on i2 only
    # dx_i2 = x_i1           -> depends on i1 only
    expected = np.zeros((2, 2), dtype=bool)
    expected[a, b] = True
    expected[b, a] = True
    assert np.array_equal(pattern, expected)


def test_independent_chains_stay_decoupled():
    """Two diagrams in one System must not appear to see each other."""
    sys = System()
    firsts, seconds = [], []
    for tag, bucket in (("a", firsts), ("b", seconds)):
        src = Step(step_time=0.5, step_value=1.0, name=f"u{tag}")
        i1 = Integrator(name=f"i1{tag}")
        i2 = Integrator(name=f"i2{tag}")
        for blk in (src, i1, i2):
            sys.add(blk)
        sys.connect(src, 0, i1, 0)
        sys.connect(i1, 0, i2, 0)
        bucket.extend((i1, i2))
    sys.compile()

    pattern = sys.jacobian_sparsity()
    idx_a = [sys.blocks_spec[b].state_index[0] for b in firsts]
    idx_b = [sys.blocks_spec[b].state_index[0] for b in seconds]
    assert not pattern[np.ix_(idx_a, idx_b)].any()
    assert not pattern[np.ix_(idx_b, idx_a)].any()
    assert_superset(sys)


def test_lag_chain_is_bidiagonal():
    n = 6
    sys, lags = lag_chain(n)
    order = [sys.blocks_spec[b].state_index[0] for b in lags]
    pattern = sys.jacobian_sparsity()[np.ix_(order, order)]

    expected = np.eye(n, dtype=bool)
    # each lag also sees the one feeding it
    expected[np.arange(1, n), np.arange(n - 1)] = True
    assert np.array_equal(pattern, expected)
    assert_superset(sys)


def test_state_space_uses_its_own_matrices():
    """A block that knows its structure must beat signature inspection."""
    A = np.array([[-1.0, 0.0], [0.0, -2.0]])  # no cross-coupling
    B = np.array([[1.0], [0.0]])  # only state 0 is driven
    C = np.eye(2)
    ss = StateSpace(A, B, C, name="plant")

    sys = System()
    src = Step(step_time=0.5, step_value=1.0, name="u")
    sys.add(src)
    sys.add(ss)
    sys.connect(src, 0, ss, 0)
    sys.compile()

    assert np.array_equal(sys.jacobian_sparsity(), np.eye(2, dtype=bool))
    assert_superset(sys)


def test_transfer_function_inherits_the_hook():
    """tf2ss gives a companion form -- sparse, and it should show."""
    tf = TransferFunction(num=[1.0], den=[1.0, 3.0, 3.0, 1.0], name="G")
    sys = System()
    src = Step(step_time=0.5, step_value=1.0, name="u")
    sys.add(src)
    sys.add(tf)
    sys.connect(src, 0, tf, 0)
    sys.compile()

    pattern = sys.jacobian_sparsity()
    assert pattern.sum() < pattern.size  # not the dense fallback
    assert np.array_equal(pattern, tf.A != 0)
    assert_superset(sys)


def test_algebraic_loop_couples_the_whole_group():
    """Inside a loop everything is solved at once, so the members share
    one dependency set. Conservative, and it must still be a superset."""
    sys = System()
    src = Step(step_time=0.2, step_value=1.0, name="u")
    err = Sum(signs="+-", name="err")
    gain = Gain(K=2.0, name="K")  # gain -> err -> gain is a feedthrough cycle
    integ = Integrator(name="i")
    for blk in (src, err, gain, integ):
        sys.add(blk)
    sys.connect(src, 0, err, 0)
    sys.connect(gain, 0, err, 1)
    sys.connect(err, 0, gain, 0)
    sys.connect(gain, 0, integ, 0)
    sys.compile()

    assert any(type(step).__name__ == "AlgebraicGroup" for step in sys.eval_plan)
    assert_superset(sys)


def test_pattern_is_recomputed_after_rewiring():
    sys, (i1, i2) = double_integrator_loop()
    first = sys.jacobian_sparsity()

    extra = Integrator(name="i3")
    sys.add(extra)
    sys.connect(i2, 0, extra, 0)
    sys.compile()
    second = sys.jacobian_sparsity()

    assert first.shape == (2, 2)
    assert second.shape == (3, 3)


def test_bad_hook_shape_is_rejected():
    class Wrong(Integrator):
        def derivative_pattern(self):
            return np.zeros((3, 3), dtype=bool), np.zeros((3, 3), dtype=bool)

    sys = System()
    src = Step(step_time=0.5, step_value=1.0, name="u")
    bad = Wrong(name="bad")
    sys.add(src)
    sys.add(bad)
    sys.connect(src, 0, bad, 0)
    sys.compile()

    with pytest.raises(WiringError, match="derivative_pattern"):
        sys.jacobian_sparsity()


# --------------------------------------------------------------------------
# solver plumbing
# --------------------------------------------------------------------------
def test_explicit_methods_get_no_pattern():
    """RK45 and friends never form a Jacobian, and scipy warns about
    arguments a method cannot use -- so they must not be given one."""
    sys, _ = lag_chain(4)
    for method in ("RK45", "DOP853", "LSODA"):
        solver = ScipySolver(method=method)
        solver.prepare(sys)
        assert solver.jac_sparsity is None


def test_implicit_methods_get_a_sparse_pattern():
    sys, _ = lag_chain(8)
    solver = ScipySolver(method="BDF")
    solver.prepare(sys)
    assert solver.jac_sparsity is not None
    assert solver.jac_sparsity.shape == (8, 8)
    assert solver.jac_sparsity.nnz == 15  # diagonal + one subdiagonal


def test_use_sparsity_false_opts_out():
    sys, _ = lag_chain(8)
    solver = ScipySolver(method="BDF", use_sparsity=False)
    solver.prepare(sys)
    assert solver.jac_sparsity is None


def test_fully_coupled_system_skips_the_pattern():
    """A row touching every state forces one column group per state,
    which is the dense Jacobian plus overhead -- not worth it."""
    n = 4
    dense = StateSpace(np.ones((n, n)), np.zeros((n, 1)), np.eye(n), name="dense")
    src = Constant(value=0.0, name="c")
    sys = System()
    sys.add(src)
    sys.add(dense)
    sys.connect(src, 0, dense, 0)
    sys.compile()

    solver = ScipySolver(method="BDF")
    solver.prepare(sys)
    assert solver.jac_sparsity is None


def test_prepare_runs_and_results_match_without_it():
    """End to end: the pattern must not change the answer."""
    trajectories = []
    for use_sparsity in (False, True):
        sys, lags = lag_chain(5)
        sim = Simulator(sys, solver=ScipySolver(method="BDF", rtol=1e-9, atol=1e-11))
        sim.solver.use_sparsity = use_sparsity
        result = sim.run(t_start=0.0, t_final=4.0)
        assert (sim.solver.jac_sparsity is not None) == use_sparsity
        last = sys.blocks_spec[lags[-1]].output_index[0]
        trajectories.append((result.t, result.y[last, :]))

    (t_dense, y_dense), (t_sparse, y_sparse) = trajectories
    y_at_dense_times = np.interp(t_dense, t_sparse, y_sparse)
    assert np.allclose(y_dense, y_at_dense_times, rtol=1e-4, atol=1e-6)
