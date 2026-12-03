"""
Mass matrices: `M(t, x, u) dx/dt = derivative(...)`.

A block whose dynamics come out of a Lagrangian, a nodal analysis or
any other assembly gets its derivative implicitly -- the natural form
is `M xdot = rhs`, not `xdot = f`. These tests check that the engine
does the solve, that it agrees with inverting M by hand, and that a
singular M is reported as the modelling error it is rather than as a
LinAlgError from inside the solver.
"""

import numpy as np
import pytest

from blocksim import (
    Block,
    Constant,
    MassMatrixError,
    ScipySolver,
    Simulator,
    StateSpace,
    Step,
    System,
)

# 2-DOF spring/mass, written in generalized coordinates so the inertia
# matrix is coupled -- the case the feature exists for
M2 = np.array([[2.0, 0.5], [0.5, 1.0]])
K2 = np.array([[30.0, -10.0], [-10.0, 20.0]])
Q0 = np.array([0.1, -0.05, 0.0, 0.0])  # [q1, q2, qd1, qd2]


class TwoDof(Block):
    """M qdd + K q = 0, left in implicit form."""

    def __init__(self, name=None):
        super().__init__(num_inputs=0, num_outputs=4, num_states=4, name=name)
        self.x0 = Q0.copy()

    def derivative(self, t, x):
        return np.concatenate([x[2:], -K2 @ x[:2]])

    def output(self, t, x):
        return x

    def mass_matrix(self, t):
        block = np.eye(4)
        block[2:, 2:] = M2
        return block


def two_dof_reference():
    """The same system with M inverted by hand, as a StateSpace."""
    A = np.zeros((4, 4))
    A[:2, 2:] = np.eye(2)
    A[2:, :2] = -np.linalg.solve(M2, K2)
    return StateSpace(A, np.zeros((4, 1)), np.eye(4), x0=Q0.copy(), name="reference")


def run(block, t_final=4.0, driver=None):
    sys = System()
    sys.add(block)
    if block.num_inputs:
        src = sys.add(driver if driver is not None else Constant(0.0, name="u"))
        sys.connect(src, 0, block, 0)
    sys.compile()
    sim = Simulator(sys, solver=ScipySolver(method="RK45", rtol=1e-10, atol=1e-12))
    result = sim.run(0.0, t_final)
    return sys, result


# --------------------------------------------------------------------------
# it solves the right system
# --------------------------------------------------------------------------
def test_matches_inverting_the_mass_matrix_by_hand():
    sys_m, res_m = run(TwoDof(name="implicit"))
    sys_r, res_r = run(two_dof_reference())

    implicit = res_m.y[: sys_m.total_num_outputs, :]
    explicit = np.vstack([np.interp(res_m.t, res_r.t, res_r.y[k, :]) for k in range(4)])
    assert np.allclose(implicit, explicit, rtol=1e-5, atol=1e-7)


def test_energy_is_conserved():
    """0.5 qd' M qd + 0.5 q' K q is constant for the undamped system --
    a check on the physics, not just on agreement between two codes."""
    _, res = run(TwoDof(name="implicit"), t_final=6.0)
    q, qd = res.y[:2, :], res.y[2:4, :]
    energy = 0.5 * np.einsum("ik,ij,jk->k", qd, M2, qd) + 0.5 * np.einsum(
        "ik,ij,jk->k", q, K2, q
    )
    assert np.ptp(energy) / energy[0] < 1e-4


def test_identity_mass_matrix_changes_nothing():
    class Plain(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=0, num_outputs=1, num_states=1, name=name)
            self.x0 = np.array([1.0])

        def derivative(self, t, x):
            return -0.7 * x

        def output(self, t, x):
            return x

    class WithIdentity(Plain):
        def mass_matrix(self):
            return np.eye(1)

    _, plain = run(Plain(name="plain"), t_final=3.0)
    _, identity = run(WithIdentity(name="identity"), t_final=3.0)
    assert np.allclose(
        plain.y[0, -1], np.interp(plain.t[-1], identity.t, identity.y[0, :]), rtol=1e-8
    )


def test_state_dependent_mass_matrix():
    """A configuration-dependent inertia -- the pendulum-like case --
    against the same model with the solve written out."""

    class Implicit(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=0, num_outputs=2, num_states=2, name=name)
            self.x0 = np.array([0.4, 0.0])

        def derivative(self, t, x):
            return np.array([x[1], -9.81 * np.sin(x[0])])

        def output(self, t, x):
            return x

        def mass_matrix(self, x):
            inertia = 1.0 + 0.5 * np.cos(x[0]) ** 2
            return np.array([[1.0, 0.0], [0.0, inertia]])

    class Explicit(Implicit):
        def derivative(self, t, x):
            inertia = 1.0 + 0.5 * np.cos(x[0]) ** 2
            return np.array([x[1], -9.81 * np.sin(x[0]) / inertia])

        def mass_matrix(self, x):  # back to the default
            return np.eye(2)

    _, implicit = run(Implicit(name="implicit"), t_final=3.0)
    _, explicit = run(Explicit(name="explicit"), t_final=3.0)
    assert np.allclose(
        implicit.y[0, :],
        np.interp(implicit.t, explicit.t, explicit.y[0, :]),
        rtol=1e-5,
        atol=1e-7,
    )


def test_mass_matrix_can_read_the_input():
    """M may depend on u, like a variable-inertia load."""

    class Variable(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=1, num_outputs=1, num_states=1, name=name)
            self.x0 = np.array([1.0])

        def derivative(self, t, x):
            return -x

        def output(self, t, x):
            return x

        def mass_matrix(self, u):
            return np.array([[1.0 + u[0]]])

    sys, res = run(Variable(name="var"), t_final=2.0, driver=Constant(3.0, name="u"))
    # 4 xdot = -x  ->  x(t) = exp(-t/4)
    assert res.y[0, -1] == pytest.approx(np.exp(-2.0 / 4.0), rel=1e-5)


# --------------------------------------------------------------------------
# caching
# --------------------------------------------------------------------------
def test_constant_mass_matrix_is_factorized_once():
    class Cached(TwoDof):
        mass_matrix_is_constant = True

    block = Cached(name="cached")
    assert block._mass_lu is None
    sys, cached = run(block, t_final=4.0)
    assert block._mass_lu is not None

    _, plain = run(TwoDof(name="plain"), t_final=4.0)
    assert np.allclose(
        cached.y[0, :],
        np.interp(cached.t, plain.t, plain.y[0, :]),
        rtol=1e-6,
        atol=1e-8,
    )


# --------------------------------------------------------------------------
# failure modes
# --------------------------------------------------------------------------
def test_singular_mass_matrix_is_reported_before_the_run():
    class Singular(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=0, num_outputs=2, num_states=2, name=name)
            self.x0 = np.array([1.0, 0.0])

        def derivative(self, t, x):
            return np.array([-x[0], x[0] - x[1]])

        def output(self, t, x):
            return x

        def mass_matrix(self):
            return np.array([[1.0, 0.0], [0.0, 0.0]])  # index-1 DAE

    sys = System()
    sys.add(Singular(name="dae"))
    sys.compile()
    with pytest.raises(MassMatrixError, match="singular"):
        Simulator(sys).run(0.0, 1.0)


def test_wrong_shape_is_rejected():
    class BadShape(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=0, num_outputs=2, num_states=2, name=name)
            self.x0 = np.zeros(2)

        def derivative(self, t, x):
            return -x

        def output(self, t, x):
            return x

        def mass_matrix(self):
            return np.eye(3)

    sys = System()
    sys.add(BadShape(name="bad"))
    sys.compile()
    with pytest.raises(MassMatrixError, match="shape"):
        Simulator(sys).run(0.0, 1.0)


# --------------------------------------------------------------------------
# assembly and structure
# --------------------------------------------------------------------------
def test_system_mass_matrix_is_block_diagonal():
    """Blocks own disjoint state slices, so assembly is block diagonal
    and everything without a mass matrix stays identity."""
    sys = System()
    implicit = sys.add(TwoDof(name="implicit"))
    plain = sys.add(StateSpace([[-1.0]], [[1.0]], [[1.0]], name="plain"))
    src = sys.add(Step(step_time=1.0, step_value=1.0, name="u"))
    sys.connect(src, 0, plain, 0)
    sys.compile()

    M = sys.mass_matrix(0.0, sys.initial())
    idx = sys.blocks_spec[implicit].state_index
    assert np.allclose(M[np.ix_(idx, idx)][2:, 2:], M2)
    other = sys.blocks_spec[plain].state_index
    assert np.allclose(M[np.ix_(other, other)], np.eye(1))
    assert not M[np.ix_(idx, other)].any()


def test_sparsity_accounts_for_the_coupling_m_introduces():
    """M^-1 mixes a block's rows, so the pattern must couple them even
    when the right-hand side does not."""

    class Coupled(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=0, num_outputs=2, num_states=2, name=name)
            self.x0 = np.array([1.0, 1.0])

        def derivative(self, t, x):
            return np.array([-x[0], -2.0 * x[1]])  # diagonal rhs

        def output(self, t, x):
            return x

        def mass_matrix(self):
            return np.array([[1.0, 0.4], [0.4, 1.0]])  # but M is not

    sys = System()
    sys.add(Coupled(name="c"))
    sys.compile()

    pattern = sys.jacobian_sparsity()
    assert pattern.all(), "M couples both states; the pattern must say so"

    # and it really is a superset of what finite differences see
    x = np.array([0.3, -0.7])
    f0 = np.asarray(sys.derivative(0.0, x))
    for j in range(2):
        xp = x.copy()
        xp[j] += 1e-6
        touched = np.abs(np.asarray(sys.derivative(0.0, xp)) - f0) > 1e-9
        assert not (touched & ~pattern[:, j]).any()
