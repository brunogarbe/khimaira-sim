"""Constrained multibody mechanisms as blocksim blocks.

A mechanism with kinematic constraints is a differential-algebraic equation
(DAE)::

    M(q) q'' = Q(t, q, q') + G(q)^T lambda      (equations of motion)
    g(q) = 0                                     (holonomic constraints)

with q the (possibly redundant) generalized coordinates, M the mass matrix,
Q the applied generalized forces, g the constraint vector, G = dg/dq its
Jacobian, and lambda the Lagrange multipliers (the constraint forces are
G^T lambda). blocksim integrates ODEs, so ConstrainedMechanism reduces the
index-3 DAE to an ODE the usual way::

  * differentiate g(q)=0 twice -> the ACCELERATION constraint
        G q'' = -Gdot q'      (Gdot q' is the directional derivative of G
                               along q', computed analytically or by finite
                               differences)
  * solve the saddle-point / KKT system for (q'', lambda) at every step
        [ M   -G^T ] [ q''    ]   [ Q     ]
        [ G    0   ] [ lambda ] = [ gamma ]
  * add BAUMGARTE stabilization to gamma so integration error does not let
    the state drift off the constraint manifold:
        gamma = -Gdot q' - 2 alpha (G q') - beta^2 g

The result is a plain continuous block: solve_ivp / SimulatorClaude
integrate it like anything else, and events can be layered on top for
contact / joint limits.

State layout : x = [q (n), q' (n)]              -> 2n continuous states
Output layout: [q (n), q' (n), lambda (m)]      -> 2n + m outputs
"""

import numpy as np

from .core import Block

__all__ = ["ConstrainedMechanism"]


class ConstrainedMechanism(Block):
    """A constrained multibody mechanism.
    
    Parameters
    ----------
    mass
        the (n x n) mass matrix -- a constant array, or a callable
                q -> M(q) for configuration-dependent inertia.
    forces
        callable (t, q, qd) -> Q, the applied generalized forces
                (n,). Default: no applied force (zeros).
    constraint
        callable q -> g(q), the holonomic constraints (m,). Omit for
                an unconstrained system (m = 0).
    jacobian
        callable q -> G(q) = dg/dq, shape (m, n). Omitted ->
                central finite differences of `constraint`.
    q0, qd0
        initial positions / velocities (n,). q0 SHOULD satisfy
                g(q0)=0 and qd0 should satisfy G(q0) qd0 = 0 (consistent
                initial conditions); Baumgarte will pull small violations
                back but cannot invent the manifold.
    alpha,beta
        Baumgarte velocity / position feedback gains (use alpha ~
                beta for critical damping of the constraint error). Larger
                = stiffer correction; too large stiffens the ODE.
    names
        optional per-coordinate labels for the position outputs.
    fd_eps
        finite-difference step for the Jacobian / its time
                derivative when `jacobian` is not supplied.
    
    Notes
    -----
    Outputs (in order): q[0..n-1], qd[0..n-1], lambda[0..m-1]. The Lagrange
    multipliers give the constraint forces (G^T lambda), e.g. the rod
    tension in a pendulum.
    """

    def __init__(
        self,
        mass,
        forces=None,
        constraint=None,
        jacobian=None,
        q0=None,
        qd0=None,
        alpha=10.0,
        beta=10.0,
        names=None,
        fd_eps=1e-7,
        fd2_eps=1e-4,
        name=None,
    ):
        mass_arr = None if callable(mass) else np.atleast_2d(np.asarray(mass, float))
        self._mass_fn = mass if callable(mass) else None
        self._M_const = mass_arr

        # dimensions
        if q0 is not None:
            q0 = np.atleast_1d(np.asarray(q0, float))
            n = q0.size
        elif mass_arr is not None:
            n = mass_arr.shape[0]
            q0 = np.zeros(n)
        else:
            raise ValueError(
                "give q0 (or a constant mass matrix) to fix the number of coordinates"
            )
        qd0 = np.zeros(n) if qd0 is None else np.atleast_1d(np.asarray(qd0, float))

        self.n = n
        self._forces = forces
        self._con = (
            (lambda q: np.atleast_1d(np.asarray(constraint(q), float)))
            if constraint is not None
            else None
        )
        self._jac = jacobian
        self.alpha, self.beta = alpha, beta
        self.fd_eps, self.fd2_eps = fd_eps, fd2_eps

        # number of constraints, probed once
        self.m = 0 if self._con is None else self._con(q0).size

        pos_names = names or [f"q{i}" for i in range(n)]
        out_ports = (
            [(nm, None) for nm in pos_names]
            + [(f"v{i}", None) for i in range(n)]
            + [(f"lambda{i}", None) for i in range(self.m)]
        )

        super().__init__(
            num_outputs=2 * n + self.m,
            num_states=2 * n,
            name=name or "mechanism",
            states=[(f"q{i}", None) for i in range(n)]
            + [(f"v{i}", None) for i in range(n)],
            outputs=out_ports,
        )
        self.x0 = np.concatenate([q0, qd0])

    # ---- constraint Jacobian and its directional time derivative ----------
    def _G(self, q):
        if self._jac is not None:
            return np.atleast_2d(np.asarray(self._jac(q), float))
        # central finite difference of the constraint vector
        G = np.zeros((self.m, self.n))
        e = self.fd_eps
        for j in range(self.n):
            qp = q.copy()
            qp[j] += e
            qm = q.copy()
            qm[j] -= e
            G[:, j] = (self._con(qp) - self._con(qm)) / (2.0 * e)
        return G

    def _Gdot_qd(self, q, qd):
        # Gdot qd = (dG/dt) qd, the convective term of the acceleration
        # constraint. (Gdot qd)_i = qd^T H_i qd with H_i the Hessian of the
        # i-th constraint -- i.e. the SECOND directional derivative of g
        # along qd.
        if self._jac is not None:
            # analytic Jacobian available: ONE central difference of G along
            # qd (exact when G is affine in q, as for distance/quadratic
            # constraints; small truncation otherwise)
            e = self.fd_eps
            Gp = np.atleast_2d(np.asarray(self._jac(q + e * qd), float))
            Gm = np.atleast_2d(np.asarray(self._jac(q - e * qd), float))
            return (Gp - Gm) @ qd / (2.0 * e)
        # no Jacobian: take the second directional derivative of the
        # CONSTRAINT directly. Differencing G (itself a finite difference of
        # g) would nest two finite differences and amplify rounding noise by
        # ~1/eps^2 -- which starves the adaptive solver into micro-steps.
        h = self.fd2_eps  # ~ eps^(1/4): balances h^2 vs eps/h^2
        gp = self._con(q + h * qd)
        g0 = self._con(q)
        gm = self._con(q - h * qd)
        return (gp - 2.0 * g0 + gm) / (h * h)

    # ---- the KKT solve, shared by derivative() and output() ----------------
    def _solve(self, t, q, qd):
        M = self._mass_fn(q) if self._mass_fn is not None else self._M_const
        M = np.atleast_2d(np.asarray(M, float))
        Q = (
            np.asarray(self._forces(t, q, qd), float)
            if self._forces is not None
            else np.zeros(self.n)
        )

        if self.m == 0:  # unconstrained: M q'' = Q
            return np.linalg.solve(M, Q), np.zeros(0)

        G = self._G(q)
        g = self._con(q)
        gd = G @ qd  # velocity-level constraint
        gamma = -self._Gdot_qd(q, qd) - 2.0 * self.alpha * gd - self.beta**2 * g

        n, m = self.n, self.m
        A = np.zeros((n + m, n + m))
        A[:n, :n] = M
        A[:n, n:] = -G.T
        A[n:, :n] = G
        rhs = np.concatenate([Q, gamma])
        sol = np.linalg.solve(A, rhs)
        return sol[:n], sol[n:]  # (q'', lambda)

    # ---- engine hooks ------------------------------------------------------
    def derivative(self, t, x):
        q, qd = x[: self.n], x[self.n :]
        qdd, _ = self._solve(t, q, qd)
        return np.concatenate([qd, qdd])

    def output(self, t, x):
        q, qd = x[: self.n], x[self.n :]
        _, lam = self._solve(t, q, qd)
        return np.concatenate([q, qd, lam])

    # ---- convenience slicing on a recorded trajectory ----------------------
    def positions(self, result):
        """The n position channels from a SimulationResult."""
        rows = [result._row_of(self, i) for i in range(self.n)]
        return result.y[rows, :]

    def velocities(self, result):
        rows = [result._row_of(self, self.n + i) for i in range(self.n)]
        return result.y[rows, :]

    def multipliers(self, result):
        rows = [result._row_of(self, 2 * self.n + i) for i in range(self.m)]
        return result.y[rows, :]
