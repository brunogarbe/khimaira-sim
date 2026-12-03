"""
Structural dynamics: flexible bodies by modal superposition and by
finite elements.

A flexible body has infinitely many degrees of freedom and you never
want all of them. Two ways to cut it down live here, and they answer
different questions.

**Modal.** `BeamModes` gives the exact mode shapes and natural
frequencies of a uniform Euler-Bernoulli beam under the standard
boundary conditions, from the transcendental roots of the frequency
equation. `ModalBody` then integrates a handful of those modes as
independent damped oscillators driven by the forces projected onto them:

    q_n'' + 2 zeta_n omega_n q_n' + omega_n^2 q_n = phi_n(x_f) F

That is two states per mode, whatever the geometry, and it is the right
model when you know which modes matter -- a wing's first bending and
torsion, an arm's first link mode -- and want them coupled into a
control loop.

**Finite element.** `FiniteElementBeam` assembles the consistent mass
and stiffness matrices of a chain of two-node beam elements and hands
back a state-space. That is 2 states per node rather than 2 per mode, so
it is the more expensive answer -- but it needs no prior knowledge of
which modes matter, it takes any boundary condition and any load
position, and its own eigenvalues *are* the modal answer, which is what
makes it the thing to check `BeamModes` against.

`LumpedChain` is the third, blunter option: n masses and springs in a
line. It is what a discretized rod is, it converges to the continuous
answer slowly, and it is the easiest model to reason about when the
structure is genuinely a chain rather than a beam.

SI throughout: metres, newtons, kilograms, Pa for modulus.
"""

import numpy as np

from .core import Block

__all__ = [
    "BeamModes",
    "FiniteElementBeam",
    "LumpedChain",
    "ModalBody",
    "rayleigh_damping",
]

#: `beta_n L` roots of the frequency equation, per boundary condition.
#: These are transcendental -- cos(bL)cosh(bL) = -1 for a cantilever --
#: so they are tabulated rather than derived at run time, to the
#: precision anyone needs.
BETA_L = {
    #: clamped one end, free the other
    "cantilever": (1.87510407, 4.69409113, 7.85475744, 10.99554073, 14.13716839),
    #: pinned both ends: exactly n pi
    "simply_supported": tuple(n * np.pi for n in range(1, 6)),
    #: free both ends, rigid-body modes excluded
    "free_free": (4.73004074, 7.85320462, 10.99560784, 14.13716549, 17.27875966),
    #: clamped both ends -- the same roots as free-free, which is not a
    #: coincidence: the two problems are adjoint
    "clamped_clamped": (4.73004074, 7.85320462, 10.99560784, 14.13716549, 17.27875966),
}


def rayleigh_damping(omega, alpha=0.0, beta=1e-4):
    """Modal damping ratios from proportional damping `C = alpha M + beta K`.

        zeta_n = alpha / (2 omega_n) + beta omega_n / 2

    The mass term damps low frequencies and the stiffness term high ones,
    which is why the pair is fitted to two measured modes and why a
    single ratio applied to everything is usually the honest alternative.
    """
    omega = np.asarray(omega, dtype=float)
    safe = np.where(omega > 0.0, omega, 1.0)
    return np.where(omega > 0.0, alpha / (2.0 * safe) + beta * safe / 2.0, 0.0)


# ==============================================================================
# analytic beam modes
# ==============================================================================
class BeamModes:
    """Mode shapes and natural frequencies of a uniform beam.

    Euler-Bernoulli: shear deformation and rotary inertia neglected,
    which is right when the beam is slender (length more than about ten
    times its depth) and wrong in an interesting way when it is not.

        omega_n = (beta_n L)^2 sqrt(EI / (rho A L^4))

    `second_moment` is the second moment of area, the `I` of `EI`.
    Shapes are mass-normalized, so `integral rho A phi_n^2 dx = 1` and
    the modal equations come out with unit generalized mass -- which is
    what makes `ModalBody` able to write them as plain oscillators.
    """

    def __init__(
        self,
        length=1.0,
        E=200e9,
        second_moment=8.33e-10,
        density=7850.0,
        area=1e-4,
        condition="cantilever",
        n_modes=3,
    ):
        if condition not in BETA_L:
            raise ValueError(
                f"unknown boundary condition {condition!r}; use one of {sorted(BETA_L)}"
            )
        if not 1 <= n_modes <= len(BETA_L[condition]):
            raise ValueError(
                f"n_modes must be 1..{len(BETA_L[condition])} for {condition}"
            )
        if min(length, E, second_moment, density, area) <= 0.0:
            raise ValueError("every beam property must be positive")

        self.length = float(length)
        self.E = float(E)
        self.I = float(second_moment)
        self.density = float(density)
        self.area = float(area)
        self.condition = condition
        self.n_modes = int(n_modes)
        self.beta_l = np.array(BETA_L[condition][: self.n_modes])
        self.mass_per_length = self.density * self.area

    @property
    def frequencies(self):
        """Natural frequencies, rad/s."""
        stiffness = self.E * self.I
        return self.beta_l**2 * np.sqrt(
            stiffness / (self.mass_per_length * self.length**4)
        )

    def shape(self, station, mode):
        """Mass-normalized mode shape `phi_mode(x)` at `station` metres
        from the fixed (or first) end."""
        if not 0 <= mode < self.n_modes:
            raise ValueError(f"mode must be 0..{self.n_modes - 1}")
        xi = np.asarray(station, dtype=float) / self.length
        bl = self.beta_l[mode]
        b = bl * xi

        if self.condition == "simply_supported":
            raw = np.sin(b)
        elif self.condition == "cantilever":
            sigma = (np.cosh(bl) + np.cos(bl)) / (np.sinh(bl) + np.sin(bl))
            raw = np.cosh(b) - np.cos(b) - sigma * (np.sinh(b) - np.sin(b))
        else:  # free-free and clamped-clamped share their roots and form
            sigma = (np.cosh(bl) - np.cos(bl)) / (np.sinh(bl) - np.sin(bl))
            if self.condition == "free_free":
                raw = np.cosh(b) + np.cos(b) - sigma * (np.sinh(b) + np.sin(b))
            else:
                raw = np.cosh(b) - np.cos(b) - sigma * (np.sinh(b) - np.sin(b))

        return raw / self._normalization(mode)

    def _normalization(self, mode):
        """sqrt(integral rho A phi^2 dx) for the raw shape, by
        quadrature -- fine here because the shapes are smooth and this
        runs once."""
        xi = np.linspace(0.0, 1.0, 2001)
        stations = xi * self.length
        bl = self.beta_l[mode]
        b = bl * xi

        if self.condition == "simply_supported":
            raw = np.sin(b)
        elif self.condition == "cantilever":
            sigma = (np.cosh(bl) + np.cos(bl)) / (np.sinh(bl) + np.sin(bl))
            raw = np.cosh(b) - np.cos(b) - sigma * (np.sinh(b) - np.sin(b))
        elif self.condition == "free_free":
            sigma = (np.cosh(bl) - np.cos(bl)) / (np.sinh(bl) - np.sin(bl))
            raw = np.cosh(b) + np.cos(b) - sigma * (np.sinh(b) + np.sin(b))
        else:
            sigma = (np.cosh(bl) - np.cos(bl)) / (np.sinh(bl) - np.sin(bl))
            raw = np.cosh(b) - np.cos(b) - sigma * (np.sinh(b) - np.sin(b))

        integral = np.trapezoid(self.mass_per_length * raw**2, stations)
        return np.sqrt(integral)

    def matrix(self, stations):
        """`Phi[k, n] = phi_n(stations[k])` -- the projection matrix that
        turns forces at stations into modal forces, and modal
        coordinates back into displacements."""
        stations = np.atleast_1d(np.asarray(stations, dtype=float))
        return np.column_stack([self.shape(stations, n) for n in range(self.n_modes)])


# ==============================================================================
# modal body
# ==============================================================================
class ModalBody(Block):
    """A flexible body as a handful of damped modal oscillators.
    
    States
        [q (n_modes), q_dot (n_modes)]
    
    Inputs
        forces at the input stations (N)
    
    Outputs
        displacements at the output stations (m), then the modal
        coordinates
    
    ::
    
        q_n'' + 2 zeta_n omega_n q_n' + omega_n^2 q_n = sum_k phi_n(x_k) F_k
        w(x) = sum_n phi_n(x) q_n
    
    Two states per mode, no matter how big the structure is. What the
    truncation costs is the *static* contribution of the modes left out:
    a load pushing on a station will produce slightly too little
    deflection there, because the high modes that are stiff but not
    absent have been dropped. Keep enough modes that the ones you dropped
    are well above anything driving the structure.
    """

    def __init__(
        self, modes, force_stations, output_stations=None, damping=0.01, name=None
    ):
        self.modes = modes
        self.force_stations = np.atleast_1d(np.asarray(force_stations, dtype=float))
        self.output_stations = (
            self.force_stations
            if output_stations is None
            else np.atleast_1d(np.asarray(output_stations, dtype=float))
        )
        self.omega = modes.frequencies
        self.zeta = (
            np.full(modes.n_modes, float(damping))
            if np.isscalar(damping)
            else np.asarray(damping, dtype=float)
        )
        if self.zeta.size != modes.n_modes:
            raise ValueError(
                f"damping needs one ratio per mode ({modes.n_modes}), "
                f"got {self.zeta.size}"
            )

        self.force_matrix = modes.matrix(self.force_stations)  # (n_f, n_modes)
        self.output_matrix = modes.matrix(self.output_stations)  # (n_o, n_modes)

        n = modes.n_modes
        super().__init__(
            num_inputs=self.force_stations.size,
            num_outputs=self.output_stations.size + n,
            num_states=2 * n,
            name=name,
            inputs=[(f"F{k}", "N") for k in range(self.force_stations.size)],
            outputs=[(f"w{k}", "m") for k in range(self.output_stations.size)]
            + [(f"q{n_}", None) for n_ in range(n)],
            states=[(f"q{n_}", None) for n_ in range(n)]
            + [(f"qd{n_}", None) for n_ in range(n)],
        )
        self.x0 = np.zeros(2 * n)

    def displacement(self, x):
        """Physical deflection at the output stations."""
        return self.output_matrix @ x[: self.modes.n_modes]

    def derivative(self, t, x, u):
        n = self.modes.n_modes
        q, qd = x[:n], x[n:]
        modal_force = self.force_matrix.T @ np.asarray(u, dtype=float)
        acceleration = (
            modal_force - 2.0 * self.zeta * self.omega * qd - self.omega**2 * q
        )
        return np.concatenate([qd, acceleration])

    def output(self, t, x):
        return np.concatenate([self.displacement(x), x[: self.modes.n_modes]])

    # ---- symbolic form, for System.fuse() ---------------------------------
    # A modal body is linear: constant modal masses, frequencies and
    # projection matrices, assembled once in __init__. So it can write
    # itself down, and a diagram containing one no longer has to fall
    # back to the per-block path. Nothing here imports sympy -- `x` and
    # `u` arrive as symbols and expressions, and the arithmetic below is
    # ordinary Python operators on them.
    #
    # Zero coefficients are SKIPPED rather than multiplied by zero. The
    # projection matrix of a mode with a node at a station is exactly
    # zero there, and leaving those terms in makes the expression (and
    # the Jacobian differentiated from it) denser than the structure is.

    def symbolic_derivative(self, t, x, u):
        n = self.modes.n_modes
        q, qd = x[:n], x[n:]
        rows = list(qd)
        n_forces = self.force_matrix.shape[0]
        for i in range(n):
            modal_force = sum(
                float(self.force_matrix[k, i]) * u[k]
                for k in range(n_forces)
                if self.force_matrix[k, i] != 0.0
            )
            zeta, omega = float(self.zeta[i]), float(self.omega[i])
            rows.append(modal_force - 2.0 * zeta * omega * qd[i] - omega**2 * q[i])
        return rows

    def symbolic_output(self, t, x, u):
        n = self.modes.n_modes
        deflections = [
            sum(
                float(self.output_matrix[k, i]) * x[i]
                for i in range(n)
                if self.output_matrix[k, i] != 0.0
            )
            for k in range(self.output_matrix.shape[0])
        ]
        return deflections + list(x[:n])

    def static_deflection(self, forces):
        """Where the modes say the body settles under a steady load:
        `sum phi_n phi_n^T F / omega_n^2`. Its shortfall against the
        exact answer is exactly what truncation costs."""
        modal = self.force_matrix.T @ np.asarray(forces, dtype=float)
        return self.output_matrix @ (modal / self.omega**2)


# ==============================================================================
# finite elements
# ==============================================================================
class FiniteElementBeam:
    """A chain of two-node Euler-Bernoulli beam elements.

    Two degrees of freedom per node -- transverse displacement and
    rotation -- with the consistent mass matrix rather than a lumped
    one, because a lumped mass matrix gets the frequencies wrong from
    below while the consistent one is wrong from above, and the
    consistent one converges faster.

    Assembles `M` and `K`, applies the boundary condition by striking out
    the constrained degrees of freedom, and exposes `frequencies` (the
    generalized eigenproblem `K phi = omega^2 M phi`) and `state_space`
    for handing to `blocksim.analysis` or wrapping in a `StateSpace`
    block.
    """

    def __init__(
        self,
        length=1.0,
        E=200e9,
        second_moment=8.33e-10,
        density=7850.0,
        area=1e-4,
        elements=10,
        condition="cantilever",
    ):
        if condition not in BETA_L:
            raise ValueError(f"unknown boundary condition {condition!r}")
        if elements < 1:
            raise ValueError("a beam needs at least one element")
        self.length = float(length)
        self.E = float(E)
        self.I = float(second_moment)
        self.density = float(density)
        self.area = float(area)
        self.elements = int(elements)
        self.condition = condition

        self.element_length = self.length / self.elements
        self.n_nodes = self.elements + 1
        self.M, self.K = self._assemble()
        self.free = self._free_dofs()

    def _element_matrices(self):
        le = self.element_length
        stiffness = (
            self.E
            * self.I
            / le**3
            * np.array(
                [
                    [12.0, 6.0 * le, -12.0, 6.0 * le],
                    [6.0 * le, 4.0 * le**2, -6.0 * le, 2.0 * le**2],
                    [-12.0, -6.0 * le, 12.0, -6.0 * le],
                    [6.0 * le, 2.0 * le**2, -6.0 * le, 4.0 * le**2],
                ]
            )
        )
        mass = (
            self.density
            * self.area
            * le
            / 420.0
            * np.array(
                [
                    [156.0, 22.0 * le, 54.0, -13.0 * le],
                    [22.0 * le, 4.0 * le**2, 13.0 * le, -3.0 * le**2],
                    [54.0, 13.0 * le, 156.0, -22.0 * le],
                    [-13.0 * le, -3.0 * le**2, -22.0 * le, 4.0 * le**2],
                ]
            )
        )
        return mass, stiffness

    def _assemble(self):
        size = 2 * self.n_nodes
        M = np.zeros((size, size))
        K = np.zeros((size, size))
        me, ke = self._element_matrices()
        for e in range(self.elements):
            dofs = np.arange(2 * e, 2 * e + 4)
            M[np.ix_(dofs, dofs)] += me
            K[np.ix_(dofs, dofs)] += ke
        return M, K

    def _free_dofs(self):
        """Which degrees of freedom survive the boundary condition."""
        size = 2 * self.n_nodes
        constrained = set()
        if self.condition == "cantilever":
            constrained |= {0, 1}  # displacement and slope at the root
        elif self.condition == "simply_supported":
            constrained |= {0, size - 2}  # pinned: displacement only
        elif self.condition == "clamped_clamped":
            constrained |= {0, 1, size - 2, size - 1}
        # free-free constrains nothing, and keeps its two rigid-body modes
        return np.array([d for d in range(size) if d not in constrained])

    @property
    def frequencies(self):
        """Natural frequencies of the constrained beam, rad/s, ascending.

        Rigid-body modes of a free-free beam come out at (numerically)
        zero and are kept, because their being there is the check that
        the assembly is right.
        """
        from scipy.linalg import eigh

        free = self.free
        eigenvalues = eigh(
            self.K[np.ix_(free, free)],
            self.M[np.ix_(free, free)],
            eigvals_only=True,
        )
        return np.sqrt(np.clip(eigenvalues, 0.0, None))

    def mode_shape(self, index):
        """Nodal displacements of one mode, with the constrained degrees
        of freedom filled back in as zero."""
        from scipy.linalg import eigh

        free = self.free
        _, vectors = eigh(self.K[np.ix_(free, free)], self.M[np.ix_(free, free)])
        full = np.zeros(2 * self.n_nodes)
        full[free] = vectors[:, index]
        return full[::2]  # the displacement degrees of freedom

    def state_space(self, force_dofs=None, output_dofs=None, damping=0.0):
        """(A, B, C, D) of `M q'' + C q' + K q = F`, in the free degrees
        of freedom, with `C = damping * M` for a simple proportional
        model."""
        free = self.free
        M = self.M[np.ix_(free, free)]
        K = self.K[np.ix_(free, free)]
        n = free.size
        M_inv = np.linalg.inv(M)

        A = np.zeros((2 * n, 2 * n))
        A[:n, n:] = np.eye(n)
        A[n:, :n] = -M_inv @ K
        A[n:, n:] = -damping * np.eye(n)

        force_dofs = [free.size - 2] if force_dofs is None else list(force_dofs)
        output_dofs = force_dofs if output_dofs is None else list(output_dofs)

        B = np.zeros((2 * n, len(force_dofs)))
        for k, dof in enumerate(force_dofs):
            B[n:, k] = M_inv[:, dof]
        C = np.zeros((len(output_dofs), 2 * n))
        for k, dof in enumerate(output_dofs):
            C[k, dof] = 1.0
        return A, B, C, np.zeros((len(output_dofs), len(force_dofs)))


# ==============================================================================
# lumped chain
# ==============================================================================
class LumpedChain(Block):
    """n masses in a line, joined by springs and dampers.

    States  : [positions (n), velocities (n)]
    Inputs  : forces on each mass (N)
    Outputs : positions (n), then velocities (n)

    `anchored=True` ties the first mass to ground through another spring,
    which is the difference between a structure and a free-floating
    train. Free, the chain has a rigid-body mode at zero frequency and
    conserves momentum; anchored, it does not and it does not.

    The blunt discretization: it converges to a continuous rod slowly --
    the highest modes are badly wrong at any n -- but it needs no mode
    shapes and it is the honest model when the structure really is a
    chain of masses.
    """

    def __init__(
        self,
        masses=3,
        mass=1.0,
        stiffness=1000.0,
        damping=0.5,
        anchored=True,
        x0=None,
        name=None,
    ):
        if masses < 1:
            raise ValueError("a chain needs at least one mass")
        self.n = int(masses)
        self.mass = (
            np.full(self.n, float(mass))
            if np.isscalar(mass)
            else np.asarray(mass, dtype=float)
        )
        n_springs = self.n if anchored else self.n - 1
        self.stiffness = (
            np.full(max(n_springs, 0), float(stiffness))
            if np.isscalar(stiffness)
            else np.asarray(stiffness, dtype=float)
        )
        self.damping = (
            np.full(max(n_springs, 0), float(damping))
            if np.isscalar(damping)
            else np.asarray(damping, dtype=float)
        )
        self.anchored = bool(anchored)
        if np.min(self.mass) <= 0.0:
            raise ValueError("every mass must be positive")

        super().__init__(
            num_inputs=self.n,
            num_outputs=2 * self.n,
            num_states=2 * self.n,
            name=name,
            inputs=[(f"F{k}", "N") for k in range(self.n)],
            outputs=[(f"x{k}", "m") for k in range(self.n)]
            + [(f"v{k}", "m/s") for k in range(self.n)],
            states=[(f"x{k}", "m") for k in range(self.n)]
            + [(f"v{k}", "m/s") for k in range(self.n)],
        )
        self.x0 = np.zeros(2 * self.n) if x0 is None else np.asarray(x0, dtype=float)

    def matrices(self):
        """(M, K, C) of the chain, as the assembled tridiagonal system."""
        M = np.diag(self.mass)
        K = np.zeros((self.n, self.n))
        C = np.zeros((self.n, self.n))
        offset = 0
        if self.anchored:
            K[0, 0] += self.stiffness[0]
            C[0, 0] += self.damping[0]
            offset = 1
        for j in range(self.n - 1):
            k = self.stiffness[j + offset]
            c = self.damping[j + offset]
            for matrix, value in ((K, k), (C, c)):
                matrix[j, j] += value
                matrix[j + 1, j + 1] += value
                matrix[j, j + 1] -= value
                matrix[j + 1, j] -= value
        return M, K, C

    @property
    def frequencies(self):
        """Undamped natural frequencies, rad/s, ascending."""
        from scipy.linalg import eigh

        M, K, _ = self.matrices()
        return np.sqrt(np.clip(eigh(K, M, eigvals_only=True), 0.0, None))

    def derivative(self, t, x, u):
        M, K, C = self.matrices()
        position, velocity = x[: self.n], x[self.n :]
        force = np.asarray(u, dtype=float) - K @ position - C @ velocity
        return np.concatenate([velocity, force / self.mass])

    def output(self, t, x):
        return np.asarray(x, dtype=float)

    # ---- symbolic form, for System.fuse() ---------------------------------
    # M, K and C are constants of the chain, so this writes down without
    # sympy: `x` and `u` arrive as symbols and expressions and the
    # arithmetic below is ordinary Python operators on them.
    #
    # K and C are TRIDIAGONAL, and the loop skips their zeros rather
    # than emitting `0.0 * x[j]`. For a hundred masses that is the
    # difference between about seven terms per row and a hundred, and
    # the analytic Jacobian is differentiated from these expressions --
    # so a dense expression would mean a dense Jacobian for a structure
    # that only ever couples neighbours.

    def symbolic_derivative(self, t, x, u):
        _, K, C = self.matrices()
        position, velocity = x[: self.n], x[self.n :]
        rows = list(velocity)
        for i in range(self.n):
            force = u[i]
            for j in range(self.n):
                if K[i, j] != 0.0:
                    force = force - float(K[i, j]) * position[j]
                if C[i, j] != 0.0:
                    force = force - float(C[i, j]) * velocity[j]
            rows.append(force / float(self.mass[i]))
        return rows

    def symbolic_output(self, t, x, u):
        return list(x)
