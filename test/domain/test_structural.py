"""
Structural dynamics.

Two independent routes to the same answer, which is what makes this
testable: `BeamModes` gives the exact Euler-Bernoulli frequencies from
the transcendental roots, and `FiniteElementBeam` computes them from an
assembled eigenproblem that knows nothing about those roots. They have
to agree, and where they disagree the finite element answer must be
high (a discretization is always stiffer than the structure it
approximates), never low.
"""

import numpy as np
import pytest

from blocksim import Constant, Simulator, Step, System
from blocksim.structural import (
    BETA_L,
    BeamModes,
    FiniteElementBeam,
    LumpedChain,
    ModalBody,
    rayleigh_damping,
)

# a slender steel strip: 1 m x 20 mm x 2 mm
BEAM = dict(
    length=1.0,
    E=200e9,
    second_moment=0.02 * 0.002**3 / 12.0,
    density=7850.0,
    area=0.02 * 0.002,
)


def run(system, t_final, method="RK45", **kw):
    return Simulator(system, method=method, **kw).run(0.0, t_final)


def channel(sys, block, port, result):
    return result.y[sys.blocks_spec[block].output_index[port], :]


# ==============================================================================
# analytic modes
# ==============================================================================
def test_the_simply_supported_roots_are_n_pi():
    """The one boundary condition whose frequency equation is elementary:
    sin(bL) = 0."""
    assert BETA_L["simply_supported"][:3] == pytest.approx(
        (np.pi, 2 * np.pi, 3 * np.pi)
    )


def newton_residual(bl, sign):
    """One Newton step on `cos(b) cosh(b) - sign = 0`.

    The right way to check a tabulated root: how far the root would have
    to move, not how big the residual is. `cosh(14.14)` is 7e5, so the
    residual of a root accurate to 1e-12 is already 1e-6 -- the step
    divides that amplification back out.
    """
    value = np.cos(bl) * np.cosh(bl) - sign
    slope = -np.sin(bl) * np.cosh(bl) + np.cos(bl) * np.sinh(bl)
    return value / slope


def test_the_cantilever_roots_solve_their_frequency_equation():
    """cos(bL) cosh(bL) = -1, which is where 1.8751 comes from."""
    for bl in BETA_L["cantilever"]:
        assert abs(newton_residual(bl, -1.0)) < 1e-8


def test_the_free_free_roots_solve_theirs():
    """cos(bL) cosh(bL) = +1 -- the other sign, and the reason free-free
    and clamped-clamped share their roots."""
    for bl in BETA_L["free_free"]:
        assert abs(newton_residual(bl, 1.0)) < 1e-8


def test_the_frequency_formula_is_beta_squared_times_the_beam():
    modes = BeamModes(**BEAM, condition="cantilever", n_modes=3)
    expected = modes.beta_l**2 * np.sqrt(
        BEAM["E"]
        * BEAM["second_moment"]
        / (BEAM["density"] * BEAM["area"] * BEAM["length"] ** 4)
    )
    assert np.allclose(modes.frequencies, expected)


def test_the_first_cantilever_mode_is_where_the_textbook_says():
    """omega_1 = 3.5160 sqrt(EI / (m L^4)) -- the number every vibration
    text starts with."""
    modes = BeamModes(**BEAM, condition="cantilever", n_modes=1)
    coefficient = modes.frequencies[0] / np.sqrt(
        BEAM["E"]
        * BEAM["second_moment"]
        / (BEAM["density"] * BEAM["area"] * BEAM["length"] ** 4)
    )
    assert coefficient == pytest.approx(3.5160, rel=1e-4)


def test_mode_shapes_are_mass_normalized():
    """integral rho A phi^2 dx = 1, which is what makes the modal
    equations come out as plain unit-mass oscillators."""
    modes = BeamModes(**BEAM, condition="cantilever", n_modes=3)
    stations = np.linspace(0.0, modes.length, 4001)
    for n in range(3):
        shape = modes.shape(stations, n)
        integral = np.trapezoid(modes.mass_per_length * shape**2, stations)
        assert integral == pytest.approx(1.0, rel=1e-4)


def test_a_cantilever_mode_shape_is_clamped_at_the_root():
    modes = BeamModes(**BEAM, condition="cantilever", n_modes=3)
    for n in range(3):
        assert modes.shape(0.0, n) == pytest.approx(0.0, abs=1e-9)
    assert abs(modes.shape(modes.length, 0)) > 0.0  # and free at the tip


def test_a_simply_supported_shape_vanishes_at_both_ends():
    modes = BeamModes(**BEAM, condition="simply_supported", n_modes=3)
    for n in range(3):
        assert modes.shape(0.0, n) == pytest.approx(0.0, abs=1e-9)
        assert modes.shape(modes.length, n) == pytest.approx(0.0, abs=1e-9)


def test_mode_shapes_have_the_right_number_of_nodes():
    """The nth simply-supported mode crosses zero n-1 times inside the
    span. If it does not, the shape formula is wrong."""
    modes = BeamModes(**BEAM, condition="simply_supported", n_modes=3)
    interior = np.linspace(0.01, 0.99, 999) * modes.length
    for n in range(3):
        shape = modes.shape(interior, n)
        assert np.count_nonzero(np.diff(np.sign(shape))) == n


def test_the_projection_matrix_lines_up_with_the_shapes():
    modes = BeamModes(**BEAM, n_modes=3)
    stations = np.array([0.3, 0.7, 1.0])
    matrix = modes.matrix(stations)
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix[:, 1], modes.shape(stations, 1))


def test_beam_parameters_are_checked():
    with pytest.raises(ValueError, match="boundary condition"):
        BeamModes(condition="floating")
    with pytest.raises(ValueError, match="n_modes"):
        BeamModes(n_modes=99)
    with pytest.raises(ValueError, match="positive"):
        BeamModes(length=0.0)
    with pytest.raises(ValueError, match="mode must be"):
        BeamModes(n_modes=2).shape(0.5, 5)


def test_rayleigh_damping_splits_between_the_ends_of_the_spectrum():
    """The mass term damps low frequencies, the stiffness term high
    ones."""
    omega = np.array([10.0, 1000.0])
    mass_only = rayleigh_damping(omega, alpha=1.0, beta=0.0)
    stiffness_only = rayleigh_damping(omega, alpha=0.0, beta=1e-4)
    assert mass_only[0] > mass_only[1]
    assert stiffness_only[0] < stiffness_only[1]
    assert rayleigh_damping(np.array([0.0]))[0] == 0.0


# ==============================================================================
# finite elements
# ==============================================================================
@pytest.mark.parametrize(
    "condition", ["cantilever", "simply_supported", "clamped_clamped"]
)
def test_the_finite_element_frequencies_match_the_analytic_ones(condition):
    """Two entirely separate routes: transcendental roots against an
    assembled eigenproblem."""
    modes = BeamModes(**BEAM, condition=condition, n_modes=3)
    beam = FiniteElementBeam(**BEAM, condition=condition, elements=16)
    assert np.allclose(beam.frequencies[:3], modes.frequencies, rtol=2e-3)


def test_the_discretization_is_stiff_from_above():
    """A finite element mesh constrains the structure, so it can only
    ever come out too stiff -- never too soft. That sign is the check
    that the assembly is right."""
    modes = BeamModes(**BEAM, condition="cantilever", n_modes=3)
    beam = FiniteElementBeam(**BEAM, condition="cantilever", elements=4)
    assert np.all(beam.frequencies[:3] >= modes.frequencies * (1 - 1e-9))


def test_refining_the_mesh_converges_downward():
    modes = BeamModes(**BEAM, condition="cantilever", n_modes=1)
    errors = []
    for elements in (2, 4, 8, 16):
        beam = FiniteElementBeam(**BEAM, condition="cantilever", elements=elements)
        errors.append(beam.frequencies[0] / modes.frequencies[0] - 1.0)
    assert all(errors[k] > errors[k + 1] >= 0.0 for k in range(len(errors) - 1))
    assert errors[-1] < 1e-5


def test_a_free_free_beam_keeps_its_two_rigid_body_modes():
    """Translation and rotation cost no strain energy, so they come out
    at zero -- and their being there is the check that nothing has been
    over-constrained."""
    beam = FiniteElementBeam(**BEAM, condition="free_free", elements=10)
    frequencies = beam.frequencies
    assert frequencies[0] == pytest.approx(0.0, abs=1e-6)
    assert frequencies[1] == pytest.approx(0.0, abs=1e-6)
    assert frequencies[2] > 1.0

    modes = BeamModes(**BEAM, condition="free_free", n_modes=2)
    assert np.allclose(frequencies[2:4], modes.frequencies, rtol=2e-3)


def test_the_state_space_poles_are_the_natural_frequencies():
    """Undamped, the eigenvalues of A sit on the imaginary axis at
    exactly the frequencies the eigenproblem gave."""
    from blocksim.analysis import poles

    beam = FiniteElementBeam(**BEAM, condition="cantilever", elements=6)
    model = beam.state_space(damping=0.0)
    imaginary = np.sort(np.abs(poles(model).imag))
    assert np.allclose(imaginary[::2][:3], beam.frequencies[:3], rtol=1e-8)


def test_a_cantilever_mode_shape_grows_toward_the_tip():
    beam = FiniteElementBeam(**BEAM, condition="cantilever", elements=10)
    first = np.abs(beam.mode_shape(0))
    assert first[0] == pytest.approx(0.0)
    assert first[-1] == pytest.approx(first.max())


def test_finite_element_parameters_are_checked():
    with pytest.raises(ValueError, match="boundary condition"):
        FiniteElementBeam(condition="hinged")
    with pytest.raises(ValueError, match="at least one element"):
        FiniteElementBeam(elements=0)


# ==============================================================================
# modal body
# ==============================================================================
def modal_cantilever(n_modes=4, damping=0.005):
    modes = BeamModes(**BEAM, condition="cantilever", n_modes=n_modes)
    return ModalBody(
        modes, force_stations=[BEAM["length"]], damping=damping, name="beam"
    )


def test_the_modal_static_deflection_approaches_the_exact_one():
    """A tip load deflects a cantilever by F L^3 / (3 EI). The modal sum
    approaches that from below, because every mode left out is stiffness
    left out -- so more modes must get closer, and never overshoot."""
    exact = 1.0 * BEAM["length"] ** 3 / (3.0 * BEAM["E"] * BEAM["second_moment"])
    previous = 0.0
    for n_modes in (1, 2, 3, 5):
        body = modal_cantilever(n_modes=n_modes)
        deflection = float(body.static_deflection([1.0])[0])
        assert 0.0 < deflection <= exact * (1.0 + 1e-9)
        assert deflection > previous
        previous = deflection
    assert previous == pytest.approx(exact, rel=0.01)


def test_a_modal_body_rings_at_its_first_natural_frequency():
    body = modal_cantilever(n_modes=3, damping=0.0)
    body.x0 = np.zeros(6)
    body.x0[0] = 1e-3  # displace the first mode and let go

    sys = System()
    sys.add(body)
    zero = sys.add(Constant(0.0, name="free"))
    sys.connect(zero, 0, body, 0)
    sys.compile()

    period = 2 * np.pi / body.omega[0]
    res = run(sys, 6 * period, rtol=1e-12, atol=1e-14)
    tip = channel(sys, body, 0, res)
    crossings = np.count_nonzero(np.diff(np.sign(tip)))
    assert np.pi * crossings / res.t[-1] == pytest.approx(body.omega[0], rel=0.02)


def test_a_damped_modal_body_settles_where_statics_says():
    body = modal_cantilever(n_modes=4, damping=0.2)
    sys = System()
    sys.add(body)
    load = sys.add(Step(step_time=0.0, initial_value=1.0, step_value=1.0, name="F"))
    sys.connect(load, 0, body, 0)
    sys.compile()

    res = run(sys, 40.0 / body.omega[0], method="BDF", rtol=1e-10, atol=1e-12)
    assert channel(sys, body, 0, res)[-1] == pytest.approx(
        float(body.static_deflection([1.0])[0]), rel=1e-3
    )


def test_the_body_reports_its_modal_coordinates_alongside_deflection():
    body = modal_cantilever(n_modes=3)
    assert body.num_outputs == 1 + 3
    state = np.zeros(6)
    state[:3] = [1e-3, -2e-4, 5e-5]
    out = body.output(0.0, state)
    assert out[0] == pytest.approx(float(body.displacement(state)[0]))
    assert np.allclose(out[1:], state[:3])


def test_output_stations_can_differ_from_where_the_force_is():
    modes = BeamModes(**BEAM, condition="cantilever", n_modes=3)
    body = ModalBody(modes, force_stations=[1.0], output_stations=[0.25, 0.5, 1.0])
    assert body.num_inputs == 1
    assert body.num_outputs == 3 + 3
    # a cantilever deflects more the further out you look
    deflection = body.static_deflection([1.0])
    assert deflection[0] < deflection[1] < deflection[2]


def test_damping_needs_one_ratio_per_mode():
    modes = BeamModes(**BEAM, n_modes=3)
    with pytest.raises(ValueError, match="one ratio per mode"):
        ModalBody(modes, force_stations=[1.0], damping=[0.01, 0.02])


# ==============================================================================
# lumped chain
# ==============================================================================
def test_a_single_anchored_mass_is_a_plain_oscillator():
    chain = LumpedChain(masses=1, mass=2.0, stiffness=800.0, anchored=True)
    assert chain.frequencies[0] == pytest.approx(np.sqrt(800.0 / 2.0))


def test_two_anchored_masses_have_the_textbook_pair():
    """The 2-DOF chain: omega^2 = (3 -+ sqrt(5))/2 k/m."""
    k, m = 1000.0, 1.0
    chain = LumpedChain(masses=2, mass=m, stiffness=k, anchored=True)
    expected = np.sqrt(np.sort([(3 - np.sqrt(5)) / 2, (3 + np.sqrt(5)) / 2]) * k / m)
    assert np.allclose(chain.frequencies, expected)


def test_a_free_chain_has_a_rigid_body_mode():
    """Nothing holds it, so translating the whole chain costs no energy."""
    chain = LumpedChain(masses=3, mass=1.0, stiffness=500.0, anchored=False)
    frequencies = chain.frequencies
    # zero to the precision the eigensolver can give: the eigenvalue is
    # round-off next to the others, and the square root then lands
    # around 1e-7 rather than 1e-16
    assert frequencies[0] < 1e-6 * frequencies[1]
    assert frequencies[1] > 1.0


def test_a_free_chain_conserves_momentum():
    chain = LumpedChain(
        masses=3, mass=1.5, stiffness=400.0, damping=2.0, anchored=False, name="chain"
    )
    chain.x0 = np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0])

    sys = System()
    sys.add(chain)
    zero = sys.add(Constant([0.0, 0.0, 0.0], name="free"))
    for k in range(3):
        sys.connect(zero, k, chain, k)
    sys.compile()

    res = run(sys, 5.0, rtol=1e-12, atol=1e-14)
    velocities = np.vstack([channel(sys, chain, 3 + k, res) for k in range(3)])
    momentum = 1.5 * velocities.sum(axis=0)
    assert np.allclose(momentum, momentum[0], atol=1e-12)


def test_the_chain_matrices_are_symmetric_and_tridiagonal():
    chain = LumpedChain(masses=4, mass=2.0, stiffness=300.0, anchored=True)
    M, K, C = chain.matrices()
    assert np.allclose(K, K.T)
    assert np.allclose(C, C.T)
    assert np.allclose(np.diag(M), 2.0)
    # nothing outside the three diagonals
    assert np.allclose(np.triu(K, 2), 0.0)


def test_a_pushed_chain_settles_where_the_stiffness_says():
    """One mass, anchored, pushed with a steady force: x = F/k."""
    chain = LumpedChain(
        masses=1, mass=1.0, stiffness=250.0, damping=20.0, anchored=True, name="chain"
    )
    sys = System()
    sys.add(chain)
    force = sys.add(Constant(5.0, name="F"))
    sys.connect(force, 0, chain, 0)
    sys.compile()

    res = run(sys, 20.0, rtol=1e-11, atol=1e-13)
    assert channel(sys, chain, 0, res)[-1] == pytest.approx(5.0 / 250.0, rel=1e-6)


def test_chain_parameters_are_checked():
    with pytest.raises(ValueError, match="at least one mass"):
        LumpedChain(masses=0)
    with pytest.raises(ValueError, match="every mass must be positive"):
        LumpedChain(masses=2, mass=[1.0, -1.0])


# --------------------------------------------------------------------------
# writing themselves down: System.fuse()
# --------------------------------------------------------------------------
# Both blocks are linear -- constant modal frequencies and projection
# matrices for one, an assembled M/K/C for the other -- so both can hand
# sympy their equations instead of making the whole diagram fall back to
# the per-block path. The load-bearing check is `verify()`: the fused
# form has to be the SAME model, so every difference is round-off.


def _relative_error(fused):
    """`verify()` reports absolute differences, and a chain with a 1e5
    stiffness has derivatives of order 1e4 -- so scale by the size of
    the answer before calling anything round-off."""
    worst_dx, worst_y = fused.verify(samples=15, scale=0.01)
    reference = np.max(np.abs(fused.derivative(0.5, 0.01 * np.ones(fused.n_states))))
    return worst_dx / max(reference, 1.0), worst_y


def test_a_modal_body_writes_itself_down():
    pytest.importorskip("sympy")
    beam = BeamModes(length=2.0, n_modes=5)
    body = ModalBody(beam, force_stations=[2.0], damping=0.01, name="body")
    sys = System()
    sys.add(body)
    drive = sys.add(Constant(50.0, name="tip"))
    for port in range(body.num_inputs):
        sys.connect(drive, 0, body, port)
    sys.compile()

    fused = sys.fuse()
    assert fused.n_states == 2 * beam.n_modes
    dx_rel, y_err = _relative_error(fused)
    assert dx_rel < 1e-12, f"fused derivative differs by {dx_rel:.3g} relative"
    assert y_err < 1e-12

    # the first n rows are dq/dt = qd, exactly, and nothing else
    n = beam.n_modes
    for i in range(n):
        assert fused.derivative_expr[i] == fused.x[n + i]


def test_a_modal_body_keeps_its_modes_uncoupled():
    """One oscillator per mode: dqd_n/dt may mention q_n, qd_n and the
    forcing, and no other mode. If fusion ever coupled them the
    analytic Jacobian would be dense and wrong about the structure."""
    pytest.importorskip("sympy")
    beam = BeamModes(length=2.0, n_modes=4)
    body = ModalBody(beam, force_stations=[2.0], damping=0.02, name="body")
    sys = System()
    sys.add(body)
    drive = sys.add(Constant(10.0, name="tip"))
    for port in range(body.num_inputs):
        sys.connect(drive, 0, body, port)
    sys.compile()
    fused = sys.fuse()

    n = beam.n_modes
    for i in range(n):
        mentioned = fused.derivative_expr[n + i].free_symbols & set(fused.x)
        assert mentioned <= {fused.x[i], fused.x[n + i]}, (
            f"mode {i} picked up {mentioned - {fused.x[i], fused.x[n + i]}}"
        )


def test_a_lumped_chain_writes_itself_down():
    pytest.importorskip("sympy")
    sys = System()
    chain = sys.add(
        LumpedChain(masses=6, mass=0.1, stiffness=1e5, damping=0.5, name="chain")
    )
    drive = sys.add(Constant(10.0, name="tip"))
    for port in range(chain.num_inputs):
        sys.connect(drive, 0, chain, port)
    sys.compile()

    fused = sys.fuse()
    dx_rel, y_err = _relative_error(fused)
    assert dx_rel < 1e-12, f"fused derivative differs by {dx_rel:.3g} relative"
    assert y_err == 0.0, "the chain's outputs are its states"


def test_a_lumped_chain_stays_tridiagonal_when_fused():
    """The chain only couples neighbours, and the analytic Jacobian is
    differentiated from these expressions -- so emitting `0.0 * x[j]`
    for the zeros of K and C would hand the implicit solvers a dense
    matrix for a structure that is anything but."""
    pytest.importorskip("sympy")
    n = 12
    sys = System()
    chain = sys.add(LumpedChain(masses=n, mass=0.1, stiffness=1e5, name="chain"))
    drive = sys.add(Constant(1.0, name="tip"))
    for port in range(chain.num_inputs):
        sys.connect(drive, 0, chain, port)
    sys.compile()
    fused = sys.fuse()

    nnz = len(fused._jac_rows)
    # n identity entries for dx/dt = v, plus at most 3 positions and 3
    # velocities per acceleration row
    assert nnz <= n + 6 * n, f"{nnz} nonzeros is denser than a tridiagonal chain"
    assert nnz < (2 * n) ** 2 / 4, "the fused Jacobian went dense"


def test_a_fused_chain_runs_to_the_same_trajectory():
    pytest.importorskip("sympy")

    def build():
        s = System()
        chain = s.add(
            LumpedChain(masses=8, mass=0.1, stiffness=1e4, damping=1.0, name="chain")
        )
        drive = s.add(Step(step_time=0.01, step_value=10.0, name="tip"))
        for port in range(chain.num_inputs):
            s.connect(drive, 0, chain, port)
        return s.compile(), chain

    plain, chain_a = build()
    other, chain_b = build()
    other.fuse()

    a = Simulator(plain).run(0.0, 0.2)
    b = Simulator(other).run(0.0, 0.2)
    ya = np.atleast_2d(np.asarray(a[chain_a]))
    yb = np.atleast_2d(np.asarray(b[chain_b]))
    assert ya.shape == yb.shape
    assert np.max(np.abs(ya - yb)) < 1e-9 * max(1.0, float(np.max(np.abs(ya))))
    assert a.stats.nfev == b.stats.nfev, "the solver did different work"
