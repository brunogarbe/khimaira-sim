"""
Astrodynamics and spacecraft attitude.

An orbit propagator has unusually strong things to check against: a
two-body orbit conserves energy and angular momentum exactly, its period
is `2 pi sqrt(a^3/mu)` whatever its eccentricity, and the J2 node
regresses at a rate with a closed form. Attitude has its own: a
torque-free body conserves angular momentum and kinetic energy, and the
quaternion stays on the unit sphere.
"""

import numpy as np
import pytest

from blocksim import Constant, Simulator, System
from blocksim.astro import (
    EARTH_MU,
    EARTH_RADIUS,
    AtmosphericDrag,
    ExponentialAtmosphere,
    J2Gravity,
    ReactionWheel,
    SpacecraftAttitude,
    TwoBody,
    circular_speed,
    elements_to_state,
    kepler_equation,
    orbital_period,
    state_to_elements,
    vis_viva,
)

LEO = EARTH_RADIUS + 500e3


def run(system, t_final, method="RK45", **kw):
    return Simulator(system, method=method, **kw).run(0.0, t_final)


def channel(sys, block, port, result):
    return result.y[sys.blocks_spec[block].output_index[port], :]


def propagate(block, t_final, perturbations=None, **kw):
    """`block` with its perturbation port fed by `perturbations` (a block
    producing three accelerations) or by zero."""
    sys = System()
    sys.add(block)
    if perturbations is None:
        zero = sys.add(Constant([0.0, 0.0, 0.0], name="none"))
        for k in range(3):
            sys.connect(zero, k, block, k)
    else:
        perturbations(sys, block)
    sys.compile()
    return sys, run(sys, t_final, **kw)


# ==============================================================================
# two-body relations
# ==============================================================================
def test_the_period_depends_only_on_the_semi_major_axis():
    """Kepler's third law: eccentricity does not enter."""
    a = LEO
    assert orbital_period(a) == pytest.approx(2 * np.pi * np.sqrt(a**3 / EARTH_MU))
    assert orbital_period(a) == pytest.approx(5676.98, rel=1e-4)


def test_a_hyperbolic_orbit_has_no_period():
    with pytest.raises(ValueError, match="bound orbit"):
        orbital_period(-1e7)


def test_vis_viva_reduces_to_the_circular_speed():
    """At r = a the orbit is circular and the energy integral has to
    agree with sqrt(mu/r)."""
    assert vis_viva(LEO, LEO) == pytest.approx(circular_speed(LEO))
    assert circular_speed(LEO) == pytest.approx(7612.6, rel=1e-4)


@pytest.mark.parametrize("e", [0.0, 0.1, 0.5, 0.9])
@pytest.mark.parametrize("mean", [0.0, 0.5, 2.0, 3.0, 5.5])
def test_kepler_equation_inverts_itself(mean, e):
    eccentric = kepler_equation(mean, e)
    wrapped = np.mod(mean + np.pi, 2 * np.pi) - np.pi
    assert eccentric - e * np.sin(eccentric) == pytest.approx(wrapped, abs=1e-11)


def test_kepler_refuses_a_non_elliptical_eccentricity():
    with pytest.raises(ValueError, match="eccentricity"):
        kepler_equation(1.0, 1.0)


# ==============================================================================
# element conversions
# ==============================================================================
@pytest.mark.parametrize(
    "elements",
    [
        (LEO, 0.0, 0.0, 0.0, 0.0, 0.0),  # circular equatorial
        (LEO, 0.0, np.radians(51.6), 0.7, 0.0, 1.2),  # circular inclined
        (8000e3, 0.2, np.radians(28.5), 1.1, 0.6, 2.3),  # the general case
        (26600e3, 0.74, np.radians(63.4), 3.0, np.radians(270.0), 0.4),  # Molniya
    ],
)
def test_elements_and_state_round_trip(elements):
    r, v = elements_to_state(*elements)
    recovered = state_to_elements(r, v)

    a, e, inc, raan, argp, nu = elements
    assert recovered[0] == pytest.approx(a, rel=1e-9)
    assert recovered[1] == pytest.approx(e, abs=1e-9)
    assert recovered[2] == pytest.approx(inc, abs=1e-9)
    # angles that are defined only when e or i is nonzero are skipped
    if e > 1e-8 and inc > 1e-8:
        assert recovered[3] == pytest.approx(raan, abs=1e-9)
        assert recovered[4] == pytest.approx(argp, abs=1e-9)
        assert recovered[5] == pytest.approx(nu, abs=1e-9)


def test_a_circular_orbit_has_perpendicular_position_and_velocity():
    r, v = elements_to_state(LEO, 0.0, np.radians(45.0), 0.0, 0.0, 1.0)
    assert np.linalg.norm(r) == pytest.approx(LEO)
    assert np.linalg.norm(v) == pytest.approx(circular_speed(LEO))
    # relative to the magnitudes: r . v is a difference of terms near
    # 5e10, so an absolute tolerance here would be meaningless
    assert abs(r @ v) / (np.linalg.norm(r) * np.linalg.norm(v)) < 1e-12


def test_the_inclination_shows_up_in_the_angular_momentum():
    inclination = np.radians(60.0)
    r, v = elements_to_state(LEO, 0.0, inclination, 0.3, 0.0, 0.8)
    h = np.cross(r, v)
    assert np.arccos(h[2] / np.linalg.norm(h)) == pytest.approx(inclination)


def test_a_radial_trajectory_has_no_orbital_plane():
    with pytest.raises(ValueError, match="orbital plane"):
        state_to_elements([LEO, 0.0, 0.0], [100.0, 0.0, 0.0])


def test_elements_refuse_an_unbound_eccentricity():
    with pytest.raises(ValueError, match="eccentricity"):
        elements_to_state(LEO, 1.2, 0.0, 0.0, 0.0, 0.0)


# ==============================================================================
# propagation
# ==============================================================================
def test_a_circular_orbit_stays_circular():
    block = TwoBody.from_elements(LEO, name="sat")
    period = orbital_period(LEO)
    sys, res = propagate(block, period, rtol=1e-12, atol=1e-9)

    radius = channel(sys, block, 6, res)
    speed = channel(sys, block, 7, res)
    assert np.allclose(radius, LEO, rtol=1e-9)
    assert np.allclose(speed, circular_speed(LEO), rtol=1e-9)


def test_one_period_returns_the_spacecraft_to_where_it_started():
    block = TwoBody.from_elements(12000e3, e=0.3, inclination=0.5, nu=0.0, name="sat")
    period = orbital_period(12000e3)
    sys, res = propagate(block, period, rtol=1e-12, atol=1e-9)

    start = block.x0[:3]
    end = res.y[[sys.blocks_spec[block].output_index[k] for k in range(3)], -1]
    assert np.allclose(end, start, rtol=1e-6, atol=1.0)


def test_energy_and_angular_momentum_are_conserved():
    """The two integrals of the two-body problem. If either drifts, the
    propagator or the tolerance is wrong."""
    block = TwoBody.from_elements(9000e3, e=0.4, inclination=0.9, nu=1.5, name="sat")
    sys, res = propagate(block, 3 * orbital_period(9000e3), rtol=1e-12, atol=1e-9)

    energy = channel(sys, block, 8, res)
    momentum = channel(sys, block, 9, res)
    assert np.allclose(energy, energy[0], rtol=1e-9)
    assert np.allclose(momentum, momentum[0], rtol=1e-9)
    # and the energy is the one vis-viva predicts
    assert energy[0] == pytest.approx(-EARTH_MU / (2 * 9000e3), rel=1e-9)


def test_the_propagated_elements_stay_put():
    block = TwoBody.from_elements(
        8500e3, e=0.15, inclination=0.6, raan=1.0, argp=0.4, nu=2.0, name="sat"
    )
    sys, res = propagate(block, 2 * orbital_period(8500e3), rtol=1e-12, atol=1e-9)

    final = res.y[[sys.blocks_spec[block].output_index[k] for k in range(6)], -1]
    a, e, inc, raan, argp, _ = block.elements(final)
    assert a == pytest.approx(8500e3, rel=1e-8)
    assert e == pytest.approx(0.15, abs=1e-8)
    assert inc == pytest.approx(0.6, abs=1e-8)
    assert raan == pytest.approx(1.0, abs=1e-8)
    assert argp == pytest.approx(0.4, abs=1e-7)


def test_reaching_the_centre_is_refused_rather_than_returning_infinity():
    block = TwoBody(r0=[0.0, 0.0, 0.0], v0=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="centre of the primary"):
        block.derivative(0.0, block.x0, np.zeros(3))


# ==============================================================================
# J2
# ==============================================================================
def test_j2_vanishes_at_the_pole_direction_of_the_formula():
    """On the equator the perturbation is purely radial, and out of plane
    it is not -- which is exactly why it torques the orbit."""
    block = J2Gravity()
    equator = block.output(0.0, np.array([LEO, 0.0, 0.0]))
    assert equator[1] == pytest.approx(0.0)
    assert equator[2] == pytest.approx(0.0)
    assert equator[0] < 0.0  # it pulls in, on the equator

    off_plane = block.output(0.0, np.array([0.0, 0.0, LEO]))
    assert off_plane[2] > 0.0  # and pushes out, over the pole


def test_j2_is_small_next_to_the_central_term_but_not_negligible():
    block = J2Gravity()
    perturbation = np.linalg.norm(block.output(0.0, np.array([LEO, 0.0, LEO / 3])))
    central = EARTH_MU / (LEO**2 + (LEO / 3) ** 2)
    assert 1e-4 < perturbation / central < 1e-2


def test_the_node_regresses_at_the_rate_j2_predicts():
    """The signature secular effect, checked against
    `dRAAN/dt = -3/2 n J2 (Re/p)^2 cos i` by propagating and measuring."""
    a, inclination = EARTH_RADIUS + 700e3, np.radians(45.0)
    block = TwoBody.from_elements(
        a, e=0.0, inclination=inclination, raan=0.0, nu=0.0, name="sat"
    )
    j2 = J2Gravity(name="j2")

    def wire(sys, target):
        sys.add(j2)
        for k in range(3):
            sys.connect(target, k, j2, k)
            sys.connect(j2, k, target, k)

    period = orbital_period(a)
    sys, res = propagate(block, 5 * period, perturbations=wire, rtol=1e-12, atol=1e-9)

    final = res.y[[sys.blocks_spec[block].output_index[k] for k in range(6)], -1]
    _, _, _, raan, _, _ = block.elements(final)
    drift = np.unwrap([0.0, raan])[1]

    expected = j2.nodal_regression(a, 0.0, inclination) * res.t[-1]
    assert drift == pytest.approx(expected, rel=0.02)
    assert drift < 0.0  # prograde orbits regress


def test_a_polar_orbit_does_not_regress():
    """cos(90 degrees) is zero, which is why a polar orbit holds its
    plane and why sun-synchronous orbits are slightly retrograde."""
    j2 = J2Gravity()
    assert j2.nodal_regression(LEO, 0.0, np.pi / 2) == pytest.approx(0.0, abs=1e-15)
    assert j2.nodal_regression(LEO, 0.0, np.radians(100.0)) > 0.0


# ==============================================================================
# drag
# ==============================================================================
def test_density_falls_by_e_over_one_scale_height():
    atmosphere = ExponentialAtmosphere(rho0=1e-12, h0=500e3, scale_height=60e3)
    assert atmosphere.density(500e3) == pytest.approx(1e-12)
    assert atmosphere.density(560e3) == pytest.approx(1e-12 / np.e)
    assert atmosphere.density(440e3) == pytest.approx(1e-12 * np.e)


def test_the_atmosphere_block_reports_altitude_above_the_surface():
    atmosphere = ExponentialAtmosphere()
    _, altitude = atmosphere.output(0.0, np.array([EARTH_RADIUS + 400e3, 0.0, 0.0]))
    assert altitude == pytest.approx(400e3)


def test_drag_opposes_the_relative_velocity():
    drag = AtmosphericDrag(ballistic_coefficient=50.0, omega_earth=0.0)
    r = np.array([LEO, 0.0, 0.0])
    v = np.array([0.0, 7600.0, 0.0])
    acceleration = drag.output(0.0, np.concatenate([r, v, [1e-12]]))

    assert acceleration @ v < 0.0
    assert np.allclose(
        acceleration / np.linalg.norm(acceleration), -v / np.linalg.norm(v)
    )
    assert np.linalg.norm(acceleration) == pytest.approx(0.5 * 1e-12 * 7600.0**2 / 50.0)


def test_a_higher_ballistic_coefficient_decelerates_less():
    r = np.array([LEO, 0.0, 0.0])
    v = np.array([0.0, 7600.0, 0.0])
    state = np.concatenate([r, v, [1e-12]])
    light = AtmosphericDrag(ballistic_coefficient=20.0, omega_earth=0.0)
    heavy = AtmosphericDrag(ballistic_coefficient=200.0, omega_earth=0.0)
    assert np.linalg.norm(heavy.output(0.0, state)) < np.linalg.norm(
        light.output(0.0, state)
    )


def test_the_atmosphere_rotates_with_the_earth():
    """A prograde equatorial orbit sees less relative wind than it would
    over a stationary atmosphere."""
    r = np.array([LEO, 0.0, 0.0])
    v = np.array([0.0, 7600.0, 0.0])
    state = np.concatenate([r, v, [1e-12]])
    still = AtmosphericDrag(ballistic_coefficient=50.0, omega_earth=0.0)
    rotating = AtmosphericDrag(ballistic_coefficient=50.0)
    assert np.linalg.norm(rotating.output(0.0, state)) < np.linalg.norm(
        still.output(0.0, state)
    )


def test_drag_in_a_vacuum_is_nothing():
    drag = AtmosphericDrag()
    state = np.concatenate([[LEO, 0.0, 0.0], [0.0, 7600.0, 0.0], [0.0]])
    assert np.allclose(drag.output(0.0, state), 0.0)


def test_drag_parameters_are_checked():
    with pytest.raises(ValueError, match="ballistic"):
        AtmosphericDrag(ballistic_coefficient=0.0)
    with pytest.raises(ValueError, match="scale height"):
        ExponentialAtmosphere(scale_height=0.0)


# ==============================================================================
# attitude
# ==============================================================================
def spin(inertia, omega0, t_final, **kw):
    block = SpacecraftAttitude(inertia=inertia, omega0=omega0, name="sc")
    sys = System()
    sys.add(block)
    zero = sys.add(Constant([0.0] * 6, name="free"))
    for k in range(6):
        sys.connect(zero, k, block, k)
    sys.compile()
    return block, sys, run(sys, t_final, **kw)


def test_a_torque_free_body_conserves_momentum_and_energy():
    inertia = np.diag([1.2, 2.5, 3.1])
    block, sys, res = spin(inertia, [0.4, 0.1, 0.05], 40.0, rtol=1e-12, atol=1e-14)

    momentum = np.vstack([channel(sys, block, 7 + k, res) for k in range(3)])
    magnitude = np.linalg.norm(momentum, axis=0)
    energy = channel(sys, block, 10, res)

    assert np.allclose(magnitude, magnitude[0], rtol=1e-9)
    assert np.allclose(energy, energy[0], rtol=1e-9)


def test_the_quaternion_stays_on_the_unit_sphere():
    block, sys, res = spin(
        np.diag([1.0, 2.0, 3.0]), [0.5, 0.2, 0.1], 60.0, rtol=1e-12, atol=1e-14
    )
    assert np.allclose(channel(sys, block, 11, res), 1.0, atol=1e-8)


def test_a_symmetric_body_spins_steadily_about_any_axis():
    """With equal inertias the gyroscopic term vanishes, so the body rate
    never changes."""
    block, sys, res = spin(
        np.eye(3) * 2.0, [0.3, -0.2, 0.4], 20.0, rtol=1e-12, atol=1e-14
    )
    for k in range(3):
        rate = channel(sys, block, 4 + k, res)
        assert np.allclose(rate, rate[0], rtol=1e-9)


def test_an_asymmetric_body_tumbles():
    """Spun about its intermediate axis it does not stay there -- the
    tennis racket theorem, and the reason a torque-free asymmetric body
    is interesting at all."""
    block, sys, res = spin(
        np.diag([1.0, 2.0, 3.0]), [0.01, 0.6, 0.01], 60.0, rtol=1e-12, atol=1e-14
    )
    intermediate = channel(sys, block, 5, res)  # the y rate
    assert np.min(intermediate) < 0.0  # it flips
    assert np.max(np.abs(channel(sys, block, 4, res))) > 0.3  # into the other axes


def test_a_torque_spins_the_body_up():
    block = SpacecraftAttitude(inertia=np.diag([2.0, 2.0, 2.0]), name="sc")
    sys = System()
    sys.add(block)
    torque = sys.add(Constant([0.0, 0.0, 0.1, 0.0, 0.0, 0.0], name="tau"))
    for k in range(6):
        sys.connect(torque, k, block, k)
    sys.compile()

    res = run(sys, 10.0, rtol=1e-12, atol=1e-14)
    # the torque was about z, so it is the r rate (output 6) that grows
    assert channel(sys, block, 6, res)[-1] == pytest.approx(0.1 / 2.0 * 10.0, rel=1e-6)
    assert np.allclose(channel(sys, block, 4, res), 0.0, atol=1e-12)


def test_the_inertia_tensor_is_validated():
    with pytest.raises(ValueError, match="symmetric"):
        SpacecraftAttitude(inertia=[[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="positive definite"):
        SpacecraftAttitude(inertia=np.diag([1.0, -1.0, 1.0]))
    with pytest.raises(ValueError, match="3x3"):
        SpacecraftAttitude(inertia=np.eye(2))


def test_the_rotation_matrix_is_orthonormal():
    block = SpacecraftAttitude()
    q = np.array([0.5, 0.5, 0.5, 0.5])
    R = block.rotation_matrix(q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


# ==============================================================================
# reaction wheels
# ==============================================================================
def test_a_wheel_pushes_back_on_the_body():
    wheel = ReactionWheel(inertia=1e-3, max_torque=0.05)
    torque_body, speed, momentum, saturation = wheel.output(
        0.0, np.array([0.0]), np.array([0.02])
    )
    assert torque_body == pytest.approx(-0.02)
    assert speed == 0.0 and momentum == 0.0 and saturation == 0.0


def test_the_commanded_torque_is_clipped_to_the_wheel_capability():
    wheel = ReactionWheel(max_torque=0.01)
    assert wheel.applied_torque(0.0, 5.0) == pytest.approx(0.01)
    assert wheel.applied_torque(0.0, -5.0) == pytest.approx(-0.01)


def test_a_saturated_wheel_stops_producing_torque_in_that_direction():
    """And says so, rather than quietly lying about the control
    authority that is left."""
    wheel = ReactionWheel(max_speed=100.0, max_torque=0.02)
    assert wheel.applied_torque(100.0, 0.01) == 0.0  # cannot go faster
    assert wheel.applied_torque(100.0, -0.01) == pytest.approx(-0.01)  # can slow
    assert wheel.output(0.0, np.array([100.0]), np.array([0.0]))[3] == pytest.approx(
        1.0
    )


def test_a_wheel_stores_the_momentum_it_takes_out_of_the_body():
    """Constant torque, so the wheel speed ramps and the momentum with
    it: h = J omega = tau t."""
    wheel = ReactionWheel(
        inertia=2e-3, max_speed=1e6, max_torque=1.0, friction=0.0, name="wheel"
    )
    sys = System()
    command = sys.add(Constant(0.01, name="cmd"))
    sys.add(wheel)
    sys.connect(command, 0, wheel, 0)
    sys.compile()

    res = run(sys, 5.0, rtol=1e-12, atol=1e-14)
    assert channel(sys, wheel, 2, res)[-1] == pytest.approx(0.01 * 5.0, rel=1e-8)
    assert channel(sys, wheel, 1, res)[-1] == pytest.approx(0.01 * 5.0 / 2e-3, rel=1e-8)


def test_wheel_parameters_are_checked():
    with pytest.raises(ValueError, match="positive"):
        ReactionWheel(inertia=0.0)
    with pytest.raises(ValueError, match="positive"):
        ReactionWheel(max_speed=-1.0)


def test_a_wheel_can_desaturate_the_body_it_is_on():
    """The wheel takes the body's momentum: with nothing external
    torquing the pair, whatever the body loses the wheel gains."""
    inertia = np.diag([5.0, 5.0, 5.0])
    body = SpacecraftAttitude(inertia=inertia, omega0=[0.0, 0.0, 0.2], name="body")
    wheel = ReactionWheel(
        inertia=0.01, max_speed=1e5, max_torque=1.0, friction=0.0, name="wheel"
    )

    sys = System()
    command = sys.add(Constant(0.05, name="cmd"))
    external = sys.add(Constant([0.0] * 5, name="zero"))
    sys.add(body)
    sys.add(wheel)
    sys.connect(command, 0, wheel, 0)
    for k in range(5):
        sys.connect(external, k, body, k)
    sys.connect(wheel, 0, body, 5)  # the wheel's reaction goes on the z axis
    sys.compile()

    res = run(sys, 4.0, rtol=1e-11, atol=1e-13)
    body_momentum = channel(sys, body, 9, res)  # Lz
    wheel_momentum = channel(sys, wheel, 2, res)
    total = body_momentum + wheel_momentum
    assert np.allclose(total, total[0], atol=1e-6)
    assert wheel_momentum[-1] > 0.0
    assert body_momentum[-1] < body_momentum[0]
