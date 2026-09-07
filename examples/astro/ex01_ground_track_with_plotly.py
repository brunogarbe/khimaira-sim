"""
Example -- a sun-synchronous ground track, and why it is sun-synchronous
========================================================================

# THE MODEL
    A satellite at 700 km, propagated by `TwoBody` with `J2Gravity`
    feeding the perturbing acceleration back into it. Six states, one
    loop in the diagram that is not an algebraic loop because the
    propagator's outputs are its states.

    `plotly` draws the result: the orbit in three dimensions, and the
    ground track on a map. Both are interactive, which is the whole
    reason to use it -- a ground track is a thing you want to zoom into.

# WHY IT MATTERS
    Earth's equatorial bulge drags a satellite's orbit plane around, and
    at one particular inclination it drags it at exactly the rate Earth
    goes round the sun. An orbit at that inclination crosses the equator
    at the same local solar time on every pass, for years. Nearly every
    imaging and weather satellite flies one.

    That inclination is a famous number -- about 98.2 degrees for a low
    orbit -- and it is a consequence of `nodal_regression`, not an input
    to it. If khimsim's J2 model is right, solving its own formula for
    the sun-synchronous condition has to produce that number without
    being told it.

# HOW IT IS SOLVED
    Three separate things are checked, because they can fail
    independently.

    The PROPAGATOR is checked with J2 switched off, where specific
    energy and angular momentum are exactly conserved. With J2 on they
    are not conserved and should not be -- they oscillate once per orbit
    -- so conservation is the wrong test there, and using it would be a
    test that passes for the wrong reason.

    The PERTURBATION is checked by propagating for tens of orbits and
    fitting the drift of the right ascension of the ascending node, then
    comparing with the closed-form secular rate. Those agree to a few
    tenths of a percent and no better, and the reason is worth stating:
    the closed form is a first-order secular theory in MEAN elements,
    while the fit sees OSCULATING ones. So the residual should be first
    order in J2 itself -- which is checked by turning J2 down and
    watching it shrink proportionally.

    The GROUND TRACK is checked as geometry. The latitude reached is set
    by the inclination, and the westward shift between equator crossings
    is Earth's rotation over one orbit MINUS the nodal regression, since
    the node is moving too.

# VERIFICATION
    * two-body energy and angular momentum hold to about 1e-14
    * solving `nodal_regression` for the sun-synchronous rate gives the
      published inclination
    * the fitted nodal drift matches the closed form to a few times J2,
      and the residual scales with J2
    * the ground track reaches +-(180 - i) degrees and drifts west by
      (earth rate - nodal rate) x period per orbit
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Simulator, System
from khimsim.astro import (
    EARTH_J2,
    EARTH_RADIUS,
    J2Gravity,
    TwoBody,
    elements_to_state,
    orbital_period,
    state_to_elements,
)

ALTITUDE = 700e3
SEMI_MAJOR = EARTH_RADIUS + ALTITUDE
ECCENTRICITY = 1e-4
RAAN0 = 0.3

#: Earth's rotation rate, rad/s (sidereal)
EARTH_RATE = 7.2921159e-5
#: and its mean motion about the sun, which is what "sun-synchronous" means
SUN_RATE = 2.0 * np.pi / (365.2421897 * 86400.0)

ORBITS = 20
TRACK_ORBITS = 4
J2_FACTORS = (1.0, 0.1)


def _reference():
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example draws the orbit and its ground track with "
            "`plotly`: uv sync --extra viz"
        ) from exc
    return go


def propagate(orbits, inclination, j2=EARTH_J2, perturbed=True):
    """Fly the orbit, with or without the bulge."""
    r0, v0 = elements_to_state(SEMI_MAJOR, ECCENTRICITY, inclination, RAAN0, 0.0, 0.0)
    system = System()
    body = system.add(TwoBody(r0=r0, v0=v0, name="sat"))
    if perturbed:
        gravity = system.add(J2Gravity(j2=j2, name="J2"))
        for axis in range(3):
            system.connect(body, axis, gravity, axis)
            system.connect(gravity, axis, body, axis)
    system.compile()

    period = orbital_period(SEMI_MAJOR)
    result = Simulator(system, method="DOP853", rtol=1e-12, atol=1e-6).run(
        0.0, orbits * period, dt_max=period / 400.0
    )
    index = system.blocks_spec[body].output_index
    return (
        result.t,
        result.y[index[0] : index[0] + 3].T,
        result.y[index[3] : index[3] + 3].T,
        result.y[index[8]],
        result.y[index[9]],
        system,
    )


def nodal_rate(times, positions, velocities):
    """dRAAN/dt, fitted through the osculating node over the whole run."""
    node = np.unwrap(
        [state_to_elements(r, v)[3] for r, v in zip(positions, velocities)]
    )
    return float(np.polyfit(times, node, 1)[0])


def ground_track(times, positions):
    """(latitude, longitude) in degrees, Earth turning underneath."""
    radius = np.linalg.norm(positions, axis=1)
    latitude = np.degrees(np.arcsin(positions[:, 2] / radius))
    longitude = np.degrees(np.arctan2(positions[:, 1], positions[:, 0]))
    longitude = (longitude - np.degrees(EARTH_RATE * times) + 180.0) % 360.0 - 180.0
    return latitude, longitude


def equator_crossings(latitude, longitude):
    """Longitude of each northbound equator crossing, interpolated."""
    rising = np.where(np.diff(np.sign(latitude)) > 0)[0]
    crossings = []
    for k in rising:
        fraction = -latitude[k] / (latitude[k + 1] - latitude[k])
        step = (longitude[k + 1] - longitude[k] + 180.0) % 360.0 - 180.0
        crossings.append(longitude[k] + fraction * step)
    return np.array(crossings)


def create_system_and_simulate(show_plot=False):
    go = _reference()
    from scipy.optimize import brentq

    period = orbital_period(SEMI_MAJOR)
    print(f"a = {SEMI_MAJOR / 1e3:.1f} km, period {period / 60:.3f} min")

    # ---- 1. the propagator, where conservation IS the right test ----------
    _, _, _, energy, momentum = propagate(10, np.radians(98.0), perturbed=False)[:5]
    drift_energy = float(np.ptp(energy) / abs(energy[0]))
    drift_momentum = float(np.ptp(momentum) / momentum[0])
    print(
        f"two-body over 10 orbits: energy drift {drift_energy:.2e}, "
        f"angular momentum drift {drift_momentum:.2e}"
    )
    assert drift_energy < 1e-12 and drift_momentum < 1e-12, (
        "an unperturbed two-body orbit must conserve both to solver precision"
    )

    # ---- 2. the inclination that makes an orbit sun-synchronous -----------
    model = J2Gravity()
    inclination = brentq(
        lambda i: model.nodal_regression(SEMI_MAJOR, ECCENTRICITY, i) - SUN_RATE,
        np.radians(95.0),
        np.radians(102.0),
        xtol=1e-13,
    )
    print(
        f"\nsun-synchronous rate {SUN_RATE:.6e} rad/s is reached at "
        f"i = {np.degrees(inclination):.4f} deg"
    )
    assert 98.0 < np.degrees(inclination) < 98.4, (
        "a 700 km sun-synchronous orbit is flown at about 98.2 degrees; "
        "khimsim's own J2 model has to reproduce that from its own formula"
    )

    # ---- 3. the drift, and where the residual comes from ------------------
    print(
        f"\n{'J2':>12}{'closed form':>16}{'propagated':>16}{'relative':>12}{'/ J2':>8}"
    )
    residuals = []
    for factor in J2_FACTORS:
        value = EARTH_J2 * factor
        times, positions, velocities, _, _, _ = propagate(ORBITS, inclination, j2=value)
        closed = J2Gravity(j2=value).nodal_regression(
            SEMI_MAJOR, ECCENTRICITY, inclination
        )
        fitted = nodal_rate(times, positions, velocities)
        residual = abs(fitted / closed - 1.0)
        residuals.append(residual)
        print(
            f"{value:12.4e}{closed:16.6e}{fitted:16.6e}"
            f"{residual:12.3e}{residual / value:8.2f}"
        )

    # first order in J2: ten times less bulge, ten times less discrepancy
    scaling = residuals[0] / residuals[1]
    print(
        f"  dividing J2 by {J2_FACTORS[0] / J2_FACTORS[1]:.0f} divides the "
        f"residual by {scaling:.1f}"
    )
    assert 5.0 < scaling < 20.0, (
        "the gap between the propagation and the closed form should be first "
        "order in J2 -- a secular theory in mean elements, read on osculating "
        "ones. If it does not scale, it is not that."
    )
    assert residuals[0] < 0.01

    # ---- 4. the ground track, as geometry ---------------------------------
    times, positions, velocities, _, _, _ = propagate(TRACK_ORBITS, inclination)
    latitude, longitude = ground_track(times, positions)
    reach = np.degrees(np.pi - inclination)
    print(
        f"\nlatitude reaches +-{np.max(np.abs(latitude)):.3f} deg, "
        f"180 - i = {reach:.3f}"
    )
    assert np.isclose(np.max(np.abs(latitude)), reach, atol=0.02)

    crossings = equator_crossings(latitude, longitude)
    shift = np.mean((np.diff(crossings) + 180.0) % 360.0 - 180.0)
    naive = -np.degrees(EARTH_RATE * period)
    with_node = -np.degrees((EARTH_RATE - SUN_RATE) * period)
    print(
        f"westward shift per orbit {shift:.4f} deg\n"
        f"  earth rotation alone            {naive:.4f}\n"
        f"  minus the node's own motion     {with_node:.4f}"
    )
    assert abs(shift - with_node) < abs(shift - naive), (
        "the track should drift by the earth rate LESS the nodal regression; "
        "if the naive figure fits better the node is not moving"
    )
    assert abs(shift - with_node) < 0.05

    _plot(go, latitude, longitude, positions, inclination, show_plot)
    print("\n-- all assertions passed --")


def _plot(go, latitude, longitude, positions, inclination, show_plot=False):
    source = Path(__file__).resolve()

    # break the track where it wraps, so the map does not draw a line
    # straight back across the world
    wrapped = np.abs(np.diff(longitude)) > 180.0
    broken_lat, broken_lon = (
        latitude.astype(float).copy(),
        longitude.astype(float).copy(),
    )
    broken_lat[np.append(wrapped, False)] = np.nan
    broken_lon[np.append(wrapped, False)] = np.nan

    track = go.Figure(
        go.Scattergeo(
            lat=broken_lat,
            lon=broken_lon,
            mode="lines",
            line=dict(width=2, color="crimson"),
            name="ground track",
        )
    )
    track.update_geos(
        projection_type="natural earth",
        showland=True,
        landcolor="rgb(238,238,232)",
        showocean=True,
        oceancolor="rgb(216,232,242)",
        showcountries=True,
        countrycolor="rgb(200,200,200)",
    )
    track.update_layout(
        title=f"sun-synchronous ground track, i = {np.degrees(inclination):.2f} deg, "
        f"{TRACK_ORBITS} orbits",
        margin=dict(l=0, r=0, t=40, b=0),
        height=520,
    )

    # and the orbit itself, around a sphere that is actually Earth-sized
    angle_u, angle_v = np.mgrid[0 : 2 * np.pi : 60j, 0 : np.pi : 30j]
    earth = go.Surface(
        x=EARTH_RADIUS * np.cos(angle_u) * np.sin(angle_v) / 1e6,
        y=EARTH_RADIUS * np.sin(angle_u) * np.sin(angle_v) / 1e6,
        z=EARTH_RADIUS * np.cos(angle_v) / 1e6,
        colorscale=[[0, "rgb(150,180,215)"], [1, "rgb(150,180,215)"]],
        showscale=False,
        opacity=0.85,
        name="Earth",
    )
    orbit = go.Scatter3d(
        x=positions[:, 0] / 1e6,
        y=positions[:, 1] / 1e6,
        z=positions[:, 2] / 1e6,
        mode="lines",
        line=dict(width=4, color="crimson"),
        name="orbit",
    )
    space = go.Figure([earth, orbit])
    # The four orbits land on top of each other, and that is the point:
    # the plane turns by about a degree a DAY, so over a few hours it is
    # effectively fixed and it is Earth that moves underneath it. The
    # ground track's westward march is that, not a moving orbit.
    space.update_layout(
        title=f"{TRACK_ORBITS} orbits at {ALTITUDE / 1e3:.0f} km, Mm -- "
        f"they superimpose: the plane is fixed, Earth turns",
        scene=dict(aspectmode="data"),
        margin=dict(l=0, r=0, t=40, b=0),
        height=560,
    )

    if show_plot:
        track.show()
        space.show()
        return

    for figure, suffix in ((track, "_track"), (space, "_orbit")):
        page = source.with_name(source.stem + suffix + ".html")
        figure.write_html(str(page), include_plotlyjs="cdn")
        print(f"interactive saved: {page}")
        try:
            image = source.with_name(source.stem + suffix + ".png")
            figure.write_image(str(image), width=1000, height=560, scale=1)
            print(f"image saved: {image}")
        except Exception as exc:  # kaleido is optional
            print(f"  (no static image: {type(exc).__name__} -- pip install kaleido)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
