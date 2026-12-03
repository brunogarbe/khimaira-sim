"""
Building one linear model out of several.

Every one of these is checked against the frequency response, because
that is the definition and the state-space formulas are only a way of
getting there: `series` must satisfy `G(jw) = G2(jw) G1(jw)` at every
frequency, `feedback` must satisfy `G/(1+GH)`. Block algebra that is
subtly transposed passes a shape check and fails this.
"""

import numpy as np
import pytest

from blocksim.analysis import (
    LinearModel,
    append,
    damp,
    dcgain,
    feedback,
    frequency_response,
    loop_gain,
    margins,
    negate,
    parallel,
    poles,
    series,
    static_gain,
)

W = np.logspace(-2.0, 2.0, 60)


def tf(num, den):
    from scipy.signal import tf2ss

    return LinearModel(*tf2ss(num, den))


def response(model):
    return frequency_response(model, W, input=0, output=0)


FIRST = tf([1.0], [1.0, 1.0])
SECOND = tf([2.0], [1.0, 3.0])
INTEGRATOR = tf([1.0], [1.0, 0.0])


# ==============================================================================
# against the definition
# ==============================================================================
def test_series_is_the_product_in_the_right_order():
    assert np.allclose(
        response(series(FIRST, SECOND)), response(SECOND) * response(FIRST)
    )


def test_series_reads_left_to_right_not_like_a_matrix_product():
    """`series(g, h)` is h AFTER g.

    Single-input single-output, that distinction is invisible: scalars
    commute, so the two orders give the same transfer function and only
    a different state realization. It shows up the moment anything is
    multivariable, which is also the moment getting it backwards starts
    producing a model that analyses beautifully and describes nothing.
    """
    left = static_gain([[1.0, 2.0], [0.0, 1.0]])
    right = static_gain([[1.0, 0.0], [3.0, 1.0]])

    assert np.allclose(series(left, right).D, right.D @ left.D)
    assert not np.allclose(series(left, right).D, series(right, left).D)

    # and the SISO case really does commute, which is why the test above
    # needed matrices to say anything
    lead, lag = tf([1.0, 2.0], [1.0, 10.0]), tf([1.0], [1.0, 0.5])
    assert np.allclose(response(series(lead, lag)), response(series(lag, lead)))


def test_series_chains_any_number():
    chain = series(FIRST, SECOND, INTEGRATOR)
    assert np.allclose(
        response(chain), response(INTEGRATOR) * response(SECOND) * response(FIRST)
    )
    assert chain.n_states == 3


def test_parallel_is_the_sum():
    assert np.allclose(
        response(parallel(FIRST, SECOND)), response(FIRST) + response(SECOND)
    )


def test_feedback_is_g_over_one_plus_gh():
    assert np.allclose(
        response(feedback(FIRST)), response(FIRST) / (1 + response(FIRST))
    )

    sensor = tf([1.0], [1.0, 20.0])
    closed = feedback(FIRST, sensor)
    assert np.allclose(
        response(closed), response(FIRST) / (1 + response(FIRST) * response(sensor))
    )


def test_positive_feedback_flips_the_sign_in_the_denominator():
    closed = feedback(FIRST, sign=+1)
    assert np.allclose(response(closed), response(FIRST) / (1 - response(FIRST)))


def test_negate_is_minus_one_times():
    assert np.allclose(response(negate(FIRST)), -response(FIRST))


def test_loop_gain_puts_the_controller_before_the_plant():
    plant, controller = SECOND, FIRST
    assert np.allclose(
        response(loop_gain(plant, controller)), response(plant) * response(controller)
    )


# ==============================================================================
# things you can work out by hand
# ==============================================================================
def test_an_integrator_closed_with_a_gain_has_its_pole_at_minus_the_gain():
    for gain in (0.5, 4.0, 25.0):
        closed = feedback(INTEGRATOR, static_gain(gain))
        assert poles(closed)[0].real == pytest.approx(-gain, rel=1e-12)
        assert dcgain(closed)[0, 0] == pytest.approx(1.0 / gain, rel=1e-12)


def test_a_static_loop_gives_the_textbook_closed_loop_gain():
    """k/(1+k), with no states anywhere."""
    for k in (0.1, 1.0, 9.0):
        closed = feedback(static_gain(k))
        assert closed.n_states == 0
        assert closed.D[0, 0] == pytest.approx(k / (1.0 + k))


def test_closing_a_second_order_loop_moves_its_damping():
    """A lightly damped plant, closed with proportional gain: the
    frequency rises and the damping falls, which is why a P controller
    alone is rarely enough."""
    plant = tf([4.0], [1.0, 0.4, 4.0])
    _, wn_open, zeta_open, _ = damp(plant)
    _, wn_closed, zeta_closed, _ = damp(feedback(plant, static_gain(3.0)))
    assert wn_closed[0] > wn_open[0]
    assert zeta_closed[0] < zeta_open[0]


def test_the_margins_of_a_loop_built_this_way_are_the_known_ones():
    """`1/(s(s+1)(s+2))` assembled from three pieces has to give the
    gain margin of 6 the whole transfer function does."""
    built = series(INTEGRATOR, tf([1.0], [1.0, 1.0]), tf([1.0], [1.0, 2.0]))
    stability = margins(built)
    assert stability.gain_margin == pytest.approx(6.0, rel=1e-6)
    assert stability.w_phase_crossover == pytest.approx(np.sqrt(2.0), rel=1e-6)


# ==============================================================================
# static gains and stacking
# ==============================================================================
def test_a_static_gain_is_a_system_with_no_states():
    gain = static_gain([[1.0, 2.0], [3.0, 4.0]])
    assert gain.n_states == 0
    assert gain.n_inputs == 2 and gain.n_outputs == 2
    assert np.allclose(gain.D, [[1.0, 2.0], [3.0, 4.0]])


def test_a_static_gain_composes_like_anything_else():
    scaled = series(FIRST, static_gain(5.0))
    assert np.allclose(response(scaled), 5.0 * response(FIRST))
    assert scaled.n_states == FIRST.n_states


def test_append_puts_two_systems_side_by_side():
    stacked = append(FIRST, SECOND)
    assert stacked.n_inputs == 2 and stacked.n_outputs == 2
    assert stacked.n_states == FIRST.n_states + SECOND.n_states

    # the channels do not talk to each other
    grid = frequency_response(stacked, [1.0])
    assert grid[0, 1, 0] == pytest.approx(0.0)
    assert grid[1, 0, 0] == pytest.approx(0.0)
    at_one = frequency_response(FIRST, [1.0], input=0, output=0)[0]
    assert grid[0, 0, 0] == pytest.approx(at_one, rel=1e-12)


def test_poles_are_preserved_by_stacking():
    """Nothing is coupled, so the modes are just collected."""
    stacked = append(FIRST, SECOND)
    assert np.allclose(
        np.sort(poles(stacked).real),
        np.sort(np.concatenate([poles(FIRST).real, poles(SECOND).real])),
    )


# ==============================================================================
# what it refuses
# ==============================================================================
def test_mismatched_shapes_are_refused_by_name():
    wide = static_gain(np.ones((2, 3)))
    with pytest.raises(ValueError, match="cannot put a"):
        series(FIRST, wide)
    with pytest.raises(ValueError, match="matching shapes"):
        parallel(FIRST, wide)


def test_a_loop_that_does_not_close_is_refused():
    with pytest.raises(ValueError, match="does not close"):
        feedback(FIRST, static_gain(np.ones((2, 1))))


def test_an_algebraically_singular_loop_is_refused_with_the_reason():
    """Two direct-feedthrough gains whose product is exactly one, in
    positive feedback: no consistent signal exists at all. The engine
    refuses the same thing at runtime, from the other end."""
    with pytest.raises(ValueError, match="algebraically singular"):
        feedback(static_gain(1.0), static_gain(1.0), sign=+1)


def test_an_empty_interconnection_is_refused():
    for builder in (series, parallel, append):
        with pytest.raises(ValueError, match="at least one"):
            builder()


# ==============================================================================
# it takes what linearize returns
# ==============================================================================
def test_the_builders_accept_a_plain_tuple():
    """`linearize()` hands back a tuple; nothing here should need it
    wrapped first."""
    quad = (np.array([[-2.0]]), np.array([[1.0]]), np.array([[3.0]]), np.array([[0.0]]))
    assert isinstance(series(quad, quad), LinearModel)
    assert poles(feedback(quad))[0].real == pytest.approx(-5.0)
