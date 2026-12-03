"""
The analysis suite downstream of `linearize()`.

Almost everything here is checked against a closed form rather than
against another implementation: a second-order system's overshoot and
peak time, the phase margin of `1/(s(s+1))`, the gain margin of
`1/(s(s+1)(s+2))`, the Riccati solution for a double integrator. Where
no closed form exists the test checks the property that defines the
answer instead -- that the gramians solve their Lyapunov equations, that
a balanced truncation lands inside the twice-the-tail error bound.
"""

import numpy as np
import pytest

from blocksim import Constant, Gain, Integrator, Simulator, Sum, System
from blocksim.analysis import (
    LinearModel,
    balanced_reduction,
    bode,
    controllability_matrix,
    damp,
    dcgain,
    frequency_response,
    gramians,
    hankel_singular_values,
    is_controllable,
    is_observable,
    linearize,
    lqe,
    lqr,
    margins,
    observability_matrix,
    poles,
    step_info,
    step_response,
    zeros,
)

WN, ZETA = 2.0, 0.3


def tf(num, den):
    from scipy.signal import tf2ss

    return LinearModel(*tf2ss(num, den))


def second_order():
    """wn^2 / (s^2 + 2 zeta wn s + wn^2)."""
    return tf([WN**2], [1.0, 2 * ZETA * WN, WN**2])


def double_integrator():
    return LinearModel([[0.0, 1.0], [0.0, 0.0]], [[0.0], [1.0]], [[1.0, 0.0]])


# --------------------------------------------------------------------------
# the container
# --------------------------------------------------------------------------
def test_a_model_unpacks_like_the_tuple_it_replaces():
    A, B, C, D = second_order()
    assert A.shape == (2, 2) and B.shape == (2, 1)
    assert C.shape == (1, 2) and D.shape == (1, 1)


def test_functions_take_linearize_output_directly():
    """`linearize()` returns a plain tuple; nothing should need wrapping."""
    quad = (np.array([[-2.0]]), np.array([[1.0]]), np.array([[3.0]]))
    assert poles(quad)[0] == pytest.approx(-2.0)
    assert dcgain(quad)[0, 0] == pytest.approx(1.5)


def test_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError, match="B is"):
        LinearModel(np.eye(2), np.ones((3, 1)), np.ones((1, 2)))
    with pytest.raises(ValueError, match="square"):
        LinearModel(np.ones((2, 3)), np.ones((2, 1)), np.ones((1, 2)))


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------
def test_damp_recovers_the_natural_frequency_and_damping():
    _, wn, zeta, _ = damp(second_order())
    assert np.allclose(wn, WN)
    assert np.allclose(zeta, ZETA)


def test_a_real_pole_reads_as_critically_damped():
    _, wn, zeta, tau = damp(tf([1.0], [1.0, 4.0]))
    assert wn[0] == pytest.approx(4.0)
    assert zeta[0] == pytest.approx(1.0)
    assert tau[0] == pytest.approx(0.25)


def test_dcgain_is_the_zero_frequency_response():
    model = tf([3.0], [1.0, 2.0])
    assert dcgain(model)[0, 0] == pytest.approx(1.5)
    at_dc = frequency_response(model, [1e-9], input=0, output=0)[0]
    assert at_dc.real == pytest.approx(1.5, abs=1e-9)


def test_transmission_zeros():
    """(s+2)/((s+1)(s+3)): one zero, and it is not a pole."""
    model = tf([1.0, 2.0], [1.0, 4.0, 3.0])
    assert np.allclose(np.sort(zeros(model).real), [-2.0])
    assert np.allclose(np.sort(poles(model).real), [-3.0, -1.0])


def test_a_system_with_no_finite_zeros_reports_none():
    assert zeros(second_order()).size == 0


# --------------------------------------------------------------------------
# frequency response
# --------------------------------------------------------------------------
def test_frequency_response_matches_the_transfer_function():
    model = tf([1.0], [1.0, 1.0])
    w = np.array([0.1, 1.0, 10.0])
    got = frequency_response(model, w, input=0, output=0)
    assert np.allclose(got, 1.0 / (1j * w + 1.0))


def test_frequency_response_is_shaped_by_channel_selection():
    model = second_order()
    w = np.logspace(-1, 1, 7)
    assert frequency_response(model, w).shape == (1, 1, 7)
    assert frequency_response(model, w, input=0, output=0).shape == (7,)


def test_bode_magnitude_and_phase_at_the_break():
    """A first-order lag is -3 dB and -45 deg at w = 1/tau."""
    w, mag, phase = bode(tf([1.0], [1.0, 1.0]), w=[1.0])
    assert mag[0] == pytest.approx(-20 * np.log10(np.sqrt(2)), abs=1e-9)
    assert phase[0] == pytest.approx(-45.0, abs=1e-9)


def test_bode_picks_its_own_grid_around_the_poles():
    w, mag, phase = bode(second_order())
    assert w[0] < WN < w[-1]
    assert mag.shape == phase.shape == w.shape


# --------------------------------------------------------------------------
# margins
# --------------------------------------------------------------------------
def test_phase_margin_of_a_type_one_loop():
    """L = 1/(s(s+1)). |L| = 1 at w^4 + w^2 - 1 = 0, and the phase never
    reaches -180, so the gain margin is infinite."""
    m = margins(tf([1.0], [1.0, 1.0, 0.0]))
    w_exact = np.sqrt((np.sqrt(5.0) - 1.0) / 2.0)
    pm_exact = 90.0 - np.degrees(np.arctan(w_exact))

    assert m.w_gain_crossover == pytest.approx(w_exact, rel=1e-9)
    assert m.phase_margin == pytest.approx(pm_exact, rel=1e-6)
    assert m.gain_margin == np.inf
    assert m.gain_margin_db == np.inf


def test_gain_margin_of_a_third_order_loop():
    """L = 1/(s(s+1)(s+2)) crosses -180 deg at w = sqrt(2), where
    |L| = 1/6 exactly."""
    m = margins(tf([1.0], [1.0, 3.0, 2.0, 0.0]))
    assert m.w_phase_crossover == pytest.approx(np.sqrt(2.0), rel=1e-9)
    assert m.gain_margin == pytest.approx(6.0, rel=1e-6)
    assert m.gain_margin_db == pytest.approx(20 * np.log10(6.0), rel=1e-6)


def test_margins_are_refined_not_read_off_the_grid():
    """A coarse grid must not coarsen the answer -- the crossings are
    bracketed on the grid and then solved for on the exact response."""
    loop = tf([1.0], [1.0, 3.0, 2.0, 0.0])
    coarse = margins(loop, w=np.logspace(-2, 2, 40))
    fine = margins(loop, w=np.logspace(-2, 2, 4000))
    assert coarse.gain_margin == pytest.approx(fine.gain_margin, rel=1e-9)
    assert coarse.w_phase_crossover == pytest.approx(fine.w_phase_crossover, rel=1e-9)


# --------------------------------------------------------------------------
# time response
# --------------------------------------------------------------------------
def test_step_response_is_exact():
    """Against the closed form for an underdamped second-order step."""
    t = np.linspace(0.0, 8.0, 501)
    y = step_response(second_order(), t)

    wd = WN * np.sqrt(1.0 - ZETA**2)
    phi = np.arctan2(np.sqrt(1.0 - ZETA**2), ZETA)
    exact = 1.0 - np.exp(-ZETA * WN * t) / np.sqrt(1.0 - ZETA**2) * np.sin(wd * t + phi)
    assert np.allclose(y, exact, rtol=0, atol=1e-12)


def test_uniform_and_irregular_grids_agree():
    """The uniform path iterates one exponential; the other takes one
    per sample. They must not disagree."""
    model = second_order()
    t = np.array([0.0, 0.3, 0.31, 1.7, 4.0, 4.0001, 9.0])
    irregular = step_response(model, t)
    uniform = step_response(model, np.linspace(0.0, 9.0, 90001))
    dense_t = np.linspace(0.0, 9.0, 90001)
    assert np.allclose(irregular, np.interp(t, dense_t, uniform), atol=1e-7)


def test_step_info_matches_the_textbook_formulas():
    t = np.linspace(0.0, 40.0, 200001)
    y = step_response(second_order(), t)
    info = step_info(t, y, final=1.0)

    overshoot = 100.0 * np.exp(-np.pi * ZETA / np.sqrt(1.0 - ZETA**2))
    peak_time = np.pi / (WN * np.sqrt(1.0 - ZETA**2))
    assert info.overshoot == pytest.approx(overshoot, rel=1e-6)
    assert info.peak_time == pytest.approx(peak_time, abs=1e-3)
    assert info.steady_state == 1.0


def test_step_info_defaults_final_to_the_last_sample():
    """Documented, and worth pinning: a run that has not settled reports
    the value it actually reached."""
    t = np.linspace(0.0, 1.0, 1001)
    y = 1.0 - np.exp(-t)  # nowhere near settled at t = 1
    info = step_info(t, y)
    assert info.steady_state == pytest.approx(1.0 - np.exp(-1.0))


def test_step_info_reads_a_nonlinear_simulation():
    """The metrics are defined on (t, y), not on a linear model, so a
    saturating closed loop is fair game."""
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    err = sys.add(Sum(signs="+-", name="e"))
    gain = sys.add(Gain(K=3.0, name="k"))
    plant = sys.add(Integrator(name="x"))
    sys.connect(ref, 0, err, 0)
    sys.connect(plant, 0, err, 1)
    sys.connect(err, 0, gain, 0)
    sys.connect(gain, 0, plant, 0)
    sys.compile()

    res = Simulator(sys).run(0.0, 6.0, dt_max=0.01)
    y = res.y[sys.blocks_spec[plant].output_index[0], :]
    info = step_info(res.t, y, final=1.0)

    assert info.overshoot == pytest.approx(0.0, abs=1e-4)  # first order
    # 10-90% rise of 1 - exp(-3t) is ln(9)/3
    assert info.rise_time == pytest.approx(np.log(9.0) / 3.0, rel=1e-3)


def test_step_info_rejects_mismatched_arrays():
    with pytest.raises(ValueError, match="samples"):
        step_info(np.zeros(4), np.zeros(5))


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------
def test_a_double_integrator_is_controllable_and_observable():
    model = double_integrator()
    assert is_controllable(model)
    assert is_observable(model)
    assert controllability_matrix(model).shape == (2, 2)
    assert observability_matrix(model).shape == (2, 2)


def test_a_mode_with_no_input_path_is_not_controllable():
    model = LinearModel(np.diag([-1.0, -2.0]), [[1.0], [0.0]], np.eye(2))
    assert not is_controllable(model)
    assert is_observable(model)


def test_a_mode_with_no_output_path_is_not_observable():
    model = LinearModel(np.diag([-1.0, -2.0]), np.ones((2, 1)), [[1.0, 0.0]])
    assert is_controllable(model)
    assert not is_observable(model)


def test_the_gramians_solve_their_lyapunov_equations():
    model = tf([1.0, 2.0], [1.0, 4.0, 3.0])
    A, B, C, D = model
    Wc, Wo = gramians(model)
    assert np.allclose(A @ Wc + Wc @ A.T + B @ B.T, 0.0, atol=1e-12)
    assert np.allclose(A.T @ Wo + Wo @ A + C.T @ C, 0.0, atol=1e-12)


def test_gramians_refuse_an_unstable_model():
    with pytest.raises(ValueError, match="stable"):
        gramians(tf([1.0], [1.0, -1.0]))


# --------------------------------------------------------------------------
# reduction
# --------------------------------------------------------------------------
def test_balanced_truncation_lands_inside_its_error_bound():
    """The classic bound: the H-infinity error of a balanced truncation
    is at most twice the sum of the discarded Hankel singular values."""
    model = tf([1.0], [1.0, 11.0, 10.0])  # poles at -1 and -10
    hsv = hankel_singular_values(model)
    assert hsv[0] > hsv[1]  # sorted, largest first

    reduced, _ = balanced_reduction(model, 1)
    assert reduced.n_states == 1

    w = np.logspace(-3, 3, 2000)
    error = np.max(
        np.abs(
            frequency_response(model, w, input=0, output=0)
            - frequency_response(reduced, w, input=0, output=0)
        )
    )
    assert error <= 2.0 * hsv[1:].sum() * (1 + 1e-9)


def test_keeping_every_state_reproduces_the_model():
    model = tf([1.0], [1.0, 11.0, 10.0])
    reduced, _ = balanced_reduction(model, 2)
    w = np.logspace(-2, 2, 200)
    assert np.allclose(
        frequency_response(model, w, input=0, output=0),
        frequency_response(reduced, w, input=0, output=0),
        rtol=1e-8,
        atol=1e-10,
    )


def test_reduction_order_is_checked():
    with pytest.raises(ValueError, match="order must be"):
        balanced_reduction(tf([1.0], [1.0, 11.0, 10.0]), 5)


# --------------------------------------------------------------------------
# synthesis
# --------------------------------------------------------------------------
def test_lqr_matches_the_riccati_solution_by_hand():
    """Double integrator, Q = I, R = 1. Writing the ARE out by hand gives
    S = [[sqrt(3), 1], [1, sqrt(3)]] and K = [1, sqrt(3)]."""
    model = double_integrator()
    K, S, closed = lqr(model, np.eye(2), [[1.0]])

    assert np.allclose(K.ravel(), [1.0, np.sqrt(3.0)])
    assert np.allclose(S, [[np.sqrt(3.0), 1.0], [1.0, np.sqrt(3.0)]])
    assert np.max(closed.real) < 0.0


def test_lqr_solves_the_algebraic_riccati_equation():
    model = tf([1.0, 2.0], [1.0, 4.0, 3.0])
    A, B, C, D = model
    Q, R = C.T @ C + np.eye(2), np.array([[0.5]])
    K, S, closed = lqr(model, Q, R)

    residual = A.T @ S + S @ A - S @ B @ np.linalg.solve(R, B.T @ S) + Q
    assert np.allclose(residual, 0.0, atol=1e-9)
    assert np.allclose(K, np.linalg.solve(R, B.T @ S))


def test_lqe_is_the_dual_of_lqr():
    model = double_integrator()
    L, P, est = lqe(model, np.eye(2), [[1.0]])
    assert np.max(est.real) < 0.0

    dual = LinearModel(model.A.T, model.C.T, model.B.T)
    K, S, _ = lqr(dual, np.eye(2), [[1.0]])
    assert np.allclose(L.ravel(), K.ravel())


# --------------------------------------------------------------------------
# end to end, from a diagram
# --------------------------------------------------------------------------
def test_analysing_a_linearized_diagram():
    """P control around an integrator: the loop is 1/s, so the closed
    loop has its pole at -K and the open loop has 90 deg of margin."""
    sys = System()
    ref = sys.add(Constant(0.0, name="ref"))
    err = sys.add(Sum(signs="+-", name="e"))
    gain = sys.add(Gain(K=4.0, name="k"))
    plant = sys.add(Integrator(name="x"))
    sys.connect(ref, 0, err, 0)
    sys.connect(plant, 0, err, 1)
    sys.connect(err, 0, gain, 0)
    sys.connect(gain, 0, plant, 0)
    sys.compile()

    model = linearize(sys, np.zeros(1), inputs=[(ref, 0)], outputs=[(plant, 0)])
    assert poles(model)[0] == pytest.approx(-4.0, rel=1e-6)
    assert dcgain(model)[0, 0] == pytest.approx(1.0, rel=1e-6)

    open_loop = LinearModel([[0.0]], [[4.0]], [[1.0]])
    assert margins(open_loop).phase_margin == pytest.approx(90.0, abs=1e-6)
