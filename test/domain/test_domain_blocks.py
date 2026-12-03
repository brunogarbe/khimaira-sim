import numpy as np
from blocksim import (
    Constant,
    Simulator,
    System,
    PeriodicClock,
    StateSpace,
    SaturationDynamic,
    KalmanFilter,
    DifferentialDrive,
    PurePursuit,
    StandardAtmosphere,
    RigidBody6DOF,
    ChirpGenerator,
    FreeSpaceLoss,
    QAMModulator,
    QAMDemodulator,
    MultipathChannel,
)


def test_state_space():
    # 1D first-order lag: dx/dt = -2x + 3u, y = x
    A = np.array([[-2.0]])
    B = np.array([[3.0]])
    C = np.array([[1.0]])
    D = np.array([[0.0]])

    sys = System()
    ss = StateSpace(A, B, C, D, x0=[0.0])
    sys.add(ss)
    sys.compile()

    # Verify properties
    assert not ss.has_direct_feedthrough
    assert np.allclose(ss.derivative(0, np.array([0.0]), np.array([1.0])), [3.0])
    assert np.allclose(ss.output(0, np.array([2.0]), np.array([1.0])), [2.0])


def test_saturation_dynamic():
    sat = SaturationDynamic()
    # input u=5.0, min=-1.0, max=2.0 -> y=2.0
    assert np.allclose(sat.output(np.array([5.0, -1.0, 2.0])), [2.0])
    # input u=-3.0, min=-1.0, max=2.0 -> y=-1.0
    assert np.allclose(sat.output(np.array([-3.0, -1.0, 2.0])), [-1.0])
    # input u=0.5, min=-1.0, max=2.0 -> y=0.5
    assert np.allclose(sat.output(np.array([0.5, -1.0, 2.0])), [0.5])


def test_kalman_filter():
    # 1D random walk: x[k+1] = x[k] + u[k] + w[k]
    # y[k] = x[k] + v[k]
    A = np.array([[1.0]])
    B = np.array([[1.0]])
    C = np.array([[1.0]])
    Q = np.array([[0.1]])
    R = np.array([[0.1]])

    clock = PeriodicClock(period=0.1)
    kf = KalmanFilter(A, B, C, Q, R, clock, x0=[0.0], P0=[[1.0]])
    kf.initialize()

    # Update with control input u=1.0, measurement y=1.2
    # Prediction: x_pred = 1.0 * 0.0 + 1.0 * 1.0 = 1.0
    # P_pred = 1.0 * 1.0 * 1.0 + 0.1 = 1.1
    # Correction: S = 1.0 * 1.1 * 1.0 + 0.1 = 1.2
    # K = 1.1 / 1.2 = 0.9167
    # x_est = 1.0 + 0.9167 * (1.2 - 1.0 * 1.0) = 1.0 + 0.9167 * 0.2 = 1.1833
    # update() assigns the estimate on self and returns nothing -- the
    # engine discards its return value. Reading it back is output()'s job.
    kf.update(0.1, np.array([1.0, 1.2]))
    assert np.isclose(kf.output(0.1)[0], 1.1833, atol=1e-3)


def test_a_clocked_kalman_filter_actually_estimates():
    """The regression `test_kalman_filter` could not be.

    That test hands `update()` the state as an argument and reads its
    return value -- neither of which the engine does. It passed while a
    filter driven through a `Simulator` produced NaN for the whole run:
    `clock.bind()` was never called, and `output()` returned an `xd`
    argument that arrives as None.
    """
    A = np.array([[1.0, 0.1], [0.0, 1.0]])
    B = np.zeros((2, 1))
    C = np.array([[1.0, 0.0]])
    clock = PeriodicClock(period=0.1)

    sys = System()
    kf = sys.add(
        KalmanFilter(
            A,
            B,
            C,
            Q=np.eye(2) * 1e-3,
            R=np.array([[0.05]]),
            clock=clock,
            x0=[0.0, 0.0],
            name="kf",
        )
    )
    control = sys.add(Constant(0.0, name="u"))
    measurement = sys.add(Constant(1.0, name="y"))
    sys.connect(control, 0, kf, 0)
    sys.connect(measurement, 0, kf, 1)
    sys.compile()

    # an estimate made at the last tick cannot depend on this instant's
    # input, so the filter breaks algebraic loops
    assert kf.has_direct_feedthrough is False

    res = Simulator(sys).run(0.0, 5.0)
    out = np.asarray(res[kf])
    assert np.all(np.isfinite(out)), "the filter produced non-finite estimates"
    # a constant measurement of 1.0 should be tracked
    assert abs(out[0][-1] - 1.0) < 0.01
    # and the covariance should have settled well below where it started
    assert np.trace(kf.P) < np.trace(kf.initial_P)


def test_differential_drive():
    robot = DifferentialDrive(radius=0.1, width=0.5)
    # right wheel=10 rad/s, left wheel=10 rad/s (straight line)
    # v = 0.1/2 * (10 + 10) = 1.0 m/s
    # omega = 0.1/0.5 * (10 - 10) = 0.0 rad/s
    # heading theta = 0 -> dx = 1.0, dy = 0.0, dtheta = 0.0
    x = np.array([0.0, 0.0, 0.0])
    u = np.array([10.0, 10.0])
    dx = robot.derivative(0, x, u)
    assert np.allclose(dx, [1.0, 0.0, 0.0])


def test_pure_pursuit():
    path = np.array([[0, 0], [2.0, 0.0], [4.0, 0.0]])
    pp = PurePursuit(path, lookahead=2.0, v_const=1.0)

    # robot at (0, 0, 0), path is straight along x axis.
    # target waypoint is lookahead distance (2.0) away: (2.0, 0.0)
    # local coordinates: dx = 2.0, dy = 0.0 -> y_local = 0.0
    # omega cmd should be 0.0
    out = pp.output(np.array([0.0, 0.0, 0.0]))
    assert np.allclose(out, [1.0, 0.0])


def test_pure_pursuit_looks_ahead_after_it_has_set_off():
    """The regression the test above could not be.

    `test_pure_pursuit` checks the robot standing at the path start,
    which is the one position where selecting the first qualifying
    waypoint in ARRAY order happens to be right. One waypoint later,
    every point already passed is again further away than the lookahead,
    so the scan picked one BEHIND the robot and the tracker steered back
    towards it -- on a straight path the robot turned around and circled.
    """
    path = np.array([[x, 0.0] for x in np.linspace(0.0, 12.0, 61)])
    tracker = PurePursuit(path, lookahead=1.0, v_const=0.5)

    for position in (0.0, 1.0, 3.0, 5.0, 8.0):
        speed, turn = tracker.output(np.array([position, 0.0, 0.0]))
        assert speed == 0.5
        # dead on a straight path pointing along it: nothing to correct
        assert abs(turn) < 1e-9, (
            f"at x={position} the tracker commands {turn:+.3f} rad/s on a "
            f"straight path it is already on -- it is aiming behind itself"
        )

    # and displaced off the path it steers back TOWARDS it, not away
    _, turn = tracker.output(np.array([5.0, -0.3, 0.0]))
    assert turn > 0.0, "displaced to -y, the tracker should steer +y"


def test_standard_atmosphere():
    atm = StandardAtmosphere()
    # At sea level (h = 0)
    out_sea = atm.output(np.array([0.0]))
    assert np.isclose(out_sea[0], 288.15)  # Temp K
    assert np.isclose(out_sea[1], 101325.0)  # Press Pa

    # At 1000m
    out_1k = atm.output(np.array([1000.0]))
    assert out_1k[0] < 288.15
    assert out_1k[1] < 101325.0


def test_rigid_body_6dof():
    body = RigidBody6DOF(mass=2.0, inertia=np.diag([1.0, 2.0, 3.0]))
    x = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=float)
    u = np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)  # force 4N along body x

    dx = body.derivative(0, x, u)
    # dv_body = F/m = [4.0, 0.0, 0.0] / 2.0 = [2.0, 0.0, 0.0]
    # dpos = R @ v_body = 0 (since v_body is currently 0)
    assert np.allclose(dx[3:6], [2.0, 0.0, 0.0])


def test_chirp_generator():
    chirp = ChirpGenerator(fc=1000.0, B=100.0, tau=0.5, pri=1.0)
    # At t=0.0 (inside pulse width)
    out1 = chirp.output(0.0)
    assert np.isclose(out1[0], 1.0)

    # At t=0.6 (outside pulse width)
    out2 = chirp.output(0.6)
    assert np.isclose(out2[0], 0.0)


def test_free_space_loss():
    loss = FreeSpaceLoss(G=2.0, lambda_val=0.5, rcs=10.0, two_way=False)
    # one-way loss: Pr = Pt * G^2 * lambda^2 / (4 * pi * d)^2
    # Pt = 100W, d = 1/(4*pi) m
    # Pr = 100 * 4 * 0.25 / 1 = 100W
    out = loss.output(np.array([100.0, 1.0 / (4.0 * np.pi)]))
    assert np.isclose(out[0], 100.0)


def test_qam_mod_demod():
    mod = QAMModulator(M=16)
    demod = QAMDemodulator(M=16)

    # Test all symbols [0, 15] round-trip
    for sym in range(16):
        iq = mod.output(np.array([sym]))
        sym_decoded = demod.output(iq)
        assert int(sym_decoded[0]) == sym


def test_multipath_channel():
    channel = MultipathChannel(fading="none", noise_std=0.0)
    out = channel.output(0.0, np.array([2.0, 3.0]))
    assert np.allclose(out, [2.0, 3.0])


def test_a_clocked_channel_actually_produces_samples():
    """The regression this file did not have.

    The only channel test used to call `output(t, None, None, u)`
    directly -- the unclocked path, with the `xd` argument the engine
    passes -- and passed while a CLOCKED channel emitted NaN for the
    whole run. It was wrong in both possible ways at once: `clock.bind()`
    was never called so `update()` never ran, and `output()` returned the
    `xd` argument, which the engine always passes as None.

    Driving one through the engine is the only thing that could have
    caught it.
    """
    clock = PeriodicClock(period=1.0)
    channel = MultipathChannel(
        fading="none", noise_std=0.5, seed=0, clock=clock, name="channel"
    )
    sys = System()
    sys.add(channel)
    for port, value in enumerate((3.0, -1.0)):
        source = sys.add(Constant(value, name=f"u{port}"))
        sys.connect(source, 0, channel, port)
    sys.compile()

    # a held sample cannot depend on the input now, so it breaks loops
    assert channel.has_direct_feedthrough is False

    res = Simulator(sys).run(0.0, 8.0)
    out = np.asarray(res[channel])

    assert np.all(np.isfinite(out)), "a clocked channel emitted non-finite samples"
    # noise only, no fading: the samples scatter about the input
    assert abs(np.mean(out[0]) - 3.0) < 0.6
    assert abs(np.mean(out[1]) + 1.0) < 0.6
    # and they are HELD -- one draw per tick, not one per solver evaluation
    assert 2 <= len(np.unique(np.round(out[0], 9))) <= 10, (
        "the channel should redraw once per tick, not on every evaluation"
    )


def test_an_unclocked_channel_still_has_feedthrough():
    channel = MultipathChannel(fading="none", noise_std=0.0)
    assert channel.has_direct_feedthrough is True
