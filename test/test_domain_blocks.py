import pytest
import numpy as np
from khimsim import (
    System, Simulator, PeriodicClock,
    StateSpace, SaturationDynamic, KalmanFilter,
    DCMotor, DifferentialDrive, PurePursuit,
    StandardAtmosphere, RigidBody6DOF,
    CSTR, ControlValve,
    FIRFilter, WhiteNoise,
    ChirpGenerator, FreeSpaceLoss,
    QAMModulator, QAMDemodulator, MultipathChannel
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
    x_est = kf.update(0.1, np.array([0.0]), np.array([1.0, 1.2]))
    assert np.isclose(x_est[0], 1.1833, atol=1e-3)


def test_dc_motor():
    motor = DCMotor(R=1.0, L=0.1, J=0.1, b=0.1, Kb=0.01, Kt=0.01)
    # dx = f(t, x, u)
    # x = [i_a, omega]
    # u = [V, tau_L]
    x = np.array([0.0, 0.0])
    u = np.array([10.0, 0.0])
    dx = motor.derivative(0, x, u)
    # di_a = (10 - 0 - 0)/0.1 = 100
    # domega = (0 - 0 - 0)/0.1 = 0
    assert np.allclose(dx, [100.0, 0.0])
    
    # Output: [omega, tau = Kt * i_a]
    x_active = np.array([2.0, 50.0])
    out = motor.output(0, x_active)
    assert np.allclose(out, [50.0, 0.02])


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


def test_standard_atmosphere():
    atm = StandardAtmosphere()
    # At sea level (h = 0)
    out_sea = atm.output(np.array([0.0]))
    assert np.isclose(out_sea[0], 288.15)  # Temp K
    assert np.isclose(out_sea[1], 101325.0) # Press Pa
    
    # At 1000m
    out_1k = atm.output(np.array([1000.0]))
    assert out_1k[0] < 288.15
    assert out_1k[1] < 101325.0


def test_rigid_body_6dof():
    body = RigidBody6DOF(mass=2.0, inertia=np.diag([1.0, 2.0, 3.0]))
    x = np.array([0,0,0, 0,0,0, 1,0,0,0, 0,0,0], dtype=float)
    u = np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float) # force 4N along body x
    
    dx = body.derivative(0, x, u)
    # dv_body = F/m = [4.0, 0.0, 0.0] / 2.0 = [2.0, 0.0, 0.0]
    # dpos = R @ v_body = 0 (since v_body is currently 0)
    assert np.allclose(dx[3:6], [2.0, 0.0, 0.0])


def test_cstr():
    cstr = CSTR(V=100.0, Ca0=0.5, T0=350.0)
    x = np.array([0.5, 350.0])
    u = np.array([1.0, 350.0, 300.0, 10.0]) # Ca_in, T_in, T_c, F
    dx = cstr.derivative(0, x, u)
    assert len(dx) == 2


def test_control_valve():
    valve = ControlValve(Cv=2.0, characteristic="linear", SG=1.0)
    # fully open, pressure drop = 4.0
    # q = 2.0 * 1.0 * sqrt(4.0) = 4.0
    out = valve.output(np.array([1.0, 4.0]))
    assert np.allclose(out, [4.0])


def test_fir_filter():
    b = [0.5, 0.5]
    clock = PeriodicClock(period=0.1)
    fir = FIRFilter(b, clock)
    fir.initialize()
    
    # Step 1: u[0]=2.0. State xd has delay history.
    # Output: y = b[0]*u + b[1]*xd = 0.5*2.0 + 0.5*0.0 = 1.0
    y = fir.output(0.0, np.array([0.0]), np.array([2.0]))
    assert np.isclose(y[0], 1.0)
    
    # State update shifts in u: [2.0]
    xd_new = fir.update(0.0, np.array([0.0]), np.array([2.0]))
    assert np.allclose(xd_new, [2.0])


def test_white_noise():
    # Stateless test
    noise = WhiteNoise(mean=1.0, std=0.0) # zero variance
    out = noise.output(0.0, None, None, None)
    assert np.isclose(out[0], 1.0)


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
    out = channel.output(0.0, None, None, np.array([2.0, 3.0]))
    assert np.allclose(out, [2.0, 3.0])
