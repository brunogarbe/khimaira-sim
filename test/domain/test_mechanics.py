"""Tests for ConstrainedMechanism: unconstrained dynamics, holonomic
constraints (energy conservation + constraint satisfaction), Lagrange
multipliers, finite-difference vs analytic Jacobian, and multibody loops."""

import numpy as np

from blocksim import System, Simulator, Block, ConstrainedMechanism


G = 9.81


def _run(mech, t_final=5.0, dt=0.005):
    sys = System()
    sys.add(mech)
    return mech, Simulator(sys).run(0.0, t_final, dt_max=dt)


# ==============================================================================
# unconstrained: M q'' = Q reduces to Newton's law
# ==============================================================================
def test_unconstrained_projectile():
    m = 2.0
    v0 = np.array([3.0, 5.0])
    mech = ConstrainedMechanism(
        mass=np.diag([m, m]),
        forces=lambda t, q, qd: np.array([0.0, -m * G]),
        q0=[0.0, 0.0],
        qd0=v0,
        names=["x", "y"],
        name="proj",
    )
    mech, res = _run(mech, t_final=1.0)
    P = mech.positions(res)
    t = res.t
    assert np.max(np.abs(P[0] - v0[0] * t)) < 1e-6
    assert np.max(np.abs(P[1] - (v0[1] * t - 0.5 * G * t**2))) < 1e-6
    assert mech.m == 0  # no constraints
    assert mech.multipliers(res).shape == (0, len(t))


# ==============================================================================
# Cartesian pendulum: constraint held, energy conserved, matches theta-pendulum
# ==============================================================================
def _pendulum(L=1.0, m=1.0, th0=np.pi / 2, jac=True):
    kw = dict(
        mass=np.diag([m, m]),
        forces=lambda t, q, qd: np.array([0.0, -m * G]),
        constraint=lambda q: np.array([0.5 * (q[0] ** 2 + q[1] ** 2 - L**2)]),
        q0=[L * np.sin(th0), -L * np.cos(th0)],
        qd0=[0.0, 0.0],
        alpha=10.0,
        beta=10.0,
        names=["x", "y"],
        name="pend",
    )
    if jac:
        kw["jacobian"] = lambda q: np.array([[q[0], q[1]]])
    return ConstrainedMechanism(**kw)


def test_pendulum_constraint_and_energy():
    L, m = 1.0, 1.0
    mech, res = _run(_pendulum(L, m), t_final=8.0)
    x, y = mech.positions(res)
    vx, vy = mech.velocities(res)
    # Baumgarte keeps the state on the manifold
    assert np.max(np.abs(x**2 + y**2 - L**2)) < 1e-6
    # energy is conserved
    E = 0.5 * m * (vx**2 + vy**2) + m * G * y
    assert np.max(np.abs(E - E[0])) < 1e-5


def test_pendulum_matches_minimal_coordinate():
    L, m, th0 = 1.0, 1.0, 1.0  # 1 rad, moderate amplitude

    class ThetaPendulum(Block):
        def __init__(self):
            super().__init__(num_outputs=1, num_states=2, name="theta")
            self.x0 = np.array([th0, 0.0])

        def derivative(self, t, x):
            return np.array([x[1], -(G / L) * np.sin(x[0])])

        def output(self, t, x):
            return np.array([x[0]])

    sysm = System()
    thp = sysm.add(ThetaPendulum())
    res_min = Simulator(sysm).run(0.0, 4.0, dt_max=0.002)

    mech, res_c = _run(_pendulum(L, m, th0=th0), t_final=4.0, dt=0.002)
    x, y = mech.positions(res_c)
    theta_c = np.arctan2(x, -y)  # recover the angle
    theta_min = np.interp(res_c.t, res_min.t, res_min[thp])
    assert np.max(np.abs(theta_c - theta_min)) < 1e-3


def test_pendulum_tension_multiplier():
    # start hanging straight down and released from rest at a small angle;
    # at the LOWEST point the rod tension is m g + m v^2 / L
    L, m = 1.0, 1.0
    mech, res = _run(_pendulum(L, m, th0=0.4), t_final=4.0)
    x, y = mech.positions(res)
    vx, vy = mech.velocities(res)
    lam = mech.multipliers(res)[0]
    # the constraint force on the mass is G^T lambda = lambda * (x, y);
    # its magnitude is |lambda| * L. At the bottom (y minimal) compare to
    # m g + m v^2 / L
    i_bottom = np.argmin(y)
    tension = abs(lam[i_bottom]) * L
    v2 = vx[i_bottom] ** 2 + vy[i_bottom] ** 2
    assert abs(tension - (m * G + m * v2 / L)) < 1e-3


def test_finite_difference_jacobian_matches_analytic():
    # omitting `jacobian` -> central finite differences; must agree closely
    mech_a, res_a = _run(_pendulum(jac=True), t_final=4.0)
    mech_f, res_f = _run(_pendulum(jac=False), t_final=4.0)
    xa = mech_a.positions(res_a)[0]
    xf = np.interp(res_a.t, res_f.t, mech_f.positions(res_f)[0])
    # the finite-difference Gdot introduces ~1e-8/step error; over a large-
    # amplitude 4 s swing it accumulates to ~4e-5 (0.004% of the amplitude)
    assert np.max(np.abs(xa - xf)) < 1e-4


# ==============================================================================
# a general holonomic constraint: bead on a parabolic wire y = x^2
# ==============================================================================
def test_bead_on_parabola_energy():
    m = 1.0
    mech = ConstrainedMechanism(
        mass=np.diag([m, m]),
        forces=lambda t, q, qd: np.array([0.0, -m * G]),
        constraint=lambda q: np.array([q[1] - q[0] ** 2]),  # y - x^2 = 0
        jacobian=lambda q: np.array([[-2.0 * q[0], 1.0]]),
        q0=[1.0, 1.0],
        qd0=[0.0, 0.0],
        alpha=20.0,
        beta=20.0,
        names=["x", "y"],
        name="bead",
    )
    mech, res = _run(mech, t_final=6.0)
    x, y = mech.positions(res)
    vx, vy = mech.velocities(res)
    assert np.max(np.abs(y - x**2)) < 1e-4  # stays on the wire
    E = 0.5 * m * (vx**2 + vy**2) + m * G * y
    assert np.max(np.abs(E - E[0])) < 1e-4


# ==============================================================================
# multibody, multiple constraints: double pendulum in Cartesian coords
# ==============================================================================
def test_double_pendulum_energy():
    m1, m2, L1, L2 = 1.0, 1.0, 1.0, 1.0

    def constraint(q):
        x1, y1, x2, y2 = q
        return np.array(
            [
                0.5 * (x1**2 + y1**2 - L1**2),
                0.5 * ((x2 - x1) ** 2 + (y2 - y1) ** 2 - L2**2),
            ]
        )

    def jacobian(q):
        x1, y1, x2, y2 = q
        dx, dy = x2 - x1, y2 - y1
        return np.array([[x1, y1, 0.0, 0.0], [-dx, -dy, dx, dy]])

    mech = ConstrainedMechanism(
        mass=np.diag([m1, m1, m2, m2]),
        forces=lambda t, q, qd: np.array([0.0, -m1 * G, 0.0, -m2 * G]),
        constraint=constraint,
        jacobian=jacobian,
        q0=[L1, 0.0, L1 + L2, 0.0],
        qd0=[0.0, 0.0, 0.0, 0.0],  # both horizontal
        alpha=20.0,
        beta=20.0,
        name="double",
    )
    assert mech.m == 2 and mech.n == 4
    mech, res = _run(mech, t_final=5.0, dt=0.002)
    P, V = mech.positions(res), mech.velocities(res)
    x1, y1, x2, y2 = P
    vx1, vy1, vx2, vy2 = V
    assert np.max(np.abs(x1**2 + y1**2 - L1**2)) < 1e-4
    assert np.max(np.abs((x2 - x1) ** 2 + (y2 - y1) ** 2 - L2**2)) < 1e-4
    E = (
        0.5 * m1 * (vx1**2 + vy1**2)
        + 0.5 * m2 * (vx2**2 + vy2**2)
        + G * (m1 * y1 + m2 * y2)
    )
    assert np.max(np.abs(E - E[0])) < 5e-3  # chaotic but conservative


def test_output_layout_and_accessors():
    mech, res = _run(_pendulum(), t_final=0.5)
    assert mech.num_outputs == 2 * mech.n + mech.m  # q, qd, lambda
    assert mech.positions(res).shape == (mech.n, len(res.t))
    assert mech.velocities(res).shape == (mech.n, len(res.t))
    assert mech.multipliers(res).shape == (mech.m, len(res.t))
