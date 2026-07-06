"""
Example 06 -- Cruise control: P vs PI speed control of a first-order plant
==========================================================================

THE MODEL
    A vehicle's speed (or a DC motor's velocity) responds to throttle u as
    a first-order lag:

        plant   G(s) = K / (tau s + 1)          (K = 2, tau = 0.5)

    A feedback loop compares the speed y to the set-point r and applies

        P  controller:  u = Kp e                (e = r - y)
        PI controller:  u = Kp e + Ki int(e)

WHY IT MATTERS
    This is the canonical illustration of the single most important fact
    of classical control: PROPORTIONAL control of a type-0 plant leaves a
    steady-state error (the loop needs a nonzero e to hold a nonzero u),
    while adding an INTEGRATOR drives the error to exactly zero, because
    the integral keeps ratcheting u until e = 0. The price is a slower,
    second-order (possibly oscillatory) transient.

HOW IT IS SOLVED
    Two Systems are wired from library blocks: Constant (set-point),
    Sum('+-') (error), Gain or PIDController, TransferFunction (plant),
    with the plant output fed back to the Sum. The loop contains the
    plant's state, which has no direct feedthrough, so this is NOT an
    algebraic loop -- compile() orders the blocks and solve_ivp runs.

VERIFICATION (analytic)
    P : closed loop is again first order --
            y(t) = r Kcl (1 - e^(-t/tau_cl)),
            Kcl = Kp K / (1 + Kp K),  tau_cl = tau / (1 + Kp K)
        steady-state error  e_ss = r / (1 + Kp K)  (nonzero!)
    PI: closed loop T(s) = K(Kp s + Ki) / (tau s^2 + (1+K Kp)s + K Ki);
        y(t) is evaluated in closed form by partial fractions over the
        exact pole locations; e_ss = 0 by the final-value theorem.
"""
import os
import numpy as np
from khimsim import (System, Simulator, Constant, Sum, Gain,
                     TransferFunction, PIDController)


def out_idx(sys, blk, port=0):
    return sys.blocks_spec[blk].output_index[port]


K, TAU = 2.0, 0.5
R = 1.0                       # speed set-point


def build_loop(controller):
    sys = System()
    ref = sys.add(Constant(R, name="setpoint"))
    err = sys.add(Sum(signs="+-", name="error"))
    ctl = sys.add(controller)
    plant = sys.add(TransferFunction(num=[K], den=[TAU, 1.0], name="plant"))
    sys.connect(ref, 0, err, 0)
    sys.connect(plant, 0, err, 1)      # feedback
    sys.connect(err, 0, ctl, 0)
    sys.connect(ctl, 0, plant, 0)
    return sys, plant


def main():
    # ---------------- P control -------------------------------------------
    Kp = 4.0
    sys_p, plant_p = build_loop(Gain(Kp, name="P"))
    t, y = Simulator(sys_p).run(0.0, 3.0, dt_max=0.005)
    y_p = y[out_idx(sys_p, plant_p), :]

    Kcl = Kp * K / (1.0 + Kp * K)
    tau_cl = TAU / (1.0 + Kp * K)
    y_exact = R * Kcl * (1.0 - np.exp(-t / tau_cl))

    err = np.max(np.abs(y_p - y_exact))
    print(f"P : max |sim - analytic| = {err:.3e}")
    assert err < 1e-6

    e_ss_theory = R / (1.0 + Kp * K)
    e_ss_sim = R - y_p[-1]
    print(f"P : steady-state error = {e_ss_sim:.6f} (theory {e_ss_theory:.6f})")
    assert abs(e_ss_sim - e_ss_theory) < 1e-4, "P control must leave 1/(1+KpK) offset"

    # ---------------- PI control ------------------------------------------
    Kp2, Ki2 = 1.5, 1.0
    sys_pi, plant_pi = build_loop(PIDController(Kp=Kp2, Ki=Ki2, Kd=0.0, name="PI"))
    # slowest closed-loop pole is ~ -0.54, so run long enough (>10 time
    # constants) for the steady-state assertion to be meaningful
    t2, y2 = Simulator(sys_pi).run(0.0, 20.0, dt_max=0.005)
    y_pi = y2[out_idx(sys_pi, plant_pi), :]

    # exact step response by partial fractions:
    # Y(s) = R * N(s) / (s D(s)), N = K(Kp2 s + Ki2), D = tau s^2 + (1+K Kp2) s + K Ki2
    a2, a1, a0 = TAU, 1.0 + K * Kp2, K * Ki2
    poles = np.roots([a2, a1, a0])
    assert abs(poles[0] - poles[1]) > 1e-9, "example assumes distinct poles"

    def N(s):
        return K * (Kp2 * s + Ki2)

    def Dp(s):                       # D'(s)
        return 2 * a2 * s + a1

    y_exact2 = np.full_like(t2, R * N(0) / a0)       # residue at s=0 -> R*T(0) = R
    for p in poles:
        res = N(p) / (p * Dp(p))
        y_exact2 = y_exact2 + np.real(R * res * np.exp(p * t2))

    err2 = np.max(np.abs(y_pi - y_exact2))
    print(f"PI: max |sim - analytic| = {err2:.3e}")
    assert err2 < 1e-5

    e_ss_pi = abs(R - y_pi[-1])
    print(f"PI: steady-state error = {e_ss_pi:.2e} (theory 0)")
    assert e_ss_pi < 1e-4, "PI control must remove the steady-state error"

    _plot(t, y_p, t2, y_pi, e_ss_theory)
    print("ex06 OK -- all assertions passed")


def _plot(t, y_p, t2, y_pi, e_ss):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, y_p, label="P control")
    plt.plot(t2, y_pi, label="PI control")
    plt.axhline(R, color="k", ls="--", lw=1, label="set-point")
    plt.axhline(R - e_ss, color="r", ls=":", lw=1, label="P steady state (offset)")
    plt.xlabel("t [s]"); plt.ylabel("speed"); plt.legend()
    plt.title("Cruise control: P leaves an offset, PI does not")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex06_cruise_control_p_pi.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
