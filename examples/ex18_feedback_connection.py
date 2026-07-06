"""
Example 18 -- System.feedback(): closing a loop in one call
===========================================================

THE MODEL
    Two autonomous feedback pairs, each closed with a single call:

    (a)  integrator <-> Gain(-2):
             dy/dt = -2 y,  y(0) = 1     =>   y = e^(-2t)

    (b)  first-order lag  G(s) = 2/(0.5 s + 1)  <-> Gain(-3):
             the loop gain moves the pole:
             tau y' = -y + K u,  u = -3 y   =>   y' = -(1 + K*3)/tau * y
             with K = 2, tau = 0.5:  y = e^(-14 t)

WHY IT MATTERS
    Feedback is THE structural idea of control -- and the most wired
    pattern in any diagram. sys.feedback(forward, backward) closes the
    pair with two connections (forward output -> backward input, backward
    output -> forward input) and auto-registers both blocks. Deliberately,
    it inserts NOTHING else: no summing junction, no sign flip. That keeps
    it honest -- what you get is exactly the two wires -- and makes the
    sign convention explicit in the backward block (Gain(-2), not a hidden
    negative feedback assumption). For reference tracking, wire a Sum
    yourself (see examples 06/11) or use wire expressions (example 22).

HOW IT IS SOLVED
    feedback() adds unregistered blocks and calls connect() twice. The
    loop is legal without algebraic-loop machinery because the forward
    blocks' outputs do not feed through u instantaneously (integrator /
    state-space state).

VERIFICATION (analytic)
    Both closed loops are pure exponential decays with hand-computable
    rates; the full trajectories are asserted pointwise.
"""
import os
import numpy as np
from khimsim import System, Simulator, Integrator, Gain, TransferFunction


def main():
    # ---- (a) integrator + gain --------------------------------------------
    sys_a = System()
    plant_a = Integrator(initial_value=1.0, name="plant")
    ctl_a = Gain(-2.0, name="ctl")
    sys_a.feedback(plant_a, ctl_a)          # one call: both blocks, both wires

    assert plant_a in sys_a.blocks and ctl_a in sys_a.blocks   # auto-added
    assert len(sys_a.connections) == 2                          # exactly 2 wires

    res_a = Simulator(sys_a).run(0.0, 3.0, dt_max=0.01)
    err_a = np.max(np.abs(res_a[plant_a] - np.exp(-2.0 * res_a.t)))
    print(f"(a) integrator loop: max |sim - e^-2t| = {err_a:.3e}")
    assert err_a < 1e-6

    # ---- (b) first-order lag + gain ----------------------------------------
    K, tau, Kf = 2.0, 0.5, 3.0
    sys_b = System()
    # tf2ss of K/(tau s + 1): y = (K/tau) x, so x0 = tau/K puts y(0) = 1
    plant_b = TransferFunction([K], [tau, 1.0], x0=[tau / K], name="lag")
    ctl_b = Gain(-Kf, name="ctl")
    sys_b.feedback(plant_b, ctl_b)

    rate = (1.0 + K * Kf) / tau             # = 14: feedback moves the pole
    res_b = Simulator(sys_b).run(0.0, 1.0, dt_max=0.002)
    err_b = np.max(np.abs(res_b[plant_b] - np.exp(-rate * res_b.t)))
    print(f"(b) lag loop: pole moved from -{1/tau:g} to -{rate:g}, "
          f"max error = {err_b:.3e}")
    assert err_b < 1e-6

    _plot(res_a, plant_a, res_b, plant_b, rate)
    print("ex18 OK -- all assertions passed")


def _plot(res_a, plant_a, res_b, plant_b, rate):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.semilogy(res_a.t, res_a[plant_a], label="integrator loop: e^{-2t}")
    plt.semilogy(res_b.t, res_b[plant_b], label=f"lag loop: e^{{-{rate:g}t}}")
    plt.xlabel("t [s]"); plt.ylabel("y (log)"); plt.legend()
    plt.title("sys.feedback(): two-block loops, exponential decays")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex18_feedback_connection.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
