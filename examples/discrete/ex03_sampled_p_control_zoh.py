"""
Example 11 -- Sampled P-control with a Zero-Order Hold
======================================================

THE MODEL
    A continuous integrator plant is controlled by a DIGITAL proportional
    controller: the error is sampled every Ts seconds, held constant by a
    ZOH, scaled by Kp, and applied to the plant until the next sample.

        plant:  dy/dt = u(t)                (Integrator, y(0) = 0)
        loop :  e(t) = r - y(t)
                u(t) = Kp * e(t_k)   for t in [t_k, t_k + Ts)

WHY IT MATTERS
    Every real controller runs on a processor: it sees the plant only at
    sampling instants and holds its output constant in between. That HOLD
    changes the mathematics -- the closed loop is exactly a discrete-time
    system, and sampling can DESTABILIZE a loop that is stable in
    continuous time: here the gain margin is Kp Ts < 2, a limit that does
    not exist for the continuous loop (stable for every Kp > 0). This is
    the simplest model that exhibits the fundamental cost of digital
    control.

HOW IT IS SOLVED
    The ZOH block is clocked: at each tick it samples its input (the
    current error, computed from the plant's continuous state) and holds
    it. The Scheduler cuts the timeline at the ticks; within each region
    the input is constant, so solve_ivp integrates an exact straight line.

VERIFICATION (analytic)
    Between samples y ramps linearly; at the samples the exact discrete
    recurrence is

        y_{k+1} = y_k + Kp Ts (r - y_k)   =>   y_k = r [1 - (1 - Kp Ts)^k]

    and for t in [t_k, t_k + Ts):  y(t) = y_k + Kp (r - y_k)(t - t_k).
    The whole trajectory (sampled AND intersample) is asserted pointwise.
"""
import os
import numpy as np
from khimsim import (System, Simulator, Constant, Sum, Gain,
                     ZeroOrderHolder, Integrator)


def out_idx(sys, blk, port=0):
    return sys.blocks_spec[blk].output_index[port]


def main():
    r, Kp, Ts = 1.0, 2.0, 0.2          # contraction factor 1 - Kp Ts = 0.6
    T_end = 3.0

    sys = System()
    ref = sys.add(Constant(r, name="setpoint"))
    err = sys.add(Sum(signs="+-", name="error"))
    zoh = sys.add(ZeroOrderHolder(period=Ts, name="sampler"))
    gain = sys.add(Gain(Kp, name="Kp"))
    plant = sys.add(Integrator(initial_value=0.0, name="plant"))
    sys.connect(ref, 0, err, 0)
    sys.connect(plant, 0, err, 1)
    sys.connect(err, 0, zoh, 0)
    sys.connect(zoh, 0, gain, 0)
    sys.connect(gain, 0, plant, 0)

    t, y = Simulator(sys).run(0.0, T_end, dt_max=0.01)
    y_sim = y[out_idx(sys, plant), :]

    # ---- exact hybrid trajectory ------------------------------------------
    contraction = 1.0 - Kp * Ts
    k = np.floor(t / Ts + 1e-9).astype(int)
    y_k = r * (1.0 - contraction ** k)                     # value at the last tick
    y_exact = y_k + Kp * (r - y_k) * (t - k * Ts)          # linear ramp since then

    err_max = np.max(np.abs(y_sim - y_exact))
    print(f"max |sim - exact sampled-data solution| = {err_max:.3e}")
    assert err_max < 1e-7

    # geometric convergence at the samples: 1 - y_k = (1 - Kp Ts)^k
    for kk in [1, 3, 6, 10]:
        i = np.argmin(np.abs(t - kk * Ts))
        assert abs((r - y_sim[i]) - contraction ** kk) < 1e-7

    print(f"final error = {r - y_sim[-1]:.2e} "
          f"(theory {contraction ** int(T_end / Ts):.2e})")

    _plot(t, y_sim, y_exact, y[out_idx(sys, zoh), :], r)
    print("ex11 OK -- all assertions passed")


def _plot(t, y_sim, y_exact, e_held, r):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, y_sim, label="plant output (piecewise-linear)")
    plt.plot(t, y_exact, "k--", lw=1, label="exact discrete recurrence")
    plt.step(t, e_held, where="post", color="0.6", label="held error (ZOH)")
    plt.axhline(r, color="r", ls=":", lw=1)
    plt.xlabel("t [s]"); plt.legend(); plt.title("Sampled P-control with ZOH")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex11_sampled_p_control_zoh.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
