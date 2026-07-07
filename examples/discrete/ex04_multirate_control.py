"""
Example 13 -- Multi-rate digital control: fast inner loop, slow outer loop
==========================================================================

THE MODEL
    A servo positioning system (double-integrator plant: u = acceleration,
    v = velocity, p = position) under a classic CASCADE of two digital
    controllers running at DIFFERENT rates:

        outer loop (position, SLOW, H = 0.25 s):
            vc = Kp (r - p)          sampled & held by ZOH_slow
        inner loop (velocity, FAST, h = 0.05 s):
            u  = Kv (vc - v)         sampled & held by ZOH_fast

WHY IT MATTERS
    Real control stacks are multi-rate by construction: a current/velocity
    loop runs at kHz on the drive, a position loop at 100 Hz on the motion
    controller, a trajectory planner at 10 Hz upstream. The inner loop
    must be fast enough to look "transparent" to the outer loop, which can
    then run slower and cheaper. Simulating this correctly requires the
    engine to merge ASYNCHRONOUS clocks: every 5th fast tick coincides
    with a slow tick, and at those instants the update ORDER matters (the
    outer controller updates first, so the inner one samples the fresh
    velocity command -- the order follows the order the blocks were added).

HOW IT IS SOLVED
    Two independent PeriodicClocks (0.25 s and 0.05 s). The Scheduler
    merges their tick sets into region boundaries; at coincident ticks
    both clocks fire, each clock's block batch re-reading the diagram
    outputs. Between ticks both holds are constant, so the plant sees
    piecewise-constant acceleration.

VERIFICATION (exact discrete recurrence)
    With u constant on each fast interval the plant advances EXACTLY:

        v_{k+1} = v_k + h u_k
        p_{k+1} = p_k + h v_k + h^2 u_k / 2

    where u_k = Kv (vc - v_k) and vc is refreshed from p_k at every 5th
    tick. This 6-line replica reproduces the hybrid trajectory to solver
    precision and is asserted at every fast tick, plus convergence p -> r.
"""
import os
import numpy as np
from khimsim import (System, Simulator, Constant, Sum, Gain,
                     ZeroOrderHolder, Integrator)


def out_idx(sys, blk, port=0):
    return sys.blocks_spec[blk].output_index[port]


def main():
    r = 1.0
    H, h = 0.25, 0.05                  # slow (outer) and fast (inner) periods
    ratio = int(round(H / h))          # 5 fast ticks per slow tick
    Kp, Kv = 1.2, 4.0
    T_end = 10.0

    sys = System()
    ref = sys.add(Constant(r, name="setpoint"))
    # ---- outer (slow) loop: position error -> velocity command -------------
    err_p = sys.add(Sum(signs="+-", name="pos_error"))
    gain_p = sys.add(Gain(Kp, name="Kp_outer"))
    zoh_slow = sys.add(ZeroOrderHolder(period=H, name="slow_hold"))   # added FIRST:
    # ---- inner (fast) loop: velocity error -> acceleration ----------------
    err_v = sys.add(Sum(signs="+-", name="vel_error"))
    gain_v = sys.add(Gain(Kv, name="Kv_inner"))
    zoh_fast = sys.add(ZeroOrderHolder(period=h, name="fast_hold"))   # ... so at
    # coincident ticks the slow clock updates BEFORE the fast one, and the
    # inner loop samples the freshly computed velocity command.
    int_v = sys.add(Integrator(initial_value=0.0, name="velocity"))
    int_p = sys.add(Integrator(initial_value=0.0, name="position"))

    sys.connect(ref, 0, err_p, 0)
    sys.connect(int_p, 0, err_p, 1)
    sys.connect(err_p, 0, gain_p, 0)
    sys.connect(gain_p, 0, zoh_slow, 0)
    sys.connect(zoh_slow, 0, err_v, 0)
    sys.connect(int_v, 0, err_v, 1)
    sys.connect(err_v, 0, gain_v, 0)
    sys.connect(gain_v, 0, zoh_fast, 0)
    sys.connect(zoh_fast, 0, int_v, 0)
    sys.connect(int_v, 0, int_p, 0)

    t, y = Simulator(sys).run(0.0, T_end, dt_max=0.01)
    v_sim_all = y[out_idx(sys, int_v), :]
    p_sim_all = y[out_idx(sys, int_p), :]

    # ---- exact multi-rate replica ------------------------------------------
    n = int(round(T_end / h))
    v_ref = np.zeros(n + 1)
    p_ref = np.zeros(n + 1)
    vc = 0.0
    u_hist = np.zeros(n)
    for k in range(n):
        if k % ratio == 0:                       # coincident tick: outer first
            vc = Kp * (r - p_ref[k])
        u = Kv * (vc - v_ref[k])                 # then the fast inner sampler
        v_ref[k + 1] = v_ref[k] + h * u
        p_ref[k + 1] = p_ref[k] + h * v_ref[k] + 0.5 * h * h * u
        u_hist[k] = u

    tk = h * np.arange(n + 1)
    idx = np.searchsorted(t, tk - 1e-9)
    err_v_max = np.max(np.abs(v_sim_all[idx] - v_ref))
    err_p_max = np.max(np.abs(p_sim_all[idx] - p_ref))
    print(f"max |sim - exact recurrence|: velocity {err_v_max:.3e}, "
          f"position {err_p_max:.3e}")
    assert err_v_max < 1e-6, "velocity deviates from the exact multi-rate recurrence"
    assert err_p_max < 1e-6, "position deviates from the exact multi-rate recurrence"

    # ---- closed-loop convergence (type-1 loop: zero steady-state error) ----
    print(f"final position = {p_sim_all[-1]:.6f} (setpoint {r})")
    assert abs(p_sim_all[-1] - r) < 1e-3

    _plot(t, p_sim_all, v_sim_all, y[out_idx(sys, zoh_slow), :], r)
    print("ex13 OK -- all assertions passed")


def _plot(t, p, v, vc, r):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, p, label="position (plant)")
    plt.plot(t, v, label="velocity (plant)")
    plt.step(t, vc, where="post", color="0.6", lw=1,
             label="velocity command (slow ZOH)")
    plt.axhline(r, color="k", ls="--", lw=1)
    plt.xlabel("t [s]"); plt.legend()
    plt.title("Multi-rate cascade: 0.05 s inner loop, 0.25 s outer loop")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex13_multirate_control.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
