"""
Example 03 -- Damped harmonic oscillator (spring-mass-damper)
=============================================================

THE MODEL
    m x'' + c x' + k x = 0, written in the standard normalized form

        x'' + 2 zeta wn x' + wn^2 x = 0

    with natural frequency wn = sqrt(k/m) and damping ratio
    zeta = c / (2 sqrt(k m)). Here it is expressed as a linear state-space
    block with state [position, velocity]:

        d/dt [x, v] = [[0, 1], [-wn^2, -2 zeta wn]] [x, v]

WHY IT MATTERS
    The second-order oscillator is THE reference dynamic system: every
    vibration mode, RLC circuit, servo loop and building sway reduces to
    it locally. Overshoot, ringing frequency and settling time of almost
    any system are quoted in terms of its (wn, zeta) pair. If a simulator
    gets this wrong, nothing downstream can be trusted.

HOW IT IS SOLVED
    A single StateSpace block carries both states; its (unconnected) input
    reads as zero, so this is a free response from x(0) = x0, v(0) = 0.
    solve_ivp integrates the smooth linear ODE; no events, no clocks.

VERIFICATION (analytic, underdamped 0 < zeta < 1)
    With wd = wn sqrt(1 - zeta^2) and initial conditions (x0, 0):

        x(t) = x0 e^(-zeta wn t) [cos(wd t) + (zeta wn / wd) sin(wd t)]
        v(t) = -x0 (wn^2 / wd) e^(-zeta wn t) sin(wd t)
"""
import os
import numpy as np
from khimsim import System, Simulator, StateSpace


def out_idx(sys, blk, port=0):
    return sys.blocks_spec[blk].output_index[port]


def main():
    wn, zeta, x0 = 2.0, 0.1, 1.0

    A = [[0.0, 1.0], [-wn**2, -2.0 * zeta * wn]]
    B = [[0.0], [0.0]]                     # no forcing (input port reads 0)
    C = [[1.0, 0.0], [0.0, 1.0]]
    D = [[0.0], [0.0]]

    sys = System()
    osc = sys.add(StateSpace(A, B, C, D, x0=[x0, 0.0], name="oscillator"))

    sim = Simulator(sys)
    t, y = sim.run(t_start=0.0, t_final=15.0, dt_max=0.01)

    pos = y[out_idx(sys, osc, 0), :]
    vel = y[out_idx(sys, osc, 1), :]

    wd = wn * np.sqrt(1.0 - zeta**2)
    env = x0 * np.exp(-zeta * wn * t)
    pos_exact = env * (np.cos(wd * t) + (zeta * wn / wd) * np.sin(wd * t))
    vel_exact = -x0 * (wn**2 / wd) * np.exp(-zeta * wn * t) * np.sin(wd * t)

    err_p = np.max(np.abs(pos - pos_exact))
    err_v = np.max(np.abs(vel - vel_exact))
    print(f"max position error = {err_p:.3e}, max velocity error = {err_v:.3e}")
    assert err_p < 1e-6, f"position deviates from analytic solution: {err_p:.3e}"
    assert err_v < 1e-6, f"velocity deviates from analytic solution: {err_v:.3e}"

    # logarithmic decrement between successive positive peaks:
    # ln(x_k / x_{k+1}) = 2 pi zeta / sqrt(1 - zeta^2)
    delta_theory = 2 * np.pi * zeta / np.sqrt(1 - zeta**2)
    period = 2 * np.pi / wd
    i1 = np.argmin(np.abs(t - period))       # peak near t = T (x ~ envelope)
    i2 = np.argmin(np.abs(t - 2 * period))
    delta_meas = np.log(pos[i1] / pos[i2])
    assert abs(delta_meas - delta_theory) < 1e-3

    _plot(t, pos, pos_exact, env)
    print("ex03 OK -- all assertions passed")


def _plot(t, pos, pos_exact, env):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, pos, label="simulated position")
    plt.plot(t, pos_exact, "k--", lw=1, label="analytic")
    plt.plot(t, env, "r:", lw=1, label="decay envelope")
    plt.plot(t, -env, "r:", lw=1)
    plt.xlabel("t [s]"); plt.legend(); plt.title("Damped harmonic oscillator")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex03_harmonic_oscillator.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
