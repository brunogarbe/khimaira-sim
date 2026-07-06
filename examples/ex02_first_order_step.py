"""
Example 02 -- First-order step response (RC circuit / thermal lag)
==================================================================

THE MODEL
    The canonical first-order lag

        tau * dy/dt + y = u,        G(s) = 1 / (tau s + 1)

    driven by a unit step applied at t0. Physically this is an RC circuit
    (tau = R*C, u = source voltage, y = capacitor voltage) or a thermal
    lag (tau = thermal capacitance / conductance).

WHY IT MATTERS
    The first-order lag is the most common building block in process
    control: its step response defines the two numbers everyone quotes
    about a plant, the time constant (63.2% rise at t0 + tau) and the DC
    gain. It is also the first test of how a simulator treats an input
    DISCONTINUITY: the Step block schedules its jump time on a one-shot
    clock, so the integration is split exactly at t0 rather than letting
    the adaptive solver blur the corner.

HOW IT IS SOLVED
    G(s) is realized as a state-space block (TransferFunction wraps
    scipy.signal.tf2ss). The Step block's internal ListClock forces a
    Region boundary at t0, so solve_ivp integrates [0, t0] (where nothing
    happens) and [t0, T] (the exponential rise) as two clean smooth
    segments.

VERIFICATION (analytic)
        y(t) = 0                                for t <  t0
        y(t) = V (1 - exp(-(t - t0)/tau))       for t >= t0
"""
import os
import numpy as np
from khimsim import System, Simulator, Step, TransferFunction


def out_idx(sys, blk, port=0):
    return sys.blocks_spec[blk].output_index[port]


def main():
    tau, V, t0 = 0.5, 1.0, 0.5

    sys = System()
    step = sys.add(Step(step_time=t0, initial_value=0.0, final_value=V, name="step"))
    plant = sys.add(TransferFunction(num=[1.0], den=[tau, 1.0], name="lag"))
    sys.connect(step, 0, plant, 0)

    sim = Simulator(sys)
    t, y = sim.run(t_start=0.0, t_final=4.0, dt_max=0.01)

    y_sim = y[out_idx(sys, plant), :]
    y_exact = np.where(t >= t0, V * (1.0 - np.exp(-(t - t0) / tau)), 0.0)

    err = np.max(np.abs(y_sim - y_exact))
    print(f"max |simulated - analytic| = {err:.3e}")
    assert err < 1e-6, f"first-order step response wrong: {err:.3e}"

    # the step instant itself must be hit exactly (clock-scheduled region split)
    assert np.any(np.abs(t - t0) < 1e-9), "solver did not stop exactly at the step time"

    # 63.2% rule: at t0 + tau the response reached 1 - 1/e of the final value
    idx = np.argmin(np.abs(t - (t0 + tau)))
    assert abs(y_sim[idx] - V * (1 - np.exp(-1))) < 1e-3

    _plot(t, y[out_idx(sys, step), :], y_sim, y_exact, t0, tau, V)
    print("ex02 OK -- all assertions passed")


def _plot(t, u, y_sim, y_exact, t0, tau, V):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, u, label="step input")
    plt.plot(t, y_sim, label="RC response")
    plt.plot(t, y_exact, "k--", lw=1, label="analytic")
    plt.axvline(t0 + tau, color="r", ls=":", lw=1, label="t0 + tau (63.2%)")
    plt.axhline(V * (1 - np.exp(-1)), color="r", ls=":", lw=1)
    plt.xlabel("t [s]"); plt.legend(); plt.title("First-order step response")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex02_first_order_step.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
