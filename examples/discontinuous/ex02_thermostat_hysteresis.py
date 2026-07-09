"""
Example 15 -- Room thermostat with hysteresis (bang-bang control)
=================================================================

# THE MODEL
    A room exchanging heat with the environment, plus an on/off heater
    switched by a thermostat with a hysteresis band:

        dT/dt = a (T_amb - T) + q(t),      a = 1/tau

        q = P     while heating (relay ON)
        q = 0     while cooling (relay OFF)

        relay: ON  when T falls below  T_set - delta
               OFF when T rises above  T_set + delta

# WHY IT MATTERS
    Bang-bang control with hysteresis runs most of the world's HVAC,
    refrigerators and water heaters: it needs no tuning, only a deadband.
    The deadband is not optional -- with delta = 0 the relay would chatter
    infinitely fast at the setpoint (a Zeno/sliding mode), which is
    exactly why the Relay block carries hysteresis and why its switching
    events are mode-gated. The closed loop never settles: it converges to
    a LIMIT CYCLE whose period is a design quantity (compressor wear,
    energy use) and is fully computable by hand for a first-order room.

# HOW IT IS SOLVED
    The room is wired from library blocks (Sum, Gain, Constant,
    Integrator); the thermostat is the Relay block, whose zero-crossing
    events make solve_ivp stop EXACTLY at each threshold crossing, where
    its internal on/off state flips.

# VERIFICATION (analytic)
    Exponential segments between the thresholds T_lo = T_set - delta and
    T_hi = T_set + delta, with T_on_inf = T_amb + P/a:

        first rise from T_amb:  T(t) = T_on_inf - (T_on_inf - T_amb) e^(-a t)
        heating time: t_r = tau ln[(T_on_inf - T_lo)/(T_on_inf - T_hi)]
        cooling time: t_f = tau ln[(T_hi - T_amb)/(T_lo - T_amb)]
        limit-cycle period = t_r + t_f

    The pre-switch trajectory, every switching instant in the event log,
    the temperatures AT the switches, and the cycle period are asserted.
"""
import argparse
from pathlib import Path
import numpy as np
from khimsim import (System, Simulator, Constant, Sum, Gain, Integrator, Relay)
from khimsim.auxiliar import check_signal_similarity


def create_system_and_simulate(show_plot=False):
    T_amb, T_set, delta = 15.0, 20.0, 0.5
    a, P = 0.1, 1.0                       # tau = 10 s, heater power in K/s
    tau = 1.0 / a
    T_on_inf = T_amb + P / a              # = 25 C
    T_lo, T_hi = T_set - delta, T_set + delta

    sys = System()
    room = sys.add(Integrator(initial_value=T_amb, name="room_T"))
    err = sys.add(Sum(signs="+-", name="T_error"))
    setp = sys.add(Constant(T_set, name="setpoint"))
    relay = sys.add(Relay(switch_on=delta, switch_off=-delta,
                          on_output=P, off_output=0.0,
                          initial_state=True, name="thermostat"))
    # dT/dt = q + a*T_amb - a*T
    dyn = sys.add(Sum(signs="++-", name="heat_balance"))
    amb = sys.add(Constant(a * T_amb, name="ambient_leak"))
    cool = sys.add(Gain(a, name="loss_coeff"))

    sys.connect(setp, 0, err, 0)
    sys.connect(room, 0, err, 1)
    sys.connect(err, 0, relay, 0)         # relay input: e = T_set - T
    sys.connect(relay, 0, dyn, 0)
    sys.connect(amb, 0, dyn, 1)
    sys.connect(room, 0, cool, 0)
    sys.connect(cool, 0, dyn, 2)
    sys.connect(dyn, 0, room, 0)

    sim = Simulator(sys)
    res = sim.run(0.0, 25.0, dt_max=0.02)
    t = res.t
    T = res[room]

    # ---- 1. exact exponential rise up to the first switch-off --------------
    t_first_off = tau * np.log((T_on_inf - T_amb) / (T_on_inf - T_hi))
    pre = t < t_first_off - 1e-9
    T_exact = T_on_inf - (T_on_inf - T_amb) * np.exp(-a * t[pre])
    
    assert check_signal_similarity(t[pre], T[pre], t[pre], T_exact, atol=1e-6), \
            "first heating segment output deviates from exact exponential rise"

    # ---- 2. switching instants and temperatures ----------------------------
    t_events = [te for te, name, h in res.events]
    assert len(t_events) >= 5, "expected several relay switchings in 25 s"
    print(f"first switch-off at t = {t_events[0]:.5f} (analytic {t_first_off:.5f})")
    assert abs(t_events[0] - t_first_off) < 1e-5

    # temperature at every switch must sit exactly on a threshold
    for te in t_events:
        i = np.where(np.abs(t - te) < 1e-12)[0][-1]
        on_thresh = min(abs(T[i] - T_hi), abs(T[i] - T_lo))
        assert on_thresh < 1e-6, f"switched at T={T[i]:.6f}, not at a threshold"

    # ---- 3. limit-cycle period ---------------------------------------------
    t_r = tau * np.log((T_on_inf - T_lo) / (T_on_inf - T_hi))
    t_f = tau * np.log((T_hi - T_amb) / (T_lo - T_amb))
    period_theory = t_r + t_f
    periods = np.diff(t_events)[::1]
    # events alternate off/on; consecutive same-type events are 2 apart
    cycle_meas = np.array(t_events[2:]) - np.array(t_events[:-2])
    print(f"limit-cycle period = {np.mean(cycle_meas):.5f} "
          f"(analytic {period_theory:.5f})")
    assert np.max(np.abs(cycle_meas - period_theory)) < 1e-4

    # ---- 4. temperature confined to the hysteresis band after transient ----
    late = t > t_first_off
    assert np.max(T[late]) < T_hi + 1e-6
    assert np.min(T[late]) > T_lo - 1e-6

    _plot(t, T, res[relay], T_lo, T_hi, show_plot)
    print("-- all assertions passed --")


def _plot(t, T, q, T_lo, T_hi, show_plot=False):
    try:
        import matplotlib
        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 5),
                                   height_ratios=[3, 1])
    ax1.plot(t, T, label="room temperature")
    ax1.axhline(T_lo, color="r", ls=":", lw=1)
    ax1.axhline(T_hi, color="r", ls=":", lw=1, label="hysteresis band")
    ax1.set_ylabel("T [C]"); ax1.legend()
    ax1.set_title("Thermostat with hysteresis (bang-bang limit cycle)")
    ax2.step(t, q, where="post")
    ax2.set_ylabel("heater"); ax2.set_xlabel("t [s]")
    
    if show_plot:
        plt.show()
    else:
        source_file = Path(__file__).resolve()
        image_file = source_file.with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    # Initialize the parser
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")

    # Enable the gui plot (default is to save plot in a png file)
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")

    # Parse command line inputs
    args = parser.parse_args()

    # Simulate the system
    create_system_and_simulate(show_plot=args.show)
