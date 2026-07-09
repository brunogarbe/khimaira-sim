"""
Example 01 -- Cruise control: P vs PI speed control of a first-order plant
==========================================================================

# THE MODEL
    A vehicle's speed (or a DC motor's velocity) responds to throttle u as
    a first-order lag:

        plant   G(s) = K / (tau s + 1)          (K = 2, tau = 0.5)

    A feedback loop compares the speed y to the set-point r and applies

        P  controller:  u = Kp e                (e = r - y)
        PI controller:  u = Kp e + Ki int(e)

# WHY IT MATTERS
    This is the canonical illustration of the single most important fact
    of classical control: PROPORTIONAL control of a type-0 plant leaves a
    steady-state error (the loop needs a nonzero e to hold a nonzero u),
    while adding an INTEGRATOR drives the error to exactly zero, because
    the integral keeps ratcheting u until e = 0. The price is a slower,
    second-order (possibly oscillatory) transient.

# HOW IT IS SOLVED
    Two Systems are wired from library blocks: Constant (set-point),
    Sum('+-') (error), Gain or PIDController, TransferFunction (plant),
    with the plant output fed back to the Sum. The loop contains the
    plant's state, which has no direct feedthrough, so this is NOT an
    algebraic loop -- compile() orders the blocks and solve_ivp runs.

# VERIFICATION (analytic)
    P : closed loop is again first order --
            y(t) = r Kcl (1 - e^(-t/tau_cl)),
            Kcl = Kp K / (1 + Kp K),  tau_cl = tau / (1 + Kp K)
        steady-state error  e_ss = r / (1 + Kp K)  (nonzero!)
    PI: closed loop T(s) = K(Kp s + Ki) / (tau s^2 + (1+K Kp)s + K Ki);
        y(t) is evaluated in closed form by partial fractions over the
        exact pole locations; e_ss = 0 by the final-value theorem.
"""

import argparse
from pathlib import Path
import numpy as np

from khimsim import (System, Simulator, Constant, Sum, Gain,
                     TransferFunction, PIDController)
from khimsim.auxiliar import check_signal_similarity

# Simulation Parameters
K, TAU = 2.0, 0.5             # plant gain and time constant
R = 1.0                       # speed set-point


def build_loop(controller):
        # Define the blocks
        ref = Constant(R, name="setpoint")
        err = Sum(signs="+-", name="error")
        plant = TransferFunction(num=[K], den=[TAU, 1.0], name="plant")

        # Create the system
        sys = System()
        sys.add(ref)
        sys.add(err)
        sys.add(controller)
        sys.add(plant)

        # Connect the blocks (plant output fed back to the error junction)
        sys.connect(ref, 0, err, 0)
        sys.connect(plant, 0, err, 1)
        sys.connect(err, 0, controller, 0)
        sys.connect(controller, 0, plant, 0)
        return sys, plant


def create_system_and_simulate(show_plot=False):
        # ---------------- P control -------------------------------------------
        Kp = 4.0
        sys_p, plant_p = build_loop(Gain(Kp, name="P"))
        result_p = Simulator(sys_p).run(t_start=0.0, t_final=3.0, dt_max=0.005)
        t = result_p.t
        y_p = result_p[plant_p]

        # Assert: the whole first-order closed-loop trajectory
        Kcl = Kp * K / (1.0 + Kp * K)
        tau_cl = TAU / (1.0 + Kp * K)
        y_exact = R * Kcl * (1.0 - np.exp(-t / tau_cl))
        assert check_signal_similarity(t, y_p, t, y_exact), \
                "P-control response deviates from the analytic closed loop."

        # Assert: the analytic steady-state offset
        e_ss_theory = R / (1.0 + Kp * K)
        e_ss_sim = R - y_p[-1]
        print(f"P : steady-state error = {e_ss_sim:.6f} "
              f"(theory {e_ss_theory:.6f})")
        assert abs(e_ss_sim - e_ss_theory) < 1e-4, \
                "P control must leave the 1/(1+KpK) offset"

        # ---------------- PI control ------------------------------------------
        Kp2, Ki2 = 1.5, 1.0
        sys_pi, plant_pi = build_loop(
                PIDController(Kp=Kp2, Ki=Ki2, Kd=0.0, name="PI"))
        # slowest closed-loop pole is ~ -0.54, so run long enough (>10 time
        # constants) for the steady-state assertion to be meaningful
        result_pi = Simulator(sys_pi).run(t_start=0.0, t_final=20.0,
                                          dt_max=0.005)
        t2 = result_pi.t
        y_pi = result_pi[plant_pi]

        # Assert: exact step response by partial fractions,
        # Y(s) = R N(s) / (s D(s)), N = K(Kp2 s + Ki2),
        # D = tau s^2 + (1 + K Kp2) s + K Ki2
        a2, a1, a0 = TAU, 1.0 + K * Kp2, K * Ki2
        poles = np.roots([a2, a1, a0])
        assert abs(poles[0] - poles[1]) > 1e-9, "example assumes distinct poles"

        y_exact2 = np.full_like(t2, R * K * Ki2 / a0)    # residue at s=0 -> R
        for p in poles:
                res = K * (Kp2 * p + Ki2) / (p * (2 * a2 * p + a1))
                y_exact2 = y_exact2 + np.real(R * res * np.exp(p * t2))

        assert check_signal_similarity(t2, y_pi, t2, y_exact2), \
                "PI-control response deviates from the analytic closed loop."

        # Assert: zero steady-state error (final-value theorem)
        e_ss_pi = abs(R - y_pi[-1])
        print(f"PI: steady-state error = {e_ss_pi:.2e} (theory 0)")
        assert e_ss_pi < 1e-4, "PI control must remove the steady-state error"

        _plot(t, y_p, t2, y_pi, e_ss_theory, show_plot)
        print("-- all assertions passed --")


def _plot(t, y_p, t2, y_pi, e_ss, show_plot=False):
        try:
                import matplotlib
                if not show_plot:
                        matplotlib.use("Agg")
                import matplotlib.pyplot as plt

        except ImportError:
                return

        plt.figure()
        plt.plot(t, y_p, label="P control")
        plt.plot(t2, y_pi, label="PI control")
        plt.axhline(R, color="k", ls="--", lw=1, label="set-point")
        plt.axhline(R - e_ss, color="r", ls=":", lw=1,
                    label="P steady state (offset)")
        plt.xlabel("t [s]"); plt.ylabel("speed"); plt.legend()
        plt.title("Cruise control: P leaves an offset, PI does not")

        if show_plot:
                plt.show()
        else:
                source_file = Path(__file__).resolve()
                image_file = source_file.with_suffix(".png")
                plt.savefig(image_file, dpi=110)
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
