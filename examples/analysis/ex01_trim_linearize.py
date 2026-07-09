"""
Example -- trim(), steady_state() and linearize(): from a nonlinear
diagram to a control-design model
=====================================================================

# THE MODEL
    A damped pendulum with a torque input,

        d(theta)/dt = omega
        d(omega)/dt = -(g/L) sin(theta) - c omega + u

    a NONLINEAR plant: its behaviour depends on where you operate it.
    Classical control design needs three things this example computes
    directly from the wired block diagram:

    1. steady_state(): where does the unforced system settle?
    2. trim():         what constant torque u* holds theta = 60 degrees?
                       (the free input is injected by overriding the
                       torque block's output port -- no rewiring)
    3. linearize():    the (A, B, C, D) model valid AROUND that point.

# WHY IT MATTERS
    Every gain schedule, every LQR design, every Bode plot starts from an
    operating point and a linear model about it. Deriving them by hand
    means differentiating the whole diagram; trim/linearize compute them
    numerically from the same System object you simulate -- and the
    linearization is only trustworthy if it PREDICTS the nonlinear
    response, which is exactly what this example verifies.

# HOW IT IS SOLVED
    trim() solves the stacked residual [dx/dt; y - target] as a least-
    squares problem (exact at machine precision when a trim exists, and
    it RAISES if the target is unreachable). linearize() takes scaled
    central differences of derivative() and output() around (x*, u*).

# VERIFICATION (analytic + predictive)
    * u* must equal (g/L) sin(theta*) exactly; the unforced equilibrium
      is theta = 0.
    * (A, B) must match the hand-derived Jacobian
          A = [[0, 1], [-(g/L) cos(theta*), -c]],  B = [[0], [1]]
    * the linearized model, simulated as a khimsim StateSpace block and
      driven by a small torque step, must predict the NONLINEAR
      pendulum's response about the trim point.
"""
import argparse
from pathlib import Path
import numpy as np
from khimsim import (Block, System, Simulator, Constant, Step, StateSpace,
                     trim, steady_state, linearize)
from khimsim.auxiliar import check_signal_similarity

G_L = 9.81 / 0.5          # g/L for a 0.5 m pendulum
C_DAMP = 0.4


class Pendulum(Block):
    def __init__(self, x0=(0.0, 0.0)):
        super().__init__(num_inputs=1, num_outputs=2, num_states=2,
                         name="pend",
                         inputs=[("torque", "N*m")],
                         outputs=[("theta", "rad"), ("omega", "rad/s")])
        self.x0 = np.array(x0, dtype=float)

    def derivative(self, t, x, u):
        return np.array([x[1],
                         -G_L * np.sin(x[0]) - C_DAMP * x[1] + u[0]])

    def output(self, t, x):
        return x


def create_system_and_simulate(show_plot=False):
    theta_star = np.pi / 3                     # operate at 60 degrees
    u_exact = G_L * np.sin(theta_star)

    sys = System()
    torque = sys.add(Constant(0.0, name="torque"))
    pend = sys.add(Pendulum())
    sys.connect(torque, 0, pend, 0)

    # ---- 1. unforced equilibrium --------------------------------------------
    x_eq = steady_state(sys, x_guess=np.array([0.3, 0.1]))
    print(f"unforced equilibrium: theta = {x_eq[0]:.2e}, omega = {x_eq[1]:.2e}")
    assert np.max(np.abs(x_eq)) < 1e-8         # hangs straight down

    # ---- 2. trim at 60 degrees ----------------------------------------------
    x_trim, u_trim = trim(sys, x_guess=np.array([0.5, 0.0]),
                          inputs=[(torque, 0)], u_guess=np.array([5.0]),
                          y_targets=[(pend, 0, theta_star)])
    print(f"trim: theta = {np.degrees(x_trim[0]):.6f} deg, "
          f"u* = {u_trim[0]:.9f} (analytic {u_exact:.9f})")
    assert abs(x_trim[0] - theta_star) < 1e-9
    assert abs(x_trim[1]) < 1e-9
    assert abs(u_trim[0] - u_exact) < 1e-8

    # ---- 3. linearize about the trim ----------------------------------------
    A, B, C, D = linearize(sys, x0=x_trim, inputs=[(torque, 0)],
                           u0=u_trim, outputs=[(pend, 0), (pend, 1)])
    A_exact = np.array([[0.0, 1.0], [-G_L * np.cos(theta_star), -C_DAMP]])
    print(f"A =\n{A}")
    assert np.max(np.abs(A - A_exact)) < 1e-6
    assert np.max(np.abs(B - [[0.0], [1.0]])) < 1e-6
    assert np.max(np.abs(C - np.eye(2))) < 1e-6

    # local dynamics: damped oscillation about 60 deg at wd rad/s
    eigs = np.linalg.eigvals(A)
    wd = abs(eigs[0].imag)
    print(f"local poles: {eigs[0]:.4f}, {eigs[1]:.4f}  (wd = {wd:.4f})")
    assert np.all(eigs.real < 0), "the trim point must be locally stable"

    # ---- 4. does the linear model PREDICT the nonlinear plant? --------------
    # the step must stay in the LINEAR regime: the prediction error grows
    # with the excursion (curvature ratio tan(theta*) ~ 1.7 at 60 deg)
    du = 0.05                                   # small torque step at t = 1

    sys_nl = System()
    step_nl = sys_nl.add(Step(step_time=1.0, initial_value=u_trim[0],
                              step_value=u_trim[0] + du, name="step"))
    pend_nl = sys_nl.add(Pendulum(x0=x_trim))   # start AT the trim point
    sys_nl.connect(step_nl, 0, pend_nl, 0)
    res_nl = Simulator(sys_nl).run(0.0, 10.0, dt_max=0.01)

    sys_li = System()
    step_li = sys_li.add(Step(step_time=1.0, initial_value=0.0,
                              step_value=du, name="dstep"))
    lin = sys_li.add(StateSpace(A, B, np.eye(2), np.zeros((2, 1)),
                                name="lin"))
    sys_li.connect(step_li, 0, lin, 0)
    res_li = Simulator(sys_li).run(0.0, 10.0, dt_max=0.01)

    theta_nl = res_nl[pend_nl][0]
    theta_pred = theta_star + np.interp(res_nl.t, res_li.t, res_li[lin][0])
    dev = np.max(np.abs(theta_nl - theta_star))          # actual excursion

    assert check_signal_similarity(res_nl.t, theta_nl, res_nl.t, theta_pred, atol=0.05 * dev), \
            "linearization must predict the local response"

    _plot(res_nl.t, theta_nl, theta_pred, theta_star, show_plot)
    print("-- all assertions passed --")


def _plot(t, theta_nl, theta_pred, theta_star, show_plot=False):
    try:
        import matplotlib
        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(t, np.degrees(theta_nl), label="nonlinear pendulum")
    plt.plot(t, np.degrees(theta_pred), "k--", lw=1,
             label="trim + linearized prediction")
    plt.axhline(np.degrees(theta_star), color="r", ls=":", lw=1,
                label="trim point (60 deg)")
    plt.xlabel("t [s]"); plt.ylabel("theta [deg]"); plt.legend()
    plt.title("trim() + linearize(): the linear model predicts the plant")
    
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
