"""
Example 01 -- A pendulum written as SYMPY EQUATIONS, not as a Block subclass
===========================================================================

# THE MODEL
    A damped pendulum with a torque input, stated once as sympy expressions:

        theta' = omega
        omega' = -(g/L) sin(theta) - b omega + tau / (m L^2)
        y      = theta

    `SymbolicDynamicalSystem` substitutes the constants, checks that every
    remaining symbol is a declared state or input, differentiates the state
    equation, and lambdifies everything into numeric callables. What comes
    out is an ordinary khimsim Block.

# WHY IT MATTERS
    Two things are cheap once the equations are symbolic and expensive once
    they are hand-coded Python:

    1. There is one source of truth. The derivative you integrate and the
       Jacobian you linearize with cannot drift apart, because both are
       generated from the same expression.
    2. The Jacobian is DIFFERENTIATED, not estimated. A finite-difference
       linearization costs 2n extra model evaluations and carries a step-size
       error; d/dx of -(g/L) sin(theta) is -(g/L) cos(theta), exactly.

# HOW IT IS SOLVED
    SymbolicDynamicalSystem(state=..., input_=..., state_equation=...,
    output_equation=..., constants_values=...) builds the block; the engine
    then integrates it like any other. `linearize()` evaluates the symbolic
    Jacobians at an operating point and returns (A, B).

# VERIFICATION
    1. The symbolic block and a hand-written numeric twin produce bitwise
       comparable trajectories.
    2. The symbolic Jacobian at the origin equals the analytic
       A = [[0, 1], [-g/L, -b]], B = [[0], [1/(m L^2)]].
    3. Under a SMALL step torque the linearized model tracks the nonlinear
       one; under a LARGE one it does not -- which is the whole reason to
       keep the nonlinear equations around.
"""

import argparse
from pathlib import Path

import numpy as np
import sympy
from sympy.physics.mechanics import dynamicsymbols

from khimsim import Block, System, Simulator, Step
from khimsim.auxiliar import check_signal_similarity
from khimsim.symbolic import LTISystem, SymbolicDynamicalSystem

G, L, M, B = 9.81, 1.0, 1.0, 0.3  # gravity, length, mass, viscous damping
TAU_SMALL, TAU_LARGE = 0.05, 5.0  # step torques [N m]


class NumericPendulum(Block):
    """The same pendulum, hand-coded -- the reference for assertion 1."""

    def __init__(self, x0):
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            num_states=2,
            name="numeric_pendulum",
            states=[("theta", "rad"), ("omega", "rad/s")],
        )
        self.x0 = np.asarray(x0, dtype=float)

    def derivative(self, t, x, u):
        return np.array([x[1], -(G / L) * np.sin(x[0]) - B * x[1] + u[0] / (M * L**2)])

    def output(self, t, x):
        return np.array([x[0]])


def build_symbolic_pendulum(x0=(0.0, 0.0), name="symbolic_pendulum"):
    """The pendulum as equations. This is the whole model definition."""
    theta, omega, tau = dynamicsymbols("theta omega tau")
    g, ell, m, b = sympy.symbols("g ell m b")

    return SymbolicDynamicalSystem(
        state=[theta, omega],
        input_=[tau],
        state_equation=[
            omega,
            -(g / ell) * sympy.sin(theta) - b * omega + tau / (m * ell**2),
        ],
        output_equation=[theta],
        constants_values={g: G, ell: L, m: M, b: B},
        initial_condition=x0,
        name=name,
    )


def _run_with_torque(plant, torque, t_final=6.0):
    """Drive `plant` with a step torque and return the SimulationResult."""
    sys = System()
    src = Step(step_time=0.0, initial_value=0.0, step_value=torque, name="torque")
    sys.add(src)
    sys.add(plant)
    sys.connect(src, 0, plant, 0)
    return Simulator(sys).run(t_start=0.0, t_final=t_final, dt_max=0.005)


def create_system_and_simulate(show_plot=False):
    # ---- 1. the symbolic block matches a hand-written twin -----------------
    x0 = (0.4, 0.0)
    sym = build_symbolic_pendulum(x0)
    num = NumericPendulum(x0)

    res_sym = _run_with_torque(sym, TAU_SMALL)
    res_num = _run_with_torque(num, TAU_SMALL)

    err = np.max(np.abs(np.asarray(res_sym[sym]) - np.asarray(res_num[num])))
    print(f"symbolic vs hand-written twin: max |dtheta| = {err:.2e} rad")
    assert err < 1e-9, "lambdified equations disagree with the hand-coded ones"

    # ---- 2. the Jacobians are exact, not estimated -------------------------
    A, Bm = build_symbolic_pendulum().linearize()  # about theta = omega = 0
    A_exact = np.array([[0.0, 1.0], [-G / L, -B]])
    B_exact = np.array([[0.0], [1.0 / (M * L**2)]])
    print(f"A =\n{A}\nB =\n{Bm}")
    assert np.allclose(A, A_exact), "state Jacobian is wrong"
    assert np.allclose(Bm, B_exact), "input Jacobian is wrong"

    # off the origin it must follow -(g/L) cos(theta)
    A_60, _ = build_symbolic_pendulum().linearize(x_op=[np.pi / 3, 0.0])
    assert np.isclose(A_60[1, 0], -(G / L) * np.cos(np.pi / 3))

    # ---- 3. linear model: good for small angles, wrong for large ones ------
    small = _compare_linear_and_nonlinear(A, Bm, TAU_SMALL)
    large = _compare_linear_and_nonlinear(A, Bm, TAU_LARGE)

    print(
        f"tau = {TAU_SMALL:>4} N m -> max |theta_lin - theta_nl| = {small[2]:.2e} rad"
    )
    print(
        f"tau = {TAU_LARGE:>4} N m -> max |theta_lin - theta_nl| = {large[2]:.2e} rad"
    )
    assert check_signal_similarity(
        small[0].t, small[1][0], small[0].t, small[1][1], atol=1e-3
    ), "the linearization should be accurate for a small torque"
    assert large[2] > 0.1, "a large torque should expose the linearization error"

    _plot(res_sym, sym, res_num, num, small, large, show_plot)
    print("-- all assertions passed --")


def _compare_linear_and_nonlinear(A, Bm, torque):
    """Run both models under the same step torque; return (res, (nl, lin), err)."""
    nonlinear = build_symbolic_pendulum(name=f"nl_{torque}")
    linear = LTISystem(A, Bm, [[1.0, 0.0]], name=f"lin_{torque}")

    sys = System()
    src = Step(step_time=0.0, initial_value=0.0, step_value=torque)
    sys.add(src)
    sys.add(nonlinear)
    sys.add(linear)
    sys.connect(src, 0, nonlinear, 0)
    sys.connect(src, 0, linear, 0)
    res = Simulator(sys).run(t_start=0.0, t_final=6.0, dt_max=0.005)

    nl = np.asarray(res[nonlinear]).ravel()
    lin = np.asarray(res[linear]).ravel()
    return res, (nl, lin), float(np.max(np.abs(nl - lin)))


def _plot(res_sym, sym, res_num, num, small, large, show_plot=False):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping the plot")
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.suptitle("Symbolic pendulum: sympy equations compiled into a khimsim block")

    ax1.plot(res_sym.t, np.asarray(res_sym[sym]).ravel(), lw=2, label="symbolic")
    ax1.plot(
        res_num.t, np.asarray(res_num[num]).ravel(), "k--", lw=1, label="hand-written"
    )
    ax1.set_xlabel("t [s]")
    ax1.set_ylabel("theta [rad]")
    ax1.set_title("1. same equations, two spellings")
    ax1.legend(fontsize=8)

    for ax, (res, (nl, lin), err), tau, title in (
        (ax2, small, TAU_SMALL, "2. small torque: linearization holds"),
        (ax3, large, TAU_LARGE, "3. large torque: linearization fails"),
    ):
        ax.plot(res.t, nl, lw=2, label="nonlinear (symbolic)")
        ax.plot(res.t, lin, "r--", lw=1.2, label="linear (symbolic Jacobian)")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("theta [rad]")
        ax.set_title(f"{title}\ntau = {tau} N m, max error {err:.2e} rad", fontsize=9)
        ax.legend(fontsize=8)

    fig.tight_layout()
    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
