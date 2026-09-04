"""
Example 02 -- Blocks declared from CALLABLES, and events that jump the state
===========================================================================

# THE MODEL
    The same equation-first API as example 01, but with the equations given
    as plain Python callables instead of sympy expressions. Two diagrams:

    A. A proportional loop around a first-order lag:

           x' = -x + u,   y = x,   u = K (r - y),   r = 1

       whose closed-loop response is exactly K/(1+K) (1 - e^{-(1+K)t}).

    B. A bouncing ball -- the canonical event example:

           h' = v,   v' = -g,      with   h = 0   as the guard,
           (h, v) <- (|h|, -e v)   applied when it fires.

# WHY IT MATTERS
    A block does not have to be a class. `DynamicalSystem` and
    `SystemFromCallable` let a model be pasted in as equations, which is how
    textbook and SimuPy-style models are usually written down. `BlockDiagram`
    is a thin facade over `System` + `Simulator` so such a script needs
    almost no edits to run here.

    Diagram A also shows where direct feedthrough comes from: the lag has a
    state, so its output cannot depend on the current input and the loop is
    NOT algebraic. The controller is memoryless, so it is a feedthrough
    block. That is what the compiler uses to order the evaluation.

# HOW IT IS SOLVED
    `event_equation_function` is the zero-crossing guard and
    `update_equation_function` is applied when it fires -- its return value
    replaces the state, which is how the bounce reverses the velocity.

# VERIFICATION
    1. The closed loop matches its analytic response.
    2. The lag has no direct feedthrough; the controller does.
    3. The ball never falls through the floor, and its first bounce lands at
       the analytic time sqrt(2 h0 / g).
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim.symbolic import BlockDiagram, DynamicalSystem, SystemFromCallable

K = 4.0  # proportional gain
GRAV, RESTITUTION, H0 = 9.81, 0.8, 1.0


def build_closed_loop():
    """r -> (+) -> K -> plant -> y, with y fed back."""
    ref = SystemFromCallable(lambda t: np.array([1.0]), 0, 1, name="reference")
    # two inputs: [r, y]; memoryless, so it IS a direct-feedthrough block
    ctrl = SystemFromCallable(
        lambda t, u: np.array([K * (u[0] - u[1])]), 2, 1, name="controller"
    )
    plant = DynamicalSystem(
        state_equation_function=lambda t, x, u: -x + u,
        output_equation_function=lambda t, x: x,
        dim_state=1,
        dim_input=1,
        dim_output=1,
        initial_condition=[0.0],
        name="plant",
    )

    bd = BlockDiagram(ref, ctrl, plant)
    bd.connect(ref, ctrl, outputs=[0], inputs=[0])
    bd.connect(plant, ctrl, outputs=[0], inputs=[1])
    bd.connect(ctrl, plant)
    return bd, ref, ctrl, plant


def build_bouncing_ball():
    return DynamicalSystem(
        state_equation_function=lambda t, x: np.array([x[1], -GRAV]),
        output_equation_function=lambda t, x: x,
        event_equation_function=lambda t, x: x[0],  # guard: the floor
        update_equation_function=lambda t, x: np.array(
            [np.abs(x[0]), -RESTITUTION * x[1]]
        ),
        dim_state=2,
        dim_input=0,
        dim_output=2,
        num_events=1,
        initial_condition=[H0, 0.0],
        name="ball",
    )


def create_system_and_simulate(show_plot=False):
    # ---- A. closed loop ----------------------------------------------------
    bd, ref, ctrl, plant = build_closed_loop()
    res = bd.simulate(5.0)

    y = np.asarray(res[plant]).ravel()
    exact = (K / (1 + K)) * (1.0 - np.exp(-(1 + K) * res.t))
    err = float(np.max(np.abs(y - exact)))
    print(f"closed loop: max |y - analytic| = {err:.2e}")
    assert err < 1e-5, "the closed loop does not match its analytic response"

    # ---- B. feedthrough is decided by whether the block has a state --------
    print(
        f"direct feedthrough -- plant: {plant.has_direct_feedthrough}, "
        f"controller: {ctrl.has_direct_feedthrough}"
    )
    assert plant.has_direct_feedthrough is False
    assert ctrl.has_direct_feedthrough is True

    # ---- C. bouncing ball --------------------------------------------------
    ball = build_bouncing_ball()
    bd_ball = BlockDiagram(ball)
    res_ball = bd_ball.simulate(3.0, dt_max=0.01)

    height = np.asarray(res_ball[ball])[0]
    bounces = [ev[0] for ev in res_ball.events]
    print(f"bounces at t = {', '.join(f'{t:.3f}' for t in bounces[:5])} ... s")
    assert height.min() > -1e-6, "the ball fell through the floor"
    assert len(bounces) >= 3, "expected several bounces"
    assert np.isclose(bounces[0], np.sqrt(2 * H0 / GRAV), atol=1e-3), (
        "the first bounce is at the wrong time"
    )

    _plot(res, plant, exact, res_ball, ball, bounces, show_plot)
    print("-- all assertions passed --")


def _plot(res, plant, exact, res_ball, ball, bounces, show_plot=False):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping the plot")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("Blocks declared from callables: a closed loop and an event")

    ax1.plot(res.t, np.asarray(res[plant]).ravel(), lw=2, label="simulated")
    ax1.plot(res.t, exact, "k--", lw=1, label="analytic")
    ax1.axhline(K / (1 + K), color="0.7", lw=0.8, ls=":")
    ax1.set_xlabel("t [s]")
    ax1.set_ylabel("y")
    ax1.set_title(f"proportional loop, K = {K}")
    ax1.legend(fontsize=8)

    ax2.plot(res_ball.t, np.asarray(res_ball[ball])[0], lw=1.5)
    for t_b in bounces:
        ax2.axvline(t_b, color="r", lw=0.6, alpha=0.5)
    ax2.axhline(0.0, color="0.4", lw=0.8)
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("height [m]")
    ax2.set_title(f"bouncing ball, e = {RESTITUTION} (red = located events)")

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
