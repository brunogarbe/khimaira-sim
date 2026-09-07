"""
Example -- designing an MPC against a khimsim plant, and finding its limit
==========================================================================

# THE MODEL
    The damped pendulum from `examples/analysis/ex01`, driven to 60
    degrees by a torque that must stay inside +-20 N m while the angular
    rate stays inside +-1.6 rad/s.

    The controller is not written here. `trim()` finds the operating
    point, `linearize()` produces the model about it, and that model is
    handed to `do-mpc`, which builds the optimiser. khimsim then
    simulates the NONLINEAR plant under it, sampled and held at 20 Hz.

# WHY IT MATTERS
    This is the loop the library exists to close: a nonlinear plant
    written once, linearized on demand, a controller synthesised from
    that linear model by whatever tool is best at it, and the result
    tested against the plant rather than against the model it came from.

    The last step is the one that is usually skipped, and it is the one
    that matters. An MPC enforces its constraints on ITS model. Testing
    it on the plant is how you find out what that is worth.

# HOW IT IS SOLVED
    LQR is the control, in the experimental sense: `analysis.lqr` with
    the same Q and R, its torque simply clipped at the limit. The
    terminal cost given to the MPC is that LQR's own Riccati solution, so
    with no constraint active the two are solving the same problem and
    have to agree. That is the first check -- if they disagreed there,
    the MPC would be misconfigured and nothing after it would mean
    anything.

    Then the starting angle is swept. The further the plant starts from
    where the model was linearized, the worse that model is, and the
    sweep turns "MPC respects constraints" into a statement with a range
    attached.

# VERIFICATION
    * with the constraint inactive, MPC and LQR agree to a few percent --
      same problem, same answer
    * where the constraint binds, LQR exceeds the rate limit and MPC does
      not: the demonstration the whole example exists for
    * far from the linearization point MPC exceeds it too, and by more
      the further out it starts, because the constraint is enforced on a
      model that is no longer the plant
    * the TORQUE limit is never exceeded at any excursion, because that
      one is a bound on the optimiser's own decision variable rather than
      a prediction about the plant
"""

import argparse
import warnings
from pathlib import Path

import numpy as np

from khimsim import Block, Constant, PeriodicClock, Simulator, System
from khimsim.analysis import linearize, lqr, trim

G_L, C_DAMP = 9.81 / 0.5, 0.4
TARGET = np.pi / 3
TORQUE_LIMIT = 20.0
RATE_LIMIT = 1.6

SAMPLE = 0.05
HORIZON = 25
DURATION = 6.0
Q = np.diag([40.0, 1.0])
R = np.array([[0.4]])

#: starting angles, in degrees: near the linearization point and far from it
STARTS = (55.0, 40.0, 25.0, 10.0, 0.0)
BINDING = 25.0  # where the constraint first separates the two controllers


def _reference():
    try:
        with warnings.catch_warnings():  # it complains about optional extras
            warnings.simplefilter("ignore")
            import do_mpc
        # casadi announces a numpy behaviour change on first use, not on
        # import, so the context manager above does not reach it
        warnings.filterwarnings("ignore", category=FutureWarning, module="casadi.*")
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example synthesises the controller with `do-mpc`: "
            "uv sync --extra design"
        ) from exc
    return do_mpc


class Pendulum(Block):
    """The plant: nonlinear, and the only thing either controller is
    ever tested against."""

    def __init__(self, x0=(0.0, 0.0), name="pend"):
        super().__init__(
            num_inputs=1,
            num_outputs=2,
            num_states=2,
            name=name,
            inputs=[("torque", "N*m")],
            outputs=[("theta", "rad"), ("omega", "rad/s")],
        )
        self.x0 = np.array(x0, dtype=float)

    def derivative(self, t, x, u):
        return np.array([x[1], -G_L * np.sin(x[0]) - C_DAMP * x[1] + u[0]])

    def output(self, t, x):
        return x


class Sampled(Block):
    """A controller that solves on each clock tick and holds between.

    The held value lives on the block. That is how `khimsim.discrete`
    does it: the engine calls `update()` at a tick and does not thread a
    discrete state through the system vector, so a block that wants one
    keeps it. Binding to the clock is what makes the tick happen --
    declaring `clock=` alone does nothing.
    """

    def __init__(self, law, offset, clock, name="ctrl"):
        self.law = law
        self.offset = float(offset)
        self.held = float(offset)
        self.solves = 0
        super().__init__(
            num_inputs=2,
            num_outputs=1,
            clock=clock,
            name=name,
            inputs=[("theta", "rad"), ("omega", "rad/s")],
            outputs=[("torque", "N*m")],
        )
        self.clock.bind(self)

    def initialize(self):
        super().initialize()
        self.held, self.solves = self.offset, 0

    def update(self, t, u):
        self.solves += 1
        deviation = np.array([[float(u[0]) - TARGET], [float(u[1])]])
        self.held = float(self.law(deviation)) + self.offset

    def output(self, t):
        return np.array([self.held])


def operating_point():
    """`trim()` for the torque that holds the target, `linearize()` for
    the model about it -- both checked against python-control in
    `examples/analysis/ex03`."""
    system = System()
    torque = system.add(Constant(0.0, name="torque"))
    plant = system.add(Pendulum())
    system.connect(torque, 0, plant, 0)
    system.compile()

    state, control = trim(
        system,
        x_guess=np.array([0.5, 0.0]),
        inputs=[(torque, 0)],
        u_guess=np.array([5.0]),
        y_targets=[(plant, 0, TARGET)],
    )
    model = linearize(
        system,
        x0=state,
        inputs=[(torque, 0)],
        u0=control,
        outputs=[(plant, 0), (plant, 1)],
    )
    return state, float(control[0]), model


def build_mpc(do_mpc, model, riccati, hold):
    """A linear MPC on the linearized plant, in deviation coordinates."""
    A, B = model[0], model[1]
    formulation = do_mpc.model.Model("continuous")
    state = formulation.set_variable("_x", "x", shape=(2, 1))
    control = formulation.set_variable("_u", "u", shape=(1, 1))
    formulation.set_rhs("x", A @ state + B @ control)
    formulation.setup()

    mpc = do_mpc.controller.MPC(formulation)
    mpc.set_param(n_horizon=HORIZON, t_step=SAMPLE, store_full_solution=False)
    mpc.settings.supress_ipopt_output()
    # the SAME cost the LQR minimises, with the LQR's own Riccati matrix
    # as the terminal cost -- so an unconstrained MPC is that LQR
    mpc.set_objective(
        mterm=state.T @ riccati @ state,
        lterm=state.T @ Q @ state + control.T @ R @ control,
    )
    mpc.set_rterm(u=0.0)
    # the torque bound is on the deviation, because that is the variable
    mpc.bounds["lower", "_u", "u"] = -TORQUE_LIMIT - hold
    mpc.bounds["upper", "_u", "u"] = TORQUE_LIMIT - hold
    mpc.bounds["lower", "_x", "x"] = np.array([[-np.inf], [-RATE_LIMIT]])
    mpc.bounds["upper", "_x", "x"] = np.array([[np.inf], [RATE_LIMIT]])
    mpc.setup()
    return mpc


def fly(law, offset, start):
    """Close the loop on the nonlinear plant and report what happened."""
    system = System()
    plant = system.add(Pendulum(x0=(np.radians(start), 0.0)))
    control = system.add(Sampled(law, offset, PeriodicClock(period=SAMPLE)))
    system.connect(plant, 0, control, 0)
    system.connect(plant, 1, control, 1)
    system.connect(control, 0, plant, 0)
    system.compile()

    result = Simulator(system).run(0.0, DURATION, dt_max=SAMPLE / 10.0)
    plant_index = system.blocks_spec[plant].output_index
    control_index = system.blocks_spec[control].output_index
    return dict(
        t=result.t,
        theta=result.y[plant_index[0]],
        omega=result.y[plant_index[1]],
        torque=result.y[control_index[0]],
        solves=control.solves,
    )


def create_system_and_simulate(show_plot=False):
    do_mpc = _reference()
    state, hold, model = operating_point()
    gain, riccati, poles = lqr(model, Q, R)
    gain = np.atleast_2d(gain)

    print(
        f"trim: {np.degrees(state[0]):.4f} deg needs {hold:.4f} N*m, "
        f"{100 * hold / TORQUE_LIMIT:.0f}% of the torque limit"
    )
    print(
        f"LQR gain {np.round(gain, 4).tolist()}, closed-loop poles {np.round(poles, 4)}"
    )

    mpc = build_mpc(do_mpc, model, riccati, hold)
    print(
        f"MPC: {HORIZON} steps of {SAMPLE} s, |torque| <= {TORQUE_LIMIT}, "
        f"|omega| <= {RATE_LIMIT}\n"
    )

    def clipped(deviation):
        return float(
            np.clip(
                -(gain @ deviation)[0, 0],
                -TORQUE_LIMIT - hold,
                TORQUE_LIMIT - hold,
            )
        )

    def optimal(deviation):
        return float(np.asarray(mpc.make_step(deviation)).ravel()[0])

    print(
        f"{'start':>7}{'swing':>8}{'LQR peak w':>13}{'MPC peak w':>13}"
        f"{'MPC torque':>13}{'verdict':>26}"
    )
    rows, traces = [], {}
    for start in STARTS:
        deviation0 = np.array([[np.radians(start) - TARGET], [0.0]])

        classical = fly(clipped, hold, start)
        mpc.reset_history()
        mpc.x0 = deviation0
        mpc.set_initial_guess()
        predicted = fly(optimal, hold, start)

        peaks = (
            float(np.max(np.abs(classical["omega"]))),
            float(np.max(np.abs(predicted["omega"]))),
        )
        torque_peak = float(np.max(np.abs(predicted["torque"])))
        verdict = (
            "constraint inactive"
            if peaks[0] < 0.95 * RATE_LIMIT
            else (
                "MPC holds, LQR does not"
                if peaks[1] <= RATE_LIMIT
                else "both over: model mismatch"
            )
        )
        rows.append((start, peaks[0], peaks[1], torque_peak))
        traces[start] = (classical, predicted)
        print(
            f"{start:7.0f}{TARGET * 180 / np.pi - start:8.0f}"
            f"{peaks[0]:13.4f}{peaks[1]:13.4f}{torque_peak:13.4f}"
            f"{verdict:>26}"
        )

    rows = np.array(rows)
    starts, lqr_peak, mpc_peak, torque_peak = rows.T
    swing = np.degrees(TARGET) - starts

    # ---- 1. unconstrained, they are the same controller --------------------
    quiet = lqr_peak < 0.95 * RATE_LIMIT
    agreement = np.max(np.abs(mpc_peak[quiet] / lqr_peak[quiet] - 1.0))
    print(f"\nwhere no constraint is active the two agree to {100 * agreement:.1f}%")
    assert agreement < 0.05, (
        "with the LQR's own Riccati matrix as the terminal cost and no "
        "constraint active, the MPC is that LQR -- if these differ the MPC "
        "is misconfigured and nothing below is evidence of anything"
    )

    # ---- 2. where it binds, the constraint is what separates them ----------
    k = int(np.argmin(np.abs(starts - BINDING)))
    print(
        f"at {starts[k]:.0f} deg: LQR reaches {lqr_peak[k]:.4f} rad/s, "
        f"MPC {mpc_peak[k]:.4f}, limit {RATE_LIMIT}"
    )
    assert lqr_peak[k] > RATE_LIMIT >= mpc_peak[k], (
        "at the binding excursion the constrained controller should hold the "
        "rate limit and the clipped one should not"
    )

    # ---- 3. and the guarantee is on the model, not the plant ---------------
    far = swing > 40.0
    print(
        f"further out, MPC exceeds it too: "
        f"{
            ', '.join(
                f'{100 * (p / RATE_LIMIT - 1):+.1f}% at {s:.0f} deg'
                for p, s in zip(mpc_peak[far], swing[far])
            )
        }"
    )
    assert np.all(np.diff(mpc_peak) > -1e-9), (
        "the violation should grow with the excursion: it is model mismatch, "
        "and the model is a linearization about the target"
    )
    assert mpc_peak[far][-1] > RATE_LIMIT

    # ---- 4. the input bound, which is a different kind of promise ----------
    print(
        f"the torque limit is never exceeded: peak "
        f"{np.max(torque_peak):.4f} of {TORQUE_LIMIT}"
    )
    assert np.all(torque_peak <= TORQUE_LIMIT + 1e-6), (
        "the torque bound is a constraint on the decision variable itself, "
        "so unlike the rate limit it holds exactly however wrong the model is"
    )

    _plot(traces, starts, lqr_peak, mpc_peak, show_plot)
    print("\n-- all assertions passed --")


def _plot(traces, starts, lqr_peak, mpc_peak, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    classical, predicted = traces[BINDING]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), constrained_layout=True)

    axes[0].plot(classical["t"], np.degrees(classical["theta"]), label="LQR + clip")
    axes[0].plot(predicted["t"], np.degrees(predicted["theta"]), label="MPC")
    axes[0].axhline(np.degrees(TARGET), color="grey", ls=":", lw=1)
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("angle [deg]")
    axes[0].set_title(f"from {BINDING:.0f} deg, where the limit binds")
    axes[0].legend(fontsize=8)

    axes[1].plot(classical["t"], classical["omega"], label="LQR + clip")
    axes[1].plot(predicted["t"], predicted["omega"], label="MPC")
    axes[1].axhline(RATE_LIMIT, color="crimson", ls="--", lw=1, label="rate limit")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("rate [rad/s]")
    axes[1].legend(fontsize=8)

    swing = np.degrees(TARGET) - starts
    axes[2].plot(swing, lqr_peak, "o-", label="LQR + clip")
    axes[2].plot(swing, mpc_peak, "s-", label="MPC")
    axes[2].axhline(RATE_LIMIT, color="crimson", ls="--", lw=1, label="rate limit")
    axes[2].set_xlabel("excursion from the linearization point [deg]")
    axes[2].set_ylabel("peak rate [rad/s]")
    axes[2].set_title("the constraint holds on the model")
    axes[2].legend(fontsize=8)

    if show_plot:
        plt.show()
    else:
        image = Path(__file__).resolve().with_suffix(".png")
        plt.savefig(image, dpi=110)
        print(f"plot saved: {image}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
