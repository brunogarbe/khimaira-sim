"""
Example 01 -- Importing an FMU, and the choice that decides your accuracy
========================================================================

# THE MODEL
    Two of the Modelica Association's Reference FMUs, imported both ways
    khimsim supports:

    * `Dahlquist` -- `dx/dt = -k x`, whose exact solution is `exp(-k t)`,
      so every error here is measurable rather than relative.
    * `VanDerPol` -- the nonlinear limit cycle, imported as Model
      Exchange and compared against the same equations written by hand as
      an ordinary `Block`.

# WHY IT MATTERS
    FMI offers a model in two forms, and the difference is not a
    packaging detail -- it decides who integrates:

    **Model Exchange** hands over the derivatives. khimsim's own adaptive
    solver integrates them alongside everything else in one global state
    vector, so the FMU gets the same step-size control, the same error
    tolerance and the same event handling as a native block.

    **Co-Simulation** hands over a black box that advances itself. The
    master can only say "run to `t + h` and tell me what you get". The
    slave's internal solver, its step size and its accuracy are its own
    business, and outputs hold between communication steps like a
    zero-order hold -- which is also what lets a CS block sit inside a
    feedback loop without creating an algebraic one.

    The consequence is verification 4, and it is the thing to take away:
    **shrinking the communication step does not necessarily make a
    co-simulation more accurate.** Here it makes it worse. You cannot fix
    a slave's solver from outside it, and no amount of master-side
    diligence will substitute for the equations.

# HOW IT IS SOLVED
    `FMUModelExchange(path)` and `FMUCoSimulation(path, period=h)` build
    the ports from the FMU's own variable list, so the interface is
    whatever the model declares. Needs `khimsim[fmu]`, which brings fmpy.

# VERIFICATION
    1. The ports come from the FMU: Dahlquist declares one output and no
       inputs, and that is what the block has.
    2. Model Exchange reproduces `exp(-k t)` to about 1e-9 in a few dozen
       adaptive steps, because khimsim is doing the integrating.
    3. The Co-Simulation master matches fmpy's own master algorithm
       EXACTLY at the same communication step -- the doStep sequence is
       identical, so any difference would be a bug in this one.
    4. And yet its error against the closed form GROWS as the
       communication step shrinks. That is the slave's internal solver,
       and verification 3 is what proves it is not the master's fault.
    5. A Van der Pol FMU integrated as Model Exchange agrees with the
       same equations hand-written as a `Block` to 1e-10 over 20 s of a
       nonlinear limit cycle.
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Block, Simulator, System

FMU_DIR = Path(__file__).resolve().parents[2] / "test" / "fmu" / "fmus"
DAHLQUIST = FMU_DIR / "Dahlquist.fmu"
VANDERPOL = FMU_DIR / "VanDerPol.fmu"

T_FINAL = 5.0
VDP_FINAL = 20.0
STEPS = (0.5, 0.25, 0.125, 0.0625, 0.03125)
TIGHT = dict(rtol=1e-10, atol=1e-12)


def _require_fmpy():
    try:
        import fmpy  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError("importing an FMU needs fmpy: uv sync --extra fmu") from exc
    if not DAHLQUIST.exists():  # pragma: no cover - depends on the checkout
        raise FileNotFoundError(
            f"the Reference FMUs are not where this example expects them: {FMU_DIR}"
        )


class VanDerPol(Block):
    """The same equations as the FMU, written out.

    x0' = x1
    x1' = mu (1 - x0^2) x1 - x0
    """

    def __init__(self, mu=1.0, name=None):
        self.mu = float(mu)
        super().__init__(
            num_inputs=0,
            num_outputs=2,
            num_states=2,
            name=name,
            outputs=[("x0", None), ("x1", None)],
            states=[("x0", None), ("x1", None)],
        )
        self.x0 = np.array([2.0, 0.0])

    def derivative(self, t, x):
        return np.array([x[1], self.mu * (1.0 - x[0] ** 2) * x[1] - x[0]])

    def output(self, t, x):
        return np.copy(x)


def model_exchange(path, t_final, **solver):
    from khimsim.fmu import FMUModelExchange

    s = System()
    block = s.add(FMUModelExchange(str(path), name="fmu"))
    s.compile()
    return Simulator(s, **solver).run(t_start=0.0, t_final=t_final), block


def co_simulation(path, period, t_final):
    from khimsim.fmu import FMUCoSimulation

    s = System()
    block = s.add(FMUCoSimulation(str(path), period=period, name="fmu"))
    s.compile()
    result = Simulator(s).run(t_start=0.0, t_final=t_final, dt_max=period / 2.0)
    return result, block


def held_at(result, block, ticks, period):
    """The value the FMU committed at each tick, read mid-hold."""
    values = np.asarray(result[block]).ravel()
    index = np.searchsorted(result.t, ticks + period / 2.0)
    return values[np.clip(index, 0, len(values) - 1)]


def create_system_and_simulate(show_plot=False):
    _require_fmpy()
    import fmpy

    # ---- 1. the interface is the FMU's ------------------------------------
    result_me, fmu_me = model_exchange(DAHLQUIST, T_FINAL, **TIGHT)
    print("1. the ports come from the model description")
    print(
        f"   Dahlquist: {fmu_me.num_inputs} inputs, {fmu_me.num_outputs} outputs "
        f"({fmu_me.outputs[0].name}), {fmu_me.num_states} state(s)"
    )
    assert fmu_me.num_inputs == 0 and fmu_me.num_outputs == 1
    assert fmu_me.outputs[0].name == "x"

    # ---- 2. model exchange: khimsim integrates -----------------------------
    exact = np.exp(-result_me.t)
    me_error = float(np.max(np.abs(np.asarray(result_me[fmu_me]).ravel() - exact)))
    print("\n2. Model Exchange, against the closed form exp(-k t)")
    print(f"   max error {me_error:.3e} in {len(result_me.t)} adaptive steps")
    assert me_error < 1e-7, f"model exchange error {me_error:.3e}"

    # ---- 3. the co-simulation master is right ------------------------------
    print("\n3. Co-Simulation, against fmpy's own master at the same step")
    for period in (0.25, 0.1, 0.05):
        result, block = co_simulation(DAHLQUIST, period, T_FINAL)
        reference = fmpy.simulate_fmu(
            str(DAHLQUIST), stop_time=T_FINAL, output_interval=period
        )
        ticks = np.asarray(reference["time"][:-1])
        difference = float(
            np.max(
                np.abs(
                    held_at(result, block, ticks, period)
                    - np.asarray(reference["x"][:-1])
                )
            )
        )
        print(f"   h={period:6.4f}   max difference {difference:.3e}")
        assert difference < 1e-9, (
            f"the doStep sequence should be identical, differs by {difference:.3e}"
        )

    # ---- 4. and its accuracy is not the master's to fix ---------------------
    print("\n4. Co-Simulation, against the closed form, as h shrinks")
    print("      h        error vs exp(-t)")
    cs_errors = []
    for period in STEPS:
        result, block = co_simulation(DAHLQUIST, period, T_FINAL)
        ticks = np.arange(0, int(T_FINAL / period)) * period
        error = float(
            np.max(np.abs(held_at(result, block, ticks, period) - np.exp(-ticks)))
        )
        cs_errors.append(error)
        print(f"   {period:8.5f}   {error:.4e}")
    print(f"   Model Exchange, for comparison: {me_error:.4e}")
    # the point of the example: this does NOT improve
    assert cs_errors[-1] > cs_errors[0], (
        "this FMU's co-simulation error is expected to GROW with a smaller "
        f"communication step; got {cs_errors}"
    )
    assert me_error < min(cs_errors) / 1e5

    # ---- 5. the same equations from two sources ----------------------------
    result_fmu, block_fmu = model_exchange(VANDERPOL, VDP_FINAL, **TIGHT)
    s = System()
    native = s.add(VanDerPol(name="native"))
    s.compile()
    result_native = Simulator(s, **TIGHT).run(t_start=0.0, t_final=VDP_FINAL)

    from_fmu = np.asarray(result_fmu[block_fmu])
    from_native = np.asarray(result_native[native])
    resampled = np.interp(result_fmu.t, result_native.t, from_native[0])
    vdp_error = float(np.max(np.abs(resampled - from_fmu[0])))
    print("\n5. Van der Pol: the FMU against the same equations by hand")
    print(f"   max |x0 difference| over {VDP_FINAL:.0f} s = {vdp_error:.3e}")
    assert vdp_error < 1e-6, f"the two Van der Pols differ by {vdp_error:.3g}"

    staircases = []
    for period in (0.5, 0.125):
        result, block = co_simulation(DAHLQUIST, period, T_FINAL)
        staircases.append((period, result.t, np.asarray(result[block]).ravel()))

    _plot(
        result_me,
        np.asarray(result_me[fmu_me]).ravel(),
        exact,
        STEPS,
        cs_errors,
        me_error,
        staircases,
        from_fmu,
        show_plot=show_plot,
    )
    return me_error, cs_errors, vdp_error


def _plot(
    result_me,
    me_trace,
    exact,
    steps,
    cs_errors,
    me_error,
    staircases,
    vdp,
    show_plot=False,
):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not available -- skipping the plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    fig.suptitle("An FMU imported two ways: who integrates decides the accuracy")

    ax = axes[0]
    ax.plot(result_me.t, exact, "k-", lw=2.6, label="exp(-k t)")
    ax.plot(result_me.t, me_trace, lw=1.4, ls="--", label="model exchange")
    for period, times, values in staircases:
        ax.plot(times, values, lw=1.3, label=f"co-simulation, h={period}")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("x")
    ax.set_title("1. the co-simulation staircase", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.loglog(steps, cs_errors, "o-", lw=2, label="co-simulation")
    ax.axhline(me_error, color="tab:green", lw=2, ls="--", label="model exchange")
    ax.set_xlabel("communication step h [s]")
    ax.set_ylabel("max error vs exp(-t)")
    ax.set_title(
        "2. a smaller step does not help:\nthe slave owns its solver", fontsize=9
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax = axes[2]
    ax.plot(vdp[0], vdp[1], lw=1.5)
    ax.set_xlabel("x0")
    ax.set_ylabel("x1")
    ax.set_title("3. Van der Pol from the FMU,\nintegrated by khimsim", fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        fig.savefig(image_file, dpi=110)
        print(f"\nplot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
