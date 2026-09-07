"""
Example -- mode shapes you can look at
======================================

# THE MODEL
    A steel cantilever, one metre long, modelled twice.

    `BeamModes` is the exact Euler-Bernoulli answer: the natural
    frequencies come from the transcendental roots of
    `cos(bL) cosh(bL) = -1` and the shapes from the corresponding
    eigenfunctions. `FiniteElementBeam` assembles two-node elements and
    solves the discrete eigenproblem instead. `ModalBody` then rings a
    handful of those modes as damped oscillators.

    `pyvista` is here for one reason: a mode shape is a picture, and a
    column of numbers is not one.

    For a beam that picture is a side view, and matplotlib could draw it.
    What pyvista buys is that the same three lines -- attach a
    displacement vector to the mesh, `warp_by_vector`, render -- work
    unchanged when the deformed thing is a shell, a solid or a field on
    an unstructured grid. This is the one-dimensional case of a general
    move, not a use of a 3D renderer to draw a curve.

# WHY IT MATTERS
    Every other example in this library ends in a number, because that is
    what makes a claim checkable. Structural dynamics is the exception
    that proves the rule -- the frequencies are numbers and are checked
    below, but "is this the second bending mode or the first torsion
    mode" is a question the eye answers instantly and a table of
    displacements does not answer at all.

    So both. The frequencies are compared against the closed form and the
    finite element mesh is refined until they converge; the shapes are
    warped onto the geometry and rendered.

# HOW IT IS SOLVED
    The convergence check is the honest way to compare a discretization
    against an exact answer: not "are they close" but "does the error
    fall at the rate the element promises". Halving the element size
    should divide the frequency error by about sixteen for a cubic
    element, and the higher modes lag because a mode with more curvature
    needs more elements to resolve it.

    The rendering is `warp_by_vector`: the undeformed beam is a line of
    points, each mode shape is a displacement vector attached to those
    points, and pyvista moves the geometry by it. Nothing about the
    deflection is drawn by hand -- the mesh IS the mode shape, scaled to
    something visible.

    The transient is a tip force switched on at t = 0. The beam rings
    toward its static deflection at its own damped natural frequency,
    which is measured off the trace and compared with the analytic one.

# VERIFICATION
    * finite element frequencies converge to the closed form, and the
      order of convergence is measured rather than assumed
    * mode `n` of a cantilever has `n - 1` interior nodes, which is what
      makes the rendered shapes identifiable as the modes they claim
    * the step response rings at the first natural frequency and settles
      on the static deflection the model computes independently
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Simulator, Step, System
from khimsim.structural import BeamModes, FiniteElementBeam, ModalBody

LENGTH = 1.0
YOUNGS = 200e9
SECOND_MOMENT = 8.33e-10
DENSITY = 7850.0
AREA = 1e-4

N_MODES = 4
ELEMENT_COUNTS = (4, 8, 16, 32)
DAMPING = 0.05
TIP_FORCE = 2.0
#: the envelope decays as exp(-zeta w1 t), so the run has to be several
#: times 1/(zeta w1) = 0.39 s or "settled" means "still ringing"
T_END = 2.5
STROBE = 0.08  # seconds of the initial swing to draw

BEAM = dict(
    length=LENGTH,
    E=YOUNGS,
    second_moment=SECOND_MOMENT,
    density=DENSITY,
    area=AREA,
)


def _reference():
    try:
        import pyvista as pv
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example renders mode shapes with `pyvista`: uv sync --extra viz"
        ) from exc
    pv.OFF_SCREEN = True
    return pv


def interior_nodes(shape):
    """How many times the shape crosses zero away from either end -- the
    signature that identifies which mode you are looking at."""
    inner = shape[1:-1]
    inner = inner[np.abs(inner) > 1e-9 * np.max(np.abs(shape))]
    return int(np.sum(np.diff(np.sign(inner)) != 0))


def create_system_and_simulate(show_plot=False):
    pv = _reference()
    exact = BeamModes(n_modes=N_MODES, condition="cantilever", **BEAM)

    print(f"pyvista {pv.__version__}; a {LENGTH} m steel cantilever")
    print(f"exact frequencies [Hz]: {np.round(exact.frequencies / (2 * np.pi), 4)}\n")

    # ---- 1. does the mesh converge, and how fast --------------------------
    print(
        f"{'elements':>9}" + "".join(f"{f'mode {i + 1}':>12}" for i in range(N_MODES))
    )
    errors = []
    for count in ELEMENT_COUNTS:
        mesh = FiniteElementBeam(elements=count, condition="cantilever", **BEAM)
        relative = mesh.frequencies[:N_MODES] / exact.frequencies - 1.0
        errors.append(np.abs(relative))
        print(f"{count:9d}" + "".join(f"{e:12.3e}" for e in np.abs(relative)))

    errors = np.array(errors)
    orders = np.log2(errors[:-1] / errors[1:])
    print(
        f"\nconvergence order per mode (halving the element size): "
        f"{np.round(orders.mean(axis=0), 2)}"
    )
    # a cubic element gives fourth-order convergence in the frequency; the
    # highest mode is the slowest because it has the most curvature to
    # resolve with the fewest elements per wavelength
    assert np.all(orders[-1] > 3.0), (
        f"frequencies are converging at order {orders[-1]}, below the fourth "
        f"order a cubic beam element should give"
    )
    assert np.all(errors[-1] < 1e-5), "32 elements should be within 1e-5"

    # ---- 2. the shapes are the modes they claim to be ---------------------
    finest = FiniteElementBeam(elements=64, condition="cantilever", **BEAM)
    stations = np.linspace(0.0, LENGTH, finest.n_nodes)
    shapes = []
    for mode in range(N_MODES):
        shape = finest.mode_shape(mode)
        shape = shape / np.max(np.abs(shape))
        if shape[-1] < 0.0:
            shape = -shape  # sign is arbitrary; point them all the same way
        shapes.append(shape)
        crossings = interior_nodes(shape)
        print(
            f"  mode {mode + 1}: {crossings} interior node(s), tip "
            f"{'up' if shape[-1] > 0 else 'down'}"
        )
        assert crossings == mode, (
            f"mode {mode + 1} of a cantilever must have {mode} interior "
            f"nodes, found {crossings}"
        )

    # ---- 3. ring it, and check what it rings at ---------------------------
    system = System()
    body = system.add(
        ModalBody(
            exact,
            force_stations=[LENGTH],
            output_stations=[LENGTH],
            damping=DAMPING,
            name="beam",
        )
    )
    hit = system.add(
        Step(step_time=0.0, initial_value=0.0, step_value=TIP_FORCE, name="F")
    )
    system.connect(hit, 0, body, 0)
    system.compile()

    result = Simulator(system, rtol=1e-10, atol=1e-12).run(0.0, T_END, dt_max=2e-4)
    tip = result.y[system.blocks_spec[body].output_index[0], :]

    static = float(np.atleast_1d(body.static_deflection([TIP_FORCE]))[0])
    settled = float(np.mean(tip[result.t > 0.8 * T_END]))
    print(
        f"\ntip: static deflection {1000 * static:.4f} mm, "
        f"settled at {1000 * settled:.4f} mm"
    )
    assert np.isclose(settled, static, rtol=2e-3), (
        "a damped step response must settle on the static deflection"
    )

    # the ringing frequency, straight off the zero crossings of the
    # deviation from where it is heading
    deviation = tip - static
    crossings = result.t[np.where(np.diff(np.sign(deviation)) != 0)]
    measured = np.pi / np.mean(np.diff(crossings))  # half a period per crossing
    damped = exact.frequencies[0] * np.sqrt(1.0 - DAMPING**2)
    print(
        f"rings at {measured / (2 * np.pi):.4f} Hz, "
        f"damped natural frequency {damped / (2 * np.pi):.4f} Hz"
    )
    assert np.isclose(measured, damped, rtol=5e-3), (
        "the step response should ring at the first damped natural frequency"
    )

    _plot(pv, stations, shapes, exact, result.t, tip, static, show_plot)
    print("\n-- all assertions passed --")


def _frame(plotter, half_height):
    """A side view, framed deterministically.

    `camera.tight()` fits the bounding box and then clips whatever the
    subplot's aspect ratio cannot hold. A parallel projection with an
    explicit scale is boring and always right, which is what a figure
    that has to come out the same every run needs.
    """
    plotter.enable_parallel_projection()
    plotter.camera_position = "xz"
    plotter.camera.focal_point = (0.5 * LENGTH, 0.0, 0.0)
    plotter.camera.position = (0.5 * LENGTH, -3.0, 0.0)
    plotter.camera.up = (0.0, 0.0, 1.0)
    plotter.camera.parallel_scale = half_height


def _render_beam(pv, plotter, stations, shape, scale, colour):
    """One warped beam. The mesh IS the mode shape -- nothing is drawn."""
    points = np.column_stack(
        [stations, np.zeros_like(stations), np.zeros_like(stations)]
    )
    line = pv.lines_from_points(points)
    line["displacement"] = np.column_stack(
        [np.zeros_like(shape), np.zeros_like(shape), shape]
    )
    warped = line.warp_by_vector("displacement", factor=scale)
    plotter.add_mesh(
        warped.tube(radius=0.010, n_sides=16), color=colour, smooth_shading=True
    )
    plotter.add_mesh(
        pv.lines_from_points(points).tube(radius=0.002), color="grey", opacity=0.5
    )


def _plot(pv, stations, shapes, exact, t, tip, static, show_plot=False):
    source = Path(__file__).resolve()
    scale = 0.18 * LENGTH

    # ---- the four mode shapes ---------------------------------------------
    plotter = pv.Plotter(
        off_screen=not show_plot, shape=(2, 2), window_size=(1100, 620)
    )
    for index, shape in enumerate(shapes):
        plotter.subplot(index // 2, index % 2)
        _render_beam(pv, plotter, stations, shape, scale, "tab:blue")
        plotter.add_text(
            f"mode {index + 1}   {exact.frequencies[index] / (2 * np.pi):.1f} Hz",
            font_size=11,
        )
        _frame(plotter, 0.42 * LENGTH)
    modes_file = source.with_name(source.stem + "_modes.png")
    if show_plot:
        plotter.show()
    else:
        plotter.screenshot(str(modes_file))
        print(f"render saved: {modes_file}")
    plotter.close()

    # ---- the transient, as a strobe ---------------------------------------
    # The beam's shape during the swing is essentially its first mode, so
    # the picture is that shape scaled by the tip deflection at each
    # instant -- which is exactly what a modal model says the beam is.
    plotter = pv.Plotter(off_screen=not show_plot, window_size=(900, 500))
    first = shapes[0]
    peak = float(np.max(np.abs(tip)))
    instants = np.linspace(0.0, STROBE, 9)
    for step, instant in enumerate(instants):
        deflection = float(np.interp(instant, t, tip))
        _render_beam(
            pv,
            plotter,
            stations,
            first,
            scale * deflection / peak,
            [0.10 + 0.10 * step, 0.35, 0.90 - 0.10 * step],
        )
    plotter.add_text(
        f"the first {1000 * STROBE:.0f} ms of the step response", font_size=11
    )
    _frame(plotter, 0.30 * LENGTH)
    motion_file = source.with_name(source.stem + "_motion.png")
    if show_plot:
        plotter.show()
    else:
        plotter.screenshot(str(motion_file))
        print(f"render saved: {motion_file}")
    plotter.close()

    # ---- and the tip trace, which is what the numbers came from -----------
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure(figsize=(8, 4))
    plt.plot(t, 1000 * tip, lw=1)
    plt.axhline(1000 * static, color="grey", ls=":", lw=1, label="static deflection")
    plt.xlabel("t [s]")
    plt.ylabel("tip deflection [mm]")
    plt.title("step response of the modal beam")
    plt.legend()
    if show_plot:
        plt.show()
    else:
        plt.savefig(source.with_suffix(".png"), dpi=110)
        print(f"plot saved: {source.with_suffix('.png')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
