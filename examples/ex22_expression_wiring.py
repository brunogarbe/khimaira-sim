"""
Example 22 -- Mathematical expressions in wires
===============================================

THE MODEL
    A PD position controller written as ONE line of signal algebra on a
    double-integrator plant (u = acceleration, outputs position and
    velocity):

        u = Kp (r - x) - Kd v
        Kp * (ref[0] - plant[0]) - Kd * plant[1]  >>  plant[0]

    Every operator builds a real block: '-' a Sum('+-'), the scalar '*' a
    Gain, a scalar operand a Constant -- and '>>' wires the resulting
    circuit to the plant input.

WHY IT MATTERS
    Control laws are written as formulas but block diagrams demand them
    exploded into Sum/Gain trees -- tedious, error-prone plumbing that
    buries the mathematics. Expression wiring keeps the formula AS the
    wiring: the algebra above IS the diagram (4 auto-created blocks
    here), auto-discovered at compile like any '>>' wire. It is sugar
    over the same engine -- as the closed-form verification proves.

HOW IT IS SOLVED
    PortRef overloads +, -, * (scalar), / (scalar) and unary minus; each
    operation instantiates the corresponding library block, wires its
    inputs with the same deferred-wire mechanism as '>>', and returns the
    new block's output port so operations chain. compile() then discovers
    the auto-created blocks through the wires.

VERIFICATION (analytic)
    The closed loop is x'' + Kd x' + Kp x = Kp r -- a standard
    second-order step response, evaluated exactly by partial fractions
    over the true pole pair (underdamped here: Kp = 4, Kd = 0.5):

        X(s) = Kp / (s (s^2 + Kd s + Kp)),
        x(t) = 1 + sum_i  Kp / (p_i (2 p_i + Kd)) e^(p_i t)

    Asserted pointwise, plus a static expression check with scalars on
    both sides: 2 * (src + 1.5) = 7.
"""
import os
import numpy as np
from khimsim import System, Simulator, Constant, Gain, SecondOrderIntegrator

KP, KD = 4.0, 0.5


def main():
    sys = System()
    ref = sys.add(Constant(1.0, name="ref"))
    plant = SecondOrderIntegrator(name="plant")     # outputs: pos, vel

    # ---- the control law, verbatim ------------------------------------------
    KP * (ref[0] - plant[0]) - KD * plant[1] >> plant[0]

    # slowest decay is e^(-t Kd/2) = e^(-t/4): run past 10 time constants
    # so the final-value assertion is meaningful
    res = Simulator(sys).run(0.0, 40.0, dt_max=0.005)
    x = res[plant[0]]

    # blocks the expression created (2 Sums, 2 Gains) were discovered:
    n_auto = len(sys.blocks) - 2                    # minus ref and plant
    print(f"expression auto-created {n_auto} blocks "
          f"({[type(b).__name__ for b in sys.blocks]})")
    assert n_auto == 4

    # ---- exact second-order step response ----------------------------------
    poles = np.roots([1.0, KD, KP])
    assert abs(poles[0] - poles[1]) > 1e-9
    x_exact = np.ones_like(res.t)
    for p in poles:
        x_exact = x_exact + np.real(
            KP / (p * (2 * p + KD)) * np.exp(p * res.t))

    err = np.max(np.abs(x - x_exact))
    print(f"PD loop: max |sim - analytic| = {err:.3e}")
    assert err < 1e-6
    assert abs(x[-1] - 1.0) < 1e-3                  # Kp/(s=0 gain) tracks r

    # ---- scalars mix on either side -----------------------------------------
    sys2 = System()
    src = sys2.add(Constant(2.0, name="src"))
    probe = Gain(1.0, name="probe")
    2.0 * (src[0] + 1.5) >> probe[0]                # (2 + 1.5) * 2 = 7
    res2 = Simulator(sys2).run(0.0, 1.0, dt_max=0.1)
    assert np.allclose(res2[probe], 7.0)
    print("static expression 2*(src + 1.5) evaluated to 7.0")

    _plot(res, x, x_exact, plant)
    print("ex22 OK -- all assertions passed")


def _plot(res, x, x_exact, plant):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure()
    plt.plot(res.t, x, label="position (PD via expression)")
    plt.plot(res.t, x_exact, "k--", lw=1, label="analytic 2nd-order response")
    plt.plot(res.t, res[plant[1]], lw=0.8, label="velocity")
    plt.axhline(1.0, color="r", ls=":", lw=1)
    plt.xlabel("t [s]"); plt.legend()
    plt.title("Kp*(ref - x) - Kd*v  >>  plant  (one-line PD controller)")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex22_expression_wiring.png")
    plt.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
