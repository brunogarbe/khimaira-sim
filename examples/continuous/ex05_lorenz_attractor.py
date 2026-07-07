"""
Example 05 -- The Lorenz attractor (chaotic nonlinear system)
=============================================================

THE MODEL
    Lorenz's 1963 truncation of atmospheric convection:

        dx/dt = sigma (y - x)
        dy/dt = x (rho - z) - y
        dz/dt = x y - beta z

    with the classic parameters sigma = 10, rho = 28, beta = 8/3.

WHY IT MATTERS
    This is the system that started chaos theory: deterministic equations
    whose solutions never repeat and whose long-term behaviour is
    unpredictable because nearby trajectories separate EXPONENTIALLY fast
    (the "butterfly effect"). It teaches a hard simulation lesson: for a
    chaotic system, no solver can produce the "true" trajectory beyond a
    short horizon -- only statistical/geometric properties (the attractor)
    are reproducible.

HOW IT IS SOLVED
    A custom Block with three continuous states and the vector field in
    derivative(). Smooth ODE, no events -- but note the verification
    strategy below, which is what changes for chaotic systems.

VERIFICATION (analytic -- chosen to survive chaos)
    A pointwise trajectory comparison is meaningless here, so we assert
    three closed-form PROPERTIES instead:
    1. Equilibria: C+/- = (+-sqrt(beta(rho-1)), +-sqrt(beta(rho-1)), rho-1)
       are exact fixed points -- a run started AT C+ must stay there.
    2. Analytic trapping region: with c = sigma + rho and
       V = (x^2 + y^2 + (z - c)^2)/2 one gets
           dV/dt = -sigma x^2 - y^2 - beta (z - c/2)^2 + beta c^2/4,
       negative outside the ellipsoid E. Hence any trajectory that starts
       with V below  V* = max{V on a box containing E}  can never exceed
       V*: the flow is trapped in an analytic ball (chaos is bounded!).
    3. Sensitive dependence: two runs 1e-8 apart must separate by O(1)
       (positive Lyapunov exponent ~0.9), while both remain inside V*.
"""
import os
import numpy as np
from khimsim import Block, System, Simulator


class Lorenz(Block):
    def __init__(self, sigma=10.0, rho=28.0, beta=8.0 / 3.0,
                 ic=(1.0, 1.0, 25.0), name="lorenz"):
        self.sigma, self.rho, self.beta = sigma, rho, beta
        super().__init__(num_outputs=3, num_states=3, name=name,
                         states=["x", "y", "z"], outputs=["x", "y", "z"])
        self.x0 = np.array(ic, dtype=float)

    def derivative(self, t, x):
        return np.array([
            self.sigma * (x[1] - x[0]),
            x[0] * (self.rho - x[2]) - x[1],
            x[0] * x[1] - self.beta * x[2],
        ])

    def output(self, t, x):
        return x


def out_idx(sys, blk, port=0):
    return sys.blocks_spec[blk].output_index[port]


def run_lorenz(ic, t_final, dt_max=0.01):
    sys = System()
    blk = sys.add(Lorenz(ic=ic))
    t, y = Simulator(sys).run(0.0, t_final, dt_max=dt_max)
    idx = [out_idx(sys, blk, i) for i in range(3)]
    return t, y[idx, :]


def main():
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    # ---- 1. exact equilibrium stays put -----------------------------------
    q = np.sqrt(beta * (rho - 1.0))
    C_plus = np.array([q, q, rho - 1.0])
    t_eq, s_eq = run_lorenz(C_plus, 5.0)
    dev = np.max(np.abs(s_eq - C_plus[:, None]))
    print(f"equilibrium drift over 5 s: {dev:.2e}")
    assert dev < 1e-6, f"trajectory left the exact fixed point C+: {dev:.2e}"

    # ---- 2. analytic trapping bound ---------------------------------------
    c = sigma + rho
    # box containing the ellipsoid E: |x| <= sqrt(beta/(4 sigma)) c,
    # |y| <= sqrt(beta)/2 c, z in [0, c]; V is largest at z = 0 on that box.
    V_star = 0.5 * (beta * c**2 / (4 * sigma) + beta * c**2 / 4 + c**2)
    t_c, s_c = run_lorenz((1.0, 1.0, 25.0), 30.0)
    V = 0.5 * (s_c[0] ** 2 + s_c[1] ** 2 + (s_c[2] - c) ** 2)
    assert V[0] < V_star, "IC must start inside the trapping region"
    print(f"max V along trajectory = {np.max(V):.1f}  (analytic bound V* = {V_star:.1f})")
    assert np.max(V) <= V_star, "trajectory escaped the analytic trapping ball"

    # ---- 3. butterfly effect ----------------------------------------------
    delta0 = 1e-8
    _, s_a = run_lorenz((1.0, 1.0, 25.0), 30.0)
    _, s_b = run_lorenz((1.0 + delta0, 1.0, 25.0), 30.0)
    # both runs share the same solver settings; compare at final time
    sep_final = np.linalg.norm(s_a[:, -1] - s_b[:, -1])
    print(f"separation grew from {delta0:.0e} to {sep_final:.3f}")
    assert sep_final > 1.0, "nearby trajectories failed to diverge (no chaos?)"

    _plot(s_c)
    print("ex05 OK -- all assertions passed")


def _plot(s):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot(s[0], s[1], s[2], lw=0.4)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title("Lorenz attractor (sigma=10, rho=28, beta=8/3)")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ex05_lorenz_attractor.png")
    fig.savefig(path, dpi=110)
    print(f"plot saved: {path}")


if __name__ == "__main__":
    main()
