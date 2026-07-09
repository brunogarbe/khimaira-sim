"""
Example 05 -- The Lorenz attractor (chaotic nonlinear system)
=============================================================

# THE MODEL
    Lorenz's 1963 truncation of atmospheric convection:

        dx/dt = sigma (y - x)
        dy/dt = x (rho - z) - y
        dz/dt = x y - beta z

    with the classic parameters sigma = 10, rho = 28, beta = 8/3.

# WHY IT MATTERS
    This is the system that started chaos theory: deterministic equations
    whose solutions never repeat and whose long-term behaviour is
    unpredictable because nearby trajectories separate EXPONENTIALLY fast
    (the "butterfly effect"). It teaches a hard simulation lesson: for a
    chaotic system, no solver can produce the "true" trajectory beyond a
    short horizon -- only statistical/geometric properties (the attractor)
    are reproducible.

# HOW IT IS SOLVED
    A custom Block with three continuous states and the vector field in
    derivative(). Smooth ODE, no events -- but note the verification
    strategy below, which is what changes for chaotic systems.

# VERIFICATION (analytic -- chosen to survive chaos)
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

import argparse
from pathlib import Path
import numpy as np

from khimsim import Block, System, Simulator
from khimsim.auxiliar import check_signal_similarity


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


def run_lorenz(ic, t_final, dt_max=0.01):
        # Create and simulate one Lorenz system from the given initial state
        sys = System()
        blk = sys.add(Lorenz(ic=ic))
        result = Simulator(sys).run(t_start=0.0, t_final=t_final,
                                    dt_max=dt_max)
        return result.t, result[blk]


def create_system_and_simulate(show_plot=False):
        # Simulation Parameters
        sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

        # Assert 1: an exact equilibrium stays put
        q = np.sqrt(beta * (rho - 1.0))
        C_plus = np.array([q, q, rho - 1.0])
        t_eq, s_eq = run_lorenz(C_plus, 5.0)
        s_ref = np.tile(C_plus[:, None], (1, len(t_eq)))
        assert check_signal_similarity(t_eq, s_eq, t_eq, s_ref, atol=1e-6), \
                "trajectory left the exact fixed point C+."

        # Assert 2: the analytic trapping bound is never violated
        c = sigma + rho
        # box containing the ellipsoid E: |x| <= sqrt(beta/(4 sigma)) c,
        # |y| <= sqrt(beta)/2 c, z in [0, c]; V is largest at z = 0.
        V_star = 0.5 * (beta * c**2 / (4 * sigma) + beta * c**2 / 4 + c**2)
        t_c, s_c = run_lorenz((1.0, 1.0, 25.0), 30.0)
        V = 0.5 * (s_c[0]**2 + s_c[1]**2 + (s_c[2] - c)**2)
        assert V[0] < V_star, "IC must start inside the trapping region"
        print(f"max V along trajectory = {np.max(V):.1f}  "
              f"(analytic bound V* = {V_star:.1f})")
        assert np.max(V) <= V_star, "trajectory escaped the analytic ball"

        # Assert 3: the butterfly effect (exponential divergence)
        delta0 = 1e-8
        _, s_a = run_lorenz((1.0, 1.0, 25.0), 30.0)
        _, s_b = run_lorenz((1.0 + delta0, 1.0, 25.0), 30.0)
        sep_final = np.linalg.norm(s_a[:, -1] - s_b[:, -1])
        print(f"separation grew from {delta0:.0e} to {sep_final:.3f}")
        assert sep_final > 1.0, "nearby trajectories failed to diverge"

        _plot(s_c, show_plot)
        print("-- all assertions passed --")


def _plot(s, show_plot=False):
        try:
                import matplotlib
                if not show_plot:
                        matplotlib.use("Agg")
                import matplotlib.pyplot as plt

        except ImportError:
                return

        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(projection="3d")
        ax.plot(s[0], s[1], s[2], lw=0.4)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.set_title("Lorenz attractor (sigma=10, rho=28, beta=8/3)")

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
