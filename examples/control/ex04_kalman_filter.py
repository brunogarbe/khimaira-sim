"""
Example 04 -- A Kalman filter, and what Q/R actually buys
=========================================================

# THE MODEL
    A damped oscillator whose POSITION is measured, badly, on a 20 Hz
    clock, and whose velocity is never measured at all:

        [plant] --> [noisy sampler] --> [KalmanFilter] --> x_hat

        x'' + 2 zeta w x' + w^2 x = 0        w = 2 rad/s, zeta = 0.1
        y[k] = x(t_k) + v[k]                 v ~ N(0, 0.25^2)

    The plant runs in continuous time and the estimator on a clock, which
    is the usual arrangement: a real filter is code on a processor
    watching an analogue world.

# WHY IT MATTERS
    The obvious value of a filter is smoothing -- the estimate is
    quieter than the measurement. The real value is the second state.
    **Velocity is never measured here, and comes out to a tenth of its
    own amplitude**, because the model says how position and velocity are
    related and the filter is entitled to use that.

    `Q` and `R` are the whole design, and the useful way to read `Q` is
    not "process noise" but **the admission that your model is wrong**.
    Verification 4 shows why: with an EXACT model the best `Q` is the
    smallest one tried, monotonically -- there is no model error to
    absorb, so trusting the model completely is optimal and any `Q` above
    zero is a self-inflicted wound. Put the plant 10% away from the model
    the filter was given and an interior optimum appears, because now
    `Q` is buying something real.

    That is the opposite of the usual telling, where `Q` is tuned against
    measurement noise. `R` handles the noise. `Q` handles being wrong.

# HOW IT IS SOLVED
    `KalmanFilter` takes DISCRETE `A, B, C` matching the sample period,
    so the continuous plant is discretized once with
    `scipy.signal.cont2discrete` before the filter is built. That is the
    same warning `khimsim.discrete` gives about every block in it: the
    matrices are not the continuous ones.

    `NoisyMeasurement` below is a clocked block written to the contract
    in `Block`'s docstring -- bind to the clock, keep the state on
    `self`, no `u` in `output()`.

# VERIFICATION
    1. The estimate's position error is far smaller than the measurement
       noise it was built from.
    2. Velocity, which no sensor sees, is estimated to a small fraction
       of its own RMS amplitude.
    3. The error covariance `P` converges -- the filter settles into a
       steady gain rather than wandering.
    4. Two sweeps of `Q`. Against an exact model the error rises
       monotonically with `Q` -- smallest is best. Against a plant 10%
       off the filter's model, the best `Q` is INTERIOR: too small and
       the filter believes a model that is wrong, too large and it
       chases the noise.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import cont2discrete

from khimsim import (
    Block,
    Constant,
    PeriodicClock,
    Simulator,
    StateSpace,
    System,
)
from khimsim.control import KalmanFilter

OMEGA = 2.0  # rad/s
ZETA = 0.10  # lightly damped, so there is something to track
TS = 0.05  # s, the estimator's clock -- 20 Hz
NOISE = 0.25  # measurement standard deviation
T_FINAL = 12.0
SETTLED = 2.0  # ignore the filter's initial transient in the statistics
Q_SWEEP = (1e-8, 1e-6, 1e-4, 1e-2, 1e0)
PLANT_MISMATCH = 1.10  # the plant's frequency, as a fraction of the model's
Q_NOMINAL = 1e-4

CONTINUOUS_A = np.array([[0.0, 1.0], [-(OMEGA**2), -2.0 * ZETA * OMEGA]])
CONTINUOUS_B = np.array([[0.0], [1.0]])
MEASURE = np.array([[1.0, 0.0]])  # position only


class NoisyMeasurement(Block):
    """Samples its input on the clock and adds Gaussian noise.

    A sensor, in other words: it sees the analogue world only at tick
    instants and it sees it imperfectly. Written to the clocked-block
    contract -- bound to its clock, state on `self`, and `output()` takes
    no `u`, so it has no direct feedthrough.
    """

    def __init__(self, sigma, seed, clock, name=None):
        self.sigma = float(sigma)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.clock = clock
        super().__init__(
            num_inputs=1,
            num_outputs=1,
            num_discrete=1,
            clock=clock,
            name=name,
            inputs=[("truth", None)],
            outputs=[("y", None)],
            discrete=[("y", None)],
        )
        self.clock.bind(self)
        self.xd0 = np.zeros(1)
        self.xd = np.copy(self.xd0)

    def initialize(self):
        super().initialize()
        self.rng = np.random.default_rng(self.seed)
        self.xd = np.copy(self.xd0)

    def update(self, t, u):
        self.xd = np.array([float(u[0]) + self.rng.normal(0.0, self.sigma)])

    def output(self, t):
        return np.copy(self.xd)


def discrete_model():
    """The plant as the filter has to be given it: already discretized."""
    a_d, b_d, c_d, _, _ = cont2discrete(
        (CONTINUOUS_A, CONTINUOUS_B, MEASURE, np.zeros((1, 1))), TS
    )
    return a_d, b_d, c_d


def estimator(process_noise=Q_NOMINAL, seed=0, plant_scale=1.0):
    """Plant, sensor and filter, on one clock.

    `plant_scale` moves the PLANT's natural frequency away from the one
    the filter was given, without telling the filter. That is model
    error, and it is what `Q` exists to absorb.
    """
    a_d, b_d, c_d = discrete_model()
    omega = OMEGA * plant_scale
    plant_a = np.array([[0.0, 1.0], [-(omega**2), -2.0 * ZETA * omega]])
    clock = PeriodicClock(period=TS)
    s = System()
    plant = s.add(
        StateSpace(
            plant_a,
            CONTINUOUS_B,
            np.eye(2),
            np.zeros((2, 1)),
            x0=[1.0, 0.0],
            name="plant",
        )
    )
    drive = s.add(Constant(0.0, name="u"))
    sensor = s.add(NoisyMeasurement(NOISE, seed, clock, name="sensor"))
    filt = s.add(
        KalmanFilter(
            a_d,
            b_d,
            c_d,
            Q=np.eye(2) * process_noise,
            R=np.array([[NOISE**2]]),
            clock=clock,
            x0=[0.0, 0.0],
            name="kalman",
        )
    )
    s.connect(drive, 0, plant, 0)
    s.connect(plant, 0, sensor, 0)
    s.connect(drive, 0, filt, 0)
    s.connect(sensor, 0, filt, 1)
    s.compile()

    result = Simulator(s).run(t_start=0.0, t_final=T_FINAL, dt_max=TS / 2.0)
    return result, plant, sensor, filt


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def create_system_and_simulate(show_plot=False):
    result, plant, sensor, filt = estimator()
    truth = np.asarray(result[plant])
    estimate = np.asarray(result[filt])
    measured = np.asarray(result[sensor]).ravel()
    settled = result.t > SETTLED

    # ---- 1. quieter than what it was built from ----------------------------
    raw = rms(measured[settled] - truth[0][settled])
    filtered = rms(estimate[0][settled] - truth[0][settled])
    print("1. position: the measurement, and the estimate made from it")
    print(f"   measurement RMS error {raw:.4f}  (the sensor's sigma is {NOISE})")
    print(f"   estimate    RMS error {filtered:.4f}   -> {raw / filtered:.1f}x better")
    assert filtered < raw / 3.0, "the filter should beat its own measurement"

    # ---- 2. the state nobody measured --------------------------------------
    velocity_error = rms(estimate[1][settled] - truth[1][settled])
    velocity_signal = rms(truth[1][settled])
    print("\n2. velocity, which no sensor ever sees")
    print(
        f"   signal RMS {velocity_signal:.4f}, estimate RMS error {velocity_error:.4f}"
    )
    print(
        f"   -> recovered to {velocity_error / velocity_signal:.1%} of its own "
        f"amplitude, from position measurements alone"
    )
    assert velocity_error < 0.25 * velocity_signal

    # ---- 3. the covariance settles -----------------------------------------
    trace = float(np.trace(filt.P))
    print("\n3. the error covariance converges")
    print(f"   trace(P) after {T_FINAL:.0f} s = {trace:.6f}")
    print(
        f"   steady-state position std {np.sqrt(filt.P[0, 0]):.4f} "
        f"vs the sensor's {NOISE}"
    )
    assert trace < 0.1, f"P did not settle: trace {trace:.4g}"
    assert np.sqrt(filt.P[0, 0]) < NOISE

    # ---- 4. the trade-off, swept twice -------------------------------------
    print("\n4. sweeping Q, against a model that is right and one that is not")
    sweeps = {}
    for label, scale in (
        ("exact model", 1.0),
        (f"plant {PLANT_MISMATCH:.0%} of the model", PLANT_MISMATCH),
    ):
        errors = []
        for process_noise in Q_SWEEP:
            run, run_plant, _, run_filt = estimator(
                process_noise=process_noise, plant_scale=scale
            )
            run_truth = np.asarray(run[run_plant])
            run_est = np.asarray(run[run_filt])
            window = run.t > SETTLED
            errors.append(rms(run_est[0][window] - run_truth[0][window]))
        sweeps[label] = errors
        best = int(np.argmin(errors))
        print(f"   {label}:")
        for process_noise, error in zip(Q_SWEEP, errors):
            mark = "   <- best" if error == errors[best] else ""
            print(f"      Q={process_noise:8.0e}   RMS {error:.4f}{mark}")

    exact = sweeps["exact model"]
    wrong = sweeps[f"plant {PLANT_MISMATCH:.0%} of the model"]
    assert int(np.argmin(exact)) == 0, (
        f"with an exact model the smallest Q should win, got {exact}"
    )
    interior = int(np.argmin(wrong))
    assert 0 < interior < len(wrong) - 1, (
        f"with a wrong model the best Q should be interior, got {wrong}"
    )
    print(
        f"   -> exact model: smallest Q wins. Wrong model: best at "
        f"Q = {Q_SWEEP[interior]:.0e}."
    )
    print("      Q is not tuned against noise. R does that. Q pays for being wrong.")

    _plot(result, truth, estimate, measured, sweeps, show_plot=show_plot)
    return sweeps


def _plot(result, truth, estimate, measured, sweeps, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not available -- skipping the plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    fig.suptitle("A Kalman filter: quieter than its measurement, and one state richer")

    ax = axes[0]
    ax.plot(result.t, measured, ".", ms=2, alpha=0.4, label="measurement")
    ax.plot(result.t, truth[0], "k-", lw=2, label="truth")
    ax.plot(result.t, estimate[0], lw=1.5, label="estimate")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("position")
    ax.set_title("1. position", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(result.t, truth[1], "k-", lw=2, label="truth")
    ax.plot(result.t, estimate[1], lw=1.5, label="estimate")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("velocity")
    ax.set_title("2. velocity -- never measured", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[2]
    for label, errors in sweeps.items():
        ax.loglog(Q_SWEEP, errors, "o-", lw=2, label=label)
    ax.legend(fontsize=7)
    ax.set_xlabel("process noise Q")
    ax.set_ylabel("position RMS error")
    ax.set_title(
        "3. an interior optimum only exists\nwhen the model is wrong", fontsize=9
    )
    ax.grid(alpha=0.3, which="both")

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
