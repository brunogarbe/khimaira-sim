"""
Example 02 -- Thermal runaway: three steady states, and half a degree
=====================================================================

# THE MODEL
    One jacketed CSTR, `A -> B`, exothermic, at a single operating point:

        feed        10 L/s of 1 kmol/m^3 at 350 K
        reactor     100 L
        jacket      UA = 2 kW/K at 280 K

    Two states -- concentration and temperature -- and a positive
    feedback loop between them: the Arrhenius rate rises with
    temperature, and the reaction heats what it is reacting in.

# WHY IT MATTERS
    Whether that loop settles or runs away is not decided by the
    reaction. It is decided by whether the jacket can carry heat off
    faster than the reaction makes it, and the honest way to see that is
    to plot the two against each other:

        generated  Q_gen(T) = dH k(T) Ca_ss(T)     S-shaped, exponential
                                                   then starved of feed
        removed    Q_rem(T) = rho cp (q/V)(T - Tf) + UA (T - Tj) / V
                                                   a straight line

    A curve and a line can cross three times, and here they do: a cold
    state at 320 K converting 2% of the feed, an ignited one at 430 K
    converting 98%, and one between them at 358 K that the reactor can
    sit on but never stay on.

    The practical consequence is the whole subject: **the same reactor,
    same feed, same cooling, ends up in one of two completely different
    places depending on where it started**, and the boundary between them
    is sharp. Charge it at 351.4 K and it quenches; charge it at 351.5 K
    and it runs to 430 K.

    And the cold state is not permanent. Raise the jacket from 280 K to
    310 K -- cooling water on a warm day -- and the cold and unstable
    states merge and vanish. Above that there is nowhere to sit but the
    ignited branch, whatever the operator does.

# HOW IT IS SOLVED
    The steady states come from a root search on `Q_gen - Q_rem`; the
    trajectories are ordinary runs of the same block. Nothing here needs
    a special solver -- the difficulty is in the physics, not the
    numerics.

# VERIFICATION
    1. The adiabatic temperature rise, `dH Caf / (rho cp)`, is about
       209 K. That single number is what makes this reaction dangerous,
       and it is the sanity check on the units: `heat_of_reaction` is
       J/kmol, so a J/mol literature value would give 0.2 K and a reactor
       that cannot run away at all.
    2. The root search finds exactly three steady states, and each one
       makes both balances close.
    3. Integrated from the cold state the reactor stays there; from the
       hot one likewise. Started ON the middle state it leaves, in
       whichever direction it is nudged -- which is what unstable means.
    4. The ignition threshold, found by bisection, separates quench from
       runaway to better than a hundredth of a kelvin.
    5. Between a 300 K and a 310 K jacket the number of steady states
       drops from three to one.
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim import Constant, Simulator, System
from khimsim.process import Reactor

# ---- the operating point --------------------------------------------------
FLOW = 1.0e-2  # m^3/s
FEED_CONC = 1.0  # kmol/m^3
FEED_TEMP = 350.0  # K
JACKET = 280.0  # K
UA = 2.0e3  # W/K
VOLUME = 0.1  # m^3

T_FINAL = 300.0


def reference():
    """A Reactor built only to read its constants off."""
    return Reactor(volume=VOLUME, UA=UA)


def heat_generated(temperature, block):
    """`dH k(T) Ca_ss(T)` per unit volume, W/m^3.

    `Ca_ss` is the concentration the mass balance would settle at for
    this temperature, so the curve is the heat release along the locus of
    steady states rather than at a fixed composition. That is what makes
    it S-shaped: exponential in T while there is feed to burn, flat once
    the reaction is limited by how fast feed arrives.
    """
    rate_constant = block.rate_constant(temperature)
    residence = FLOW / block.volume
    concentration = residence * FEED_CONC / (residence + rate_constant)
    return block.heat_of_reaction * rate_constant * concentration


def heat_removed(temperature, block, jacket=JACKET):
    """Sensible heat carried out by the feed, plus the jacket duty."""
    residence = FLOW / block.volume
    capacity = block.density * block.specific_heat
    return (
        capacity * residence * (temperature - FEED_TEMP)
        + UA * (temperature - jacket) / block.volume
    )


def steady_states(block, jacket=JACKET, span=(280.0, 700.0), samples=20000):
    """Every T where generation meets removal."""
    from scipy.optimize import brentq

    def imbalance(temperature):
        return heat_generated(temperature, block) - heat_removed(
            temperature, block, jacket
        )

    grid = np.linspace(*span, samples)
    values = np.array([imbalance(t) for t in grid])
    crossings = np.nonzero(values[:-1] * values[1:] < 0.0)[0]
    return [brentq(imbalance, grid[i], grid[i + 1]) for i in crossings]


def steady_concentration(temperature, block):
    residence = FLOW / block.volume
    return residence * FEED_CONC / (residence + block.rate_constant(temperature))


def run(
    initial_temperature, initial_concentration=FEED_CONC, t_final=T_FINAL, jacket=JACKET
):
    s = System()
    reactor = s.add(
        Reactor(
            volume=VOLUME,
            UA=UA,
            Ca0=initial_concentration,
            T0=initial_temperature,
            name="cstr",
        )
    )
    for port, value in enumerate((FLOW, FEED_CONC, FEED_TEMP, jacket)):
        source = s.add(Constant(value, name=f"u{port}"))
        s.connect(source, 0, reactor, port)
    s.compile()
    result = Simulator(s).run(t_start=0.0, t_final=t_final)
    return result, np.asarray(result[reactor])


def create_system_and_simulate(show_plot=False):
    block = reference()

    # ---- 1. is this reaction dangerous at all? -----------------------------
    capacity = block.density * block.specific_heat
    adiabatic = block.heat_of_reaction * FEED_CONC / capacity
    print("1. the number that decides whether any of this matters")
    print(
        f"   heat of reaction   {block.heat_of_reaction:.1e} J/kmol "
        f"(= {block.heat_of_reaction / 1e6:.0f} kJ/mol, how a table reports it)"
    )
    print(f"   adiabatic rise     dH Caf / (rho cp) = {adiabatic:.1f} K")
    assert 20.0 < adiabatic < 2000.0, (
        f"{adiabatic:.3g} K is not an exothermic reaction -- heat_of_reaction "
        f"is J/kmol, and a J/mol value is 1000x too small"
    )

    # ---- 2. a curve and a line, crossing three times -----------------------
    states = steady_states(block)
    print("\n2. where heat generated meets heat removed")
    for temperature in states:
        conversion = 1.0 - steady_concentration(temperature, block) / FEED_CONC
        print(f"   T = {temperature:6.1f} K   conversion {conversion:6.1%}")
    assert len(states) == 3, f"expected three steady states, found {len(states)}"
    cold, middle, hot = states

    # ---- 3. two of them are stable -----------------------------------------
    print("\n3. integrated from each, and from just either side of the middle")
    trajectories = {}
    for label, T0, Ca0 in (
        ("cold  start 300 K", 300.0, FEED_CONC),
        ("hot   start 500 K", 500.0, FEED_CONC),
        (
            "on the middle -0.5 K",
            middle - 0.5,
            steady_concentration(middle - 0.5, block),
        ),
        (
            "on the middle +0.5 K",
            middle + 0.5,
            steady_concentration(middle + 0.5, block),
        ),
    ):
        result, y = run(T0, Ca0)
        trajectories[label] = (result.t, y)
        print(f"   {label:22} -> {y[1][-1]:6.1f} K   (conversion {y[2][-1]:.3f})")

    assert abs(trajectories["cold  start 300 K"][1][1][-1] - cold) < 1.0
    assert abs(trajectories["hot   start 500 K"][1][1][-1] - hot) < 1.0
    below = trajectories["on the middle -0.5 K"][1][1][-1]
    above = trajectories["on the middle +0.5 K"][1][1][-1]
    assert abs(below - cold) < 1.0 and abs(above - hot) < 1.0, (
        f"the middle state should be unstable: -0.5 K went to {below:.1f}, "
        f"+0.5 K to {above:.1f}"
    )

    # ---- 4. how sharp is the boundary? -------------------------------------
    low, high = cold, middle
    for _ in range(16):
        probe = 0.5 * (low + high)
        if run(probe, FEED_CONC, t_final=200.0)[1][1][-1] > 0.5 * (middle + hot):
            high = probe
        else:
            low = probe
    print("\n4. the ignition threshold, with a full-strength charge")
    print(f"   quenches below {low:.3f} K, runs away above {high:.3f} K")
    print(
        f"   the two outcomes are {hot - cold:.0f} K apart; the boundary between "
        f"them is {high - low:.4f} K wide"
    )
    assert high - low < 0.01

    # ---- 5. and the cold state is not permanent ----------------------------
    print("\n5. warming the jacket removes the choice")
    counts = []
    for jacket in (280.0, 290.0, 300.0, 310.0, 320.0):
        found = steady_states(block, jacket=jacket)
        counts.append((jacket, found))
        print(
            f"   jacket {jacket:5.0f} K -> {len(found)} steady state(s): "
            f"{', '.join(f'{t:.0f}' for t in found)} K"
        )
    assert len(counts[0][1]) == 3 and len(counts[-1][1]) == 1, (
        "the cold branch should vanish as the jacket warms"
    )

    _plot(block, states, trajectories, counts, show_plot=show_plot)
    return states, trajectories


def _plot(block, states, trajectories, counts, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not available -- skipping the plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.suptitle("A CSTR with three steady states: generation, trajectories, ignition")

    # 1 -- the van Heerden diagram
    ax = axes[0]
    grid = np.linspace(290.0, 520.0, 600)
    ax.plot(
        grid,
        [heat_generated(t, block) / 1e6 for t in grid],
        lw=2.2,
        label="heat generated",
    )
    ax.plot(
        grid, [heat_removed(t, block) / 1e6 for t in grid], lw=2.2, label="heat removed"
    )
    for temperature in states:
        ax.plot(temperature, heat_removed(temperature, block) / 1e6, "ko", ms=6)
    ax.set_xlabel("reactor temperature [K]")
    ax.set_ylabel("heat [MW/m^3]")
    ax.set_title("1. a curve and a line cross\nthree times", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 2 -- the trajectories
    ax = axes[1]
    for label, (times, y) in trajectories.items():
        ax.plot(times, y[1], lw=1.9, label=label)
    for temperature in states:
        ax.axhline(temperature, color="0.75", lw=0.8, ls=":")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("temperature [K]")
    ax.set_title("2. half a degree apart,\n110 K apart at the end", fontsize=9)
    ax.legend(fontsize=7)

    # 3 -- steady states against jacket temperature
    ax = axes[2]
    for jacket, found in counts:
        ax.plot(
            [jacket] * len(found),
            found,
            "o",
            ms=7,
            color="tab:red" if len(found) == 1 else "tab:blue",
        )
    ax.set_xlabel("jacket temperature [K]")
    ax.set_ylabel("steady-state temperature [K]")
    ax.set_title("3. blue: a choice of three.\nred: only the hot one left", fontsize=9)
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
