"""
Example -- what the burner's missing dissociation actually costs
================================================================

# THE MODEL
    `khimsim.propulsion.Burner` releases heat through an efficiency and a
    lower heating value, and balances SENSIBLE enthalpy about a datum:

        W_out (h_out(Tt_out) - h_out(T0))
            = W_in (h_in(Tt_in) - h_in(T0)) + Wf LHV eta

    Its docstring says, plainly, "flame temperature is not modelled --
    the correlation has no dissociation". This example turns that
    sentence into a number.

# WHY IT MATTERS
    Above about 2000 K the products of combustion start to come apart --
    CO2 back to CO, H2O to OH and H2 -- and every bond that breaks
    absorbs energy that would otherwise be temperature. A model that
    burns everything to CO2 and H2O therefore runs HOT, and the error
    grows very fast with fuel-air ratio.

    Whether that matters depends entirely on where the burner is
    operated, and "it depends" is not a useful answer to give someone
    sizing a combustor. So it is measured.

# HOW IT IS SOLVED
    Three temperatures for the same reactants, not two, because two
    would confound the two separate reasons the answers differ.

    1. `Burner`, given the heating value Cantera computes for the same
       fuel, so the energy released is identical by construction.
    2. Cantera with the composition FROZEN at complete combustion --
       every carbon to CO2, every hydrogen to H2O. No dissociation is
       possible, so this differs from (1) only in gas properties.
    3. Cantera at chemical EQUILIBRIUM, which is free to dissociate.

    (1) minus (2) is the property correlation. (2) minus (3) is the
    dissociation, alone.

    The fuel is n-dodecane, the usual Jet-A surrogate, because Cantera
    ships a mechanism for it and khimsim's Walsh & Fletcher products
    correlation is fitted for a kerosene of similar hydrogen-to-carbon
    ratio. Its heating value is read out of Cantera rather than assumed.

# VERIFICATION
    * the two engines agree on temperature to about 1% wherever the
      correlation is valid, which checks the energy balance itself
    * dissociation is worth under 0.1% of the exit temperature at any
      fuel-air ratio a gas turbine actually runs at, so the omission is
      justified rather than merely admitted
    * it grows to more than a hundred kelvin approaching stoichiometric,
      so the effect is real and the model does have a limit
    * that limit is guarded anyway: the correlation stops at 2200 K, and
      `Burner` saturates there rather than extrapolating
"""

import argparse
from pathlib import Path

import numpy as np

from khimsim.propulsion import Burner
from khimsim.thermo import DRY_AIR, total_from_pT

MECH = "nDodecane_Reitz.yaml"
FUEL = "c12h26"
AIR = "o2:1, n2:3.76"
#: C12H26 + 18.5 O2 -> 12 CO2 + 13 H2O
O2_PER_FUEL, CO2_PER_FUEL, H2O_PER_FUEL = 18.5, 12, 13

PRESSURE = 20e5
TT_IN = 800.0  # a compressor exit, roughly
DATUM = 298.15
#: where a gas turbine actually lives, and where it does not
CRUISE = (0.015, 0.030)
SWEEP = (0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.060, 0.066)


def _reference():
    try:
        import cantera as ct
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "this example measures khimsim's burner against Cantera "
            "equilibrium: uv sync --extra validation"
        ) from exc
    return ct


def heating_value(ct, gas):
    """The LOWER heating value, straight out of the formation enthalpies:
    reactants minus products at the datum, water left as vapour."""
    gas.TP = DATUM, ct.one_atm
    enthalpy = gas.standard_enthalpies_RT * ct.gas_constant * DATUM  # J/kmol
    index = gas.species_index
    released = (
        enthalpy[index(FUEL)]
        + O2_PER_FUEL * enthalpy[index("o2")]
        - CO2_PER_FUEL * enthalpy[index("co2")]
        - H2O_PER_FUEL * enthalpy[index("h2o")]
    )
    return released / gas.molecular_weights[index(FUEL)]


def moles_per_kg_air(gas, far):
    """(fuel, O2, N2) in kmol, for one kilogram of air plus `far` of fuel."""
    index = gas.species_index
    gas.TPX = TT_IN, PRESSURE, AIR
    return (
        far / gas.molecular_weights[index(FUEL)],
        gas.Y[index("o2")] / gas.molecular_weights[index("o2")],
        gas.Y[index("n2")] / gas.molecular_weights[index("n2")],
    )


def mixture_enthalpy(gas, far):
    """J/kg of the charge: air arrives hot, fuel arrives at the datum --
    which is the assumption hiding inside `Wf * LHV`."""
    gas.TPX = TT_IN, PRESSURE, AIR
    air = gas.enthalpy_mass
    gas.TPX = DATUM, PRESSURE, f"{FUEL}:1"
    fuel = gas.enthalpy_mass
    return (air + far * fuel) / (1.0 + far)


def temperatures(ct, gas, far):
    """(frozen at complete combustion, free to dissociate)."""
    enthalpy = mixture_enthalpy(gas, far)
    fuel, oxygen, nitrogen = moles_per_kg_air(gas, far)
    spare = oxygen - O2_PER_FUEL * fuel
    assert spare > 0.0, f"FAR {far} is rich of stoichiometric"

    gas.TPX = (
        TT_IN,
        PRESSURE,
        {
            "co2": CO2_PER_FUEL * fuel,
            "h2o": H2O_PER_FUEL * fuel,
            "o2": spare,
            "n2": nitrogen,
        },
    )
    gas.HP = enthalpy, PRESSURE
    frozen = gas.T

    gas.TPX = TT_IN, PRESSURE, {FUEL: fuel, "o2": oxygen, "n2": nitrogen}
    gas.HP = enthalpy, PRESSURE
    gas.equilibrate("HP")
    return frozen, gas.T


def create_system_and_simulate(show_plot=False):
    ct = _reference()
    gas = ct.Solution(MECH)
    lhv = heating_value(ct, gas)

    print(
        f"Cantera {ct.__version__}, n-dodecane LHV {lhv / 1e6:.4f} MJ/kg "
        f"(khimsim's kerosene default is 43.031)"
    )
    print(
        f"air in at {TT_IN:.0f} K and {PRESSURE / 1e5:.0f} bar; the Walsh & "
        f"Fletcher correlation is fitted to {DRY_AIR.T_max:.0f} K\n"
    )

    # the same heating value on both sides, so nothing here is about how
    # much energy went in -- only about where it went
    burner = Burner(efficiency=1.0, dp_frac=0.0, lhv=lhv, t_max=4000.0)

    print(
        f"{'FAR':>7}{'khimsim':>10}{'frozen':>10}{'equilib':>10}"
        f"{'properties':>12}{'dissociation':>14}"
    )
    rows = []
    for far in SWEEP:
        inlet = total_from_pT(PRESSURE, TT_IN, w=1.0)
        ours = burner.output(0.0, [inlet.w, inlet.Tt, inlet.pt, inlet.far, far])[1]
        frozen, equilibrium = temperatures(ct, gas, far)
        rows.append((far, ours, frozen, equilibrium))
        print(
            f"{far:7.3f}{ours:10.2f}{frozen:10.2f}{equilibrium:10.2f}"
            f"{ours - frozen:12.2f}{frozen - equilibrium:14.2f}"
        )

    rows = np.array(rows)
    far, ours, frozen, equilibrium = rows.T
    properties = ours - frozen
    dissociation = frozen - equilibrium

    # ---- 1. the energy balance itself --------------------------------------
    assert np.all(np.abs(properties) / frozen < 0.02), (
        "the burner and a real gas calculation disagree by more than 2% on "
        "temperature, which is too much to be property correlations"
    )
    cruise = (far >= CRUISE[0]) & (far <= CRUISE[1])
    assert np.all(np.abs(properties[cruise]) / frozen[cruise] < 0.01)
    print(
        f"\nenergy balance: within {100 * np.max(np.abs(properties) / frozen):.2f}% "
        f"of a real-gas calculation across the sweep, "
        f"{100 * np.max(np.abs(properties[cruise]) / frozen[cruise]):.2f}% at cruise"
    )

    # ---- 2. what the omission costs where the engine runs ------------------
    # stated relative to the temperature, because a kelvin means something
    # different at 1300 K and at 2700 K -- and because an absolute
    # threshold placed at the edge of the band is a threshold about the
    # band, not about the physics
    share = np.max(dissociation[cruise] / equilibrium[cruise])
    print(
        f"dissociation at FAR {CRUISE[0]}-{CRUISE[1]}: at most "
        f"{np.max(dissociation[cruise]):.2f} K, {100 * share:.3f}% of the "
        f"exit temperature"
    )
    assert share < 1e-3, (
        "dissociation is no longer negligible in the operating range, so the "
        "burner's docstring is making a claim that is no longer true"
    )

    # ---- 3. and that it is a real effect, not an absent one ----------------
    assert dissociation[-1] > 100.0, (
        "no dissociation even near stoichiometric: the mechanism is probably "
        "not free to make CO and OH, and this example is measuring nothing"
    )
    assert np.all(np.diff(dissociation) >= -1e-9), "it must grow with FAR"
    print(
        f"dissociation near stoichiometric (FAR {far[-1]:.3f}): "
        f"{dissociation[-1]:.1f} K"
    )

    # ---- 4. the guard that stops it mattering anyway -----------------------
    guarded = Burner(efficiency=1.0, dp_frac=0.0, lhv=lhv)  # default t_max
    inlet = total_from_pT(PRESSURE, TT_IN, w=1.0)
    hot = guarded.output(0.0, [inlet.w, inlet.Tt, inlet.pt, inlet.far, 0.060])[1]
    print(
        f"\nwith the default ceiling, FAR 0.060 saturates at {hot:.1f} K "
        f"rather than reporting {rows[-2, 1]:.0f} K"
    )
    assert hot == np.clip(hot, 0.0, DRY_AIR.T_max + 1e-6)
    assert hot < rows[-2, 1], "the ceiling should have engaged"

    _plot(far, ours, frozen, equilibrium, show_plot)
    print("\n-- all assertions passed --")


def _plot(far, ours, frozen, equilibrium, show_plot=False):
    try:
        import matplotlib

        if not show_plot:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    axes[0].plot(far, ours, "o-", label="khimsim Burner")
    axes[0].plot(far, frozen, "s--", label="Cantera, no dissociation")
    axes[0].plot(far, equilibrium, "^-", label="Cantera, equilibrium")
    axes[0].axhline(
        DRY_AIR.T_max,
        color="grey",
        ls=":",
        lw=1,
        label=f"correlation limit {DRY_AIR.T_max:.0f} K",
    )
    axes[0].axvspan(*CRUISE, color="tab:green", alpha=0.12, label="gas turbine range")
    axes[0].set_xlabel("fuel-air ratio")
    axes[0].set_ylabel("exit total temperature [K]")
    axes[0].legend(fontsize=8)

    axes[1].semilogy(
        far, np.maximum(frozen - equilibrium, 1e-4), "^-", label="dissociation"
    )
    axes[1].semilogy(far, np.abs(ours - frozen), "o--", label="property correlation")
    axes[1].axvspan(*CRUISE, color="tab:green", alpha=0.12)
    axes[1].axhline(1.0, color="grey", ls=":", lw=1, label="1 K")
    axes[1].set_xlabel("fuel-air ratio")
    axes[1].set_ylabel("temperature error [K]")
    axes[1].set_title("the two reasons the answers differ")
    axes[1].legend(fontsize=8)

    if show_plot:
        plt.show()
    else:
        image_file = Path(__file__).resolve().with_suffix(".png")
        plt.savefig(image_file, dpi=110)
        print(f"plot saved: {image_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Khimaira Simulator Example")
    parser.add_argument("--show", action="store_true", help="Enable gui plot.")
    args = parser.parse_args()
    create_system_and_simulate(show_plot=args.show)
