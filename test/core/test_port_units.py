"""
Port units: a closed vocabulary, because spelling *is* the semantics.

`Connection.__post_init__` warns when the unit on an output does not
equal the unit on the input it feeds, and it does that by comparing the
two strings exactly. That is a deliberate design -- see below for what
the alternative costs -- but it has one failure mode: two spellings of
the same unit read as a mismatch, and a perfectly correct connection
warns. That is worse than no check at all, because a warning nobody
believes is a warning nobody reads.

It had already happened three times. `driveline` and `astro` wrote
torque as `N*m`, `aerospace`, `manipulator` and `vehicle` wrote `Nm`,
and `propulsion` wrote `N m` -- so wiring a gearbox into a wheel, the
most ordinary powertrain connection there is, warned about units that
were identical.

Why not a units library
-----------------------
The obvious fix is to parse the strings with `pint` and compare
dimensions instead. Measured against this library's actual vocabulary,
that is worse:

    'pu'   -> picounified_atomic_mass_unit   (1.7e-39 kg)
    'Nm'   -> number_meter                   (1000 m/kg)
    'lbs'  -> pound, a MASS, where every use here means pounds force
    'R'    -> the molar gas constant, not degrees Rankine

Four of the most common strings in the library parse to confident
nonsense rather than failing. And dimensional comparison would *erase* a
distinction the string check gets right: `rpm` and `rad/s` and `deg/s`
all reduce to 1/[time], so pint would pass a connection that is missing
a factor of 2 pi / 60 -- a real bug this check currently catches.

So the vocabulary stays a closed set of strings, and this test is what
keeps it closed. Adding a unit means adding it here, which is the moment
to check whether the library already spells it another way.
"""

import ast
import collections
import pathlib
import warnings

import pytest

import blocksim

SOURCE = pathlib.Path(blocksim.__file__).parent

#: keywords whose value is a list of (name, unit) port specifications
PORT_KEYWORDS = {"inputs", "outputs", "states", "discrete"}

#: Every unit string any port in the library is allowed to declare.
#: One spelling per unit -- `*` for products, `^` for powers, `/` for
#: division, SI symbols as written. `None` is always allowed and means
#: "not a physical quantity"; it is not a string and never reaches here.
VOCABULARY = frozenset(
    {
        # dimensionless and counted
        "%",
        "pu",  # per unit, the power-systems convention: not a physical unit
        "rad",
        "deg",
        # SI base and derived
        "s",
        "m",
        "kg",
        "A",
        "K",
        "J",
        "N",
        "W",
        "V",
        "Pa",
        "Wb",
        "degC",
        # compounds
        "J/kg",
        "kg/m^3",
        "kg/s",
        "m/s",
        "m/s^2",
        "m^2/s",
        "m^3",
        "m^3/s",
        "N*m",
        "N*m*s",
        "rad/s",
        "rpm",
        "kmol/s",
        "kmol/m^3",
        "kmol/(m^3*s)",
        # imperial, for the decks that are published in it
        "ft",
        "ft/s",
        "lbs",
        "lbs*ft",
        "lbs/ft^2",
    }
)


def declared_units():
    """{unit string: {module names}} over every port spec in the library.

    Only tuples that are elements of a list literal count. A port spec is
    written `inputs=[("tau", "N*m"), ...]`, so anything else that happens
    to be a two-string tuple nearby -- the iterable of a comprehension,
    for instance -- is not a port and must not be collected.
    """
    found = collections.defaultdict(set)
    for path in sorted(SOURCE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.keyword) or node.arg not in PORT_KEYWORDS:
                continue
            for element in ast.walk(node.value):
                if not isinstance(element, ast.List):
                    continue
                for item in element.elts:
                    if not (isinstance(item, ast.Tuple) and len(item.elts) == 2):
                        continue
                    unit = item.elts[1]
                    if isinstance(unit, ast.Constant) and isinstance(unit.value, str):
                        found[unit.value].add(path.name)
    return found


def test_the_scan_finds_the_ports_that_are_there():
    """A guard on the guard: if the extraction silently stopped matching,
    every other test in this file would pass by finding nothing."""
    units = declared_units()
    assert sum(len(v) for v in units.values()) > 50
    assert "N*m" in units and "rad/s" in units and "Pa" in units


def test_every_declared_unit_is_in_the_vocabulary():
    unknown = {u: sorted(m) for u, m in declared_units().items() if u not in VOCABULARY}
    assert not unknown, (
        f"unit string(s) not in the vocabulary: {unknown}. Add them to "
        f"VOCABULARY -- but first check whether this library already spells "
        f"that unit another way, because the connection check compares the "
        f"strings exactly and two spellings read as a mismatch."
    )


@pytest.mark.parametrize("alias", ["Nm", "N m", "N.m", "newton*meter"])
def test_torque_has_exactly_one_spelling(alias):
    """The one that actually happened, kept from happening again."""
    assert alias not in declared_units()


def test_a_gearbox_wires_into_a_wheel_without_complaining():
    """The connection the three spellings used to break: driveline torque
    into a vehicle wheel. Nothing about it is unusual, which is exactly
    why a spurious warning here would be corrosive."""
    from blocksim import System
    from blocksim.driveline import TorsionalSpring
    from blocksim.vehicle import Wheel

    system = System()
    shaft = system.add(TorsionalSpring(name="shaft"))
    wheel = system.add(Wheel(name="wheel"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        system.connect(shaft, 0, wheel, 0)  # torque [N*m] -> tau_drive [N*m]
    assert [str(w.message) for w in caught] == []


def test_a_real_mismatch_still_warns():
    """The check has to keep catching what it is for: rpm into rad/s is a
    missing factor of 2 pi / 60, and a dimensional comparison would let
    it through because both are 1/[time]."""
    from blocksim import System
    from blocksim.driveline import RotationalInertia
    from blocksim.propulsion import PowerOfftake

    system = System()
    spool = system.add(RotationalInertia(name="spool"))  # omega [rad/s]
    offtake = system.add(PowerOfftake(name="acc"))  # N [rpm]

    with pytest.warns(UserWarning, match=r"Unit mismatch.*'rad/s'.*'rpm'"):
        system.connect(spool, 0, offtake, 0)
