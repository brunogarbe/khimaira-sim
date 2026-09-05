"""
Import JSBSim aircraft: read an aerodynamic deck, get a khimsim block.

JSBSim (https://github.com/JSBSim-Team/jsbsim, LGPL) ships several dozen
aircraft as XML, and the aerodynamics in those files is exactly the shape
khimsim already speaks: a sum of terms per axis, each term a product of
properties, constants and interpolated tables. This module reads that
directly -- the tables become `LookupTable1D` / `LookupTable2D`, the
arithmetic becomes a small expression tree -- so one importer yields
every aircraft in the catalogue rather than one hand-transcribed model
at a time.

    from khimsim.jsbsim import load_jsbsim, list_aircraft

    list_aircraft()                    # what is installed
    model = load_jsbsim("T37")         # a JSBSimModel
    block = model.aerodynamics()       # a khimsim Block

What is imported, and what is not
---------------------------------
Imported: `<metrics>` (reference geometry), `<mass_balance>` (inertia,
CG, and the aerodynamic reference point that sets the moment arm), and
the whole of `<aerodynamics>`.

Not imported: the flight control system, propulsion, ground reactions
and the atmosphere. Those are simulations in their own right, and
khimsim already has its own. Control *positions* are therefore inputs to
the block -- `fcs/elevator-pos-rad` and friends arrive as ports rather
than being computed by a `<channel>` -- which is how an aerodynamic deck
is normally used anyway: you bring your own actuators.

`model.ignored` lists every section and element that was skipped, so
nothing goes missing quietly.

Frames and units
----------------
JSBSim is imperial: feet, slugs, pounds, and `qbar` in psf. The axis
sums are *forces and moments*, not coefficients -- the reference area
and dynamic pressure are already inside the function expressions.

The wind-to-body convention was determined by running JSBSim itself and
matching its `forces/fb*-aero-lbs` term by term, not read off a
document:

    F_wind = [-DRAG, +SIDE, -LIFT]
    F_body = Tw2b(alpha, beta) @ F_wind
    M_body = [ROLL, PITCH, YAW] + arm x F_body

where `arm` is the aerodynamic reference point expressed in the body
frame relative to the CG. `test_jsbsim.py` re-checks that against a live
JSBSim for every aircraft it can find, which is the real specification.

The CG is taken as the static one in the file: fuel burn does not move
it here.
"""

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from .core import Block
from .table import LookupTable1D, LookupTable2D

__all__ = [
    "JSBSimAerodynamics",
    "JSBSimAircraft",
    "JSBSimModel",
    "UnsupportedElement",
    "aero_properties",
    "body_to_inertial",
    "euler_from_quaternion",
    "jsbsim_root",
    "list_aircraft",
    "load_jsbsim",
    "quaternion_from_euler",
]

INCH_TO_FT = 1.0 / 12.0

#: the six axes JSBSim recognizes. LIFT/DRAG/SIDE are in the wind frame
#: and get rotated; X/Y/Z are already body axes and do not.
WIND_AXES = ("DRAG", "SIDE", "LIFT")
BODY_AXES = ("X", "Y", "Z")
MOMENT_AXES = ("ROLL", "PITCH", "YAW")


class UnsupportedElement(NotImplementedError):
    """A JSBSim element this importer does not implement.

    Raised rather than silently skipped: an aerodynamic term quietly
    dropped is a model that is wrong in a way nothing will tell you
    about.
    """


# ==============================================================================
# tables
# ==============================================================================
def _numbers(line):
    return [float(token) for token in line.replace(",", " ").split()]


def _data_lines(text):
    return [line for line in (raw.strip() for raw in text.splitlines()) if line]


def _pad(breakpoints, values, axis=0):
    """A one-point axis is a constant. The library's tables want two
    breakpoints, so give them two that say the same thing."""
    if breakpoints.size >= 2:
        return breakpoints, values
    return (
        np.array([breakpoints[0], breakpoints[0] + 1.0]),
        np.concatenate([values, values], axis=axis),
    )


def _table_1d(text, name):
    rows = [_numbers(line) for line in _data_lines(text)]
    if any(len(row) != 2 for row in rows):
        raise UnsupportedElement(f"{name}: a 1-D tableData needs two columns per row")
    breakpoints = np.array([row[0] for row in rows])
    values = np.array([row[1] for row in rows])
    breakpoints, values = _pad(breakpoints, values)
    return LookupTable1D(breakpoints, values, extrapolation="clip", name=name)


def _table_2d(text, name):
    lines = _data_lines(text)
    columns = np.array(_numbers(lines[0]))
    rows, data = [], []
    for line in lines[1:]:
        numbers = _numbers(line)
        rows.append(numbers[0])
        data.append(numbers[1:])
    rows = np.array(rows)
    data = np.array(data, dtype=float)
    if data.shape != (rows.size, columns.size):
        raise UnsupportedElement(
            f"{name}: tableData is {data.shape}, expected "
            f"({rows.size}, {columns.size}) from its breakpoints"
        )
    rows, data = _pad(rows, data, axis=0)
    columns, data = _pad(columns, data.T, axis=0)
    return LookupTable2D(rows, columns, data.T, extrapolation="clip", name=name)


class _Table:
    """One JSBSim `<table>`: 1-D, 2-D, or a stack of 2-D tables
    interpolated along a third breakpoint.

    JSBSim clamps at the edges of every axis rather than extrapolating,
    which is what `extrapolation="clip"` means in the library's tables --
    so a deck driven outside its wind-tunnel envelope holds its last
    measured value instead of inventing one.
    """

    def __init__(self, element, name="table"):
        self.name = name
        independents = element.findall("independentVar")
        if not independents:
            raise UnsupportedElement(f"{name}: a <table> with no <independentVar>")
        self.variables = [iv.text.strip() for iv in independents]
        lookups = [iv.get("lookup") for iv in independents]
        self.dimensions = len(independents)

        if self.dimensions > 3:
            raise UnsupportedElement(
                f"{name}: {self.dimensions}-D tables are not implemented "
                f"(only ballx uses one in the shipped catalogue)"
            )
        if self.dimensions >= 2 and lookups[:2] != ["row", "column"]:
            raise UnsupportedElement(
                f"{name}: expected lookup=row then lookup=column, got {lookups}"
            )

        blocks = element.findall("tableData")
        if self.dimensions == 1:
            self.table = _table_1d(blocks[0].text, name)
        elif self.dimensions == 2:
            self.table = _table_2d(blocks[0].text, name)
        else:
            points, tables = [], []
            for data in blocks:
                if data.get("breakPoint") is None:
                    raise UnsupportedElement(
                        f"{name}: a 3-D table needs a breakPoint per tableData"
                    )
                points.append(float(data.get("breakPoint")))
                tables.append(_table_2d(data.text, f"{name}[{data.get('breakPoint')}]"))
            order = np.argsort(points)
            self.breakpoints = np.array(points)[order]
            self.tables = [tables[k] for k in order]

    def __call__(self, properties):
        values = [properties(name) for name in self.variables]
        if self.dimensions == 1:
            return float(self.table.output(0.0, np.array(values[:1]))[0])
        if self.dimensions == 2:
            return float(self.table.output(0.0, np.array(values[:2]))[0])

        third = float(np.clip(values[2], self.breakpoints[0], self.breakpoints[-1]))
        upper = int(np.searchsorted(self.breakpoints, third, side="left"))
        if upper <= 0:
            return float(self.tables[0].output(0.0, np.array(values[:2]))[0])
        lower = upper - 1
        span = self.breakpoints[upper] - self.breakpoints[lower]
        weight = 0.0 if span == 0.0 else (third - self.breakpoints[lower]) / span
        low = float(self.tables[lower].output(0.0, np.array(values[:2]))[0])
        high = float(self.tables[upper].output(0.0, np.array(values[:2]))[0])
        return low + weight * (high - low)


# ==============================================================================
# expressions
# ==============================================================================
def _product(values):
    result = 1.0
    for value in values:
        result *= value
    return result


def _quotient(values):
    if len(values) != 2:
        raise UnsupportedElement("<quotient> takes exactly two operands")
    return values[0] / values[1] if values[1] != 0.0 else 0.0


#: every operator that reduces a list of operand values to one number.
#: JSBSim has more (ifthen, switch, random); none appear in the shipped
#: aerodynamics, and `UnsupportedElement` names any that turns up.
REDUCERS = {
    "product": _product,
    "sum": lambda v: float(np.sum(v)),
    "difference": lambda v: float(v[0] - np.sum(v[1:])),
    "quotient": _quotient,
    "pow": lambda v: float(v[0] ** v[1]),
    "abs": lambda v: abs(v[0]),
    "min": lambda v: float(np.min(v)),
    "max": lambda v: float(np.max(v)),
    "avg": lambda v: float(np.mean(v)),
    "sin": lambda v: float(np.sin(v[0])),
    "cos": lambda v: float(np.cos(v[0])),
    "tan": lambda v: float(np.tan(v[0])),
    "asin": lambda v: float(np.arcsin(np.clip(v[0], -1.0, 1.0))),
    "acos": lambda v: float(np.arccos(np.clip(v[0], -1.0, 1.0))),
    "atan": lambda v: float(np.arctan(v[0])),
    "atan2": lambda v: float(np.arctan2(v[0], v[1])),
    "exp": lambda v: float(np.exp(v[0])),
    "log2": lambda v: float(np.log2(v[0])) if v[0] > 0.0 else 0.0,
    "ln": lambda v: float(np.log(v[0])) if v[0] > 0.0 else 0.0,
    "log10": lambda v: float(np.log10(v[0])) if v[0] > 0.0 else 0.0,
    "sign": lambda v: float(np.sign(v[0])),
    "mod": lambda v: float(np.fmod(v[0], v[1])),
    "fraction": lambda v: float(v[0] - np.trunc(v[0])),
    "integer": lambda v: float(np.trunc(v[0])),
    "toradians": lambda v: float(np.radians(v[0])),
    "todegrees": lambda v: float(np.degrees(v[0])),
}

#: element names that carry a literal number
VALUE_TAGS = ("value", "v")
#: element names that name a property to read
PROPERTY_TAGS = ("property", "p")
#: children of a <function> that are prose, not maths
IGNORED_TAGS = ("description", "documentation", "units")

#: elements inside <aerodynamics> that change what the deck computes.
#: Skipping one leaves a model that runs and is wrong, so each is a
#: refusal with the reason attached.
CHANGES_THE_MODEL = {
    "aero_ref_pt_shift_x": "it moves the point the moments act about",
}

#: elements that look alarming and are not. `alphalimits` and
#: `hysteresis_limits` feed JSBSim's stall-warning and hysteresis
#: properties, not the force build-up -- every aircraft carrying them
#: still cross-validates to machine precision without them, which is
#: why they are recorded in `.ignored` rather than refused. A deck that
#: actually *reads* `aero/stall-hyst-norm` asks for it as a property,
#: and then it is a required input like any other.
RECORDED_ONLY = ("alphalimits", "hysteresis_limits")


def _build(element, path):
    """One expression element into a callable of the property lookup."""
    tag = element.tag

    if tag in VALUE_TAGS:
        constant = float(element.text.strip())
        return lambda properties: constant

    if tag in PROPERTY_TAGS:
        name = element.text.strip()
        return lambda properties: properties(name)

    if tag == "table":
        return _Table(element, name=path)

    reducer = REDUCERS.get(tag)
    if reducer is None:
        raise UnsupportedElement(
            f"{path}: <{tag}> is not implemented. Add it to REDUCERS if it "
            f"is an arithmetic operator, or the deck needs a feature this "
            f"importer does not have."
        )

    operands = [
        _build(child, f"{path}/{tag}")
        for child in element
        if child.tag not in IGNORED_TAGS
    ]
    if not operands:
        raise UnsupportedElement(f"{path}: <{tag}> has no operands")
    return lambda properties: reducer([operand(properties) for operand in operands])


@dataclass
class Term:
    """One `<function>`: a named expression contributing to an axis, or
    to the property tree for later terms to read."""

    name: str
    description: str
    evaluate: object
    axis: str = ""

    def __call__(self, properties):
        return float(self.evaluate(properties))


# ==============================================================================
# the model
# ==============================================================================
@dataclass
class JSBSimModel:
    """A parsed JSBSim aircraft: geometry, mass, and the aerodynamic terms.

    `constants` holds everything the deck can read straight from the
    file -- `metrics/Sw-sqft` and the like. `required_properties` is what
    is left: the state and control values that have to come from
    somewhere else, and which become the input ports of the block
    `aerodynamics()` builds.
    """

    name: str
    path: str
    constants: dict = field(default_factory=dict)
    inertia: np.ndarray = field(default_factory=lambda: np.eye(3))
    mass_slugs: float = 0.0
    cg_inches: np.ndarray = field(default_factory=lambda: np.zeros(3))
    aero_reference_inches: np.ndarray = field(default_factory=lambda: np.zeros(3))
    prefunctions: list = field(default_factory=list)
    axes: dict = field(default_factory=dict)
    ignored: list = field(default_factory=list)

    # ---- where the moments act ---------------------------------------------
    def arm(self, cg_inches=None):
        """Body-frame vector from the CG to the aerodynamic reference
        point, in feet -- what turns a moment about the reference point
        into one about the CG.

        JSBSim's structural frame runs x aft, y right, z up, so two of
        the three components flip going to body axes.

        The CG is an argument because it is *state*, not geometry: point
        masses and fuel move it, and a deck evaluated at the empty CG
        from the file will get its forces right and its moments wrong.
        Feed `inertia/cg-*-in` through the property mapping and the
        block uses those instead.
        """
        cg = self.cg_inches if cg_inches is None else np.asarray(cg_inches, float)
        arp = self.aero_reference_inches
        return INCH_TO_FT * np.array([cg[0] - arp[0], arp[1] - cg[1], cg[2] - arp[2]])

    @property
    def moment_arm(self):
        """The arm at the file's static (empty) CG."""
        return self.arm()

    # ---- what it needs -----------------------------------------------------
    @property
    def terms(self):
        """Every function, pre-functions first: the evaluation order."""
        return self.prefunctions + [t for terms in self.axes.values() for t in terms]

    @property
    def defined_properties(self):
        """Property names the deck computes for itself."""
        return {term.name for term in self.terms if term.name}

    @property
    def referenced_properties(self):
        """Every property name any term reads."""
        root = ET.parse(self.path).getroot().find("aerodynamics")
        names = set()
        for tag in PROPERTY_TAGS + ("independentVar",):
            for element in root.iter(tag):
                if element.text:
                    names.add(element.text.strip())
        return names

    @property
    def required_properties(self):
        """What has to be supplied from outside: sorted, so the port
        order of the block is stable across runs.

        Alpha and beta are always in the list when the deck has wind
        axes, even if no term reads them -- the wind-to-body rotation
        needs them regardless, and a deck written entirely in degrees
        would otherwise be rotated by an assumed zero.
        """
        needed = set(self.referenced_properties)
        if set(self.axes) & set(WIND_AXES):
            needed |= {"aero/alpha-rad", "aero/beta-rad"}
        return sorted(needed - self.defined_properties - set(self.constants))

    def aerodynamics(self, **kw):
        """A `JSBSimAerodynamics` block for this deck."""
        return JSBSimAerodynamics(self, **kw)

    def __repr__(self):
        counts = ", ".join(f"{axis}:{len(terms)}" for axis, terms in self.axes.items())
        return (
            f"JSBSimModel({self.name!r}, {len(self.terms)} terms [{counts}], "
            f"{len(self.required_properties)} required properties)"
        )


def _location(section, name, default=(0.0, 0.0, 0.0)):
    """A `<location>` in inches, whatever unit it declares."""
    if section is None:
        return np.array(default, dtype=float)
    for element in section.findall("location"):
        if element.get("name") == name or (
            name is None and element.get("name") is None
        ):
            scale = 12.0 if (element.get("unit") or "IN").upper() == "FT" else 1.0
            return np.array([float(element.find(axis).text) * scale for axis in "xyz"])
    return np.array(default, dtype=float)


def _scalar(section, tag, default=0.0):
    if section is None:
        return default
    element = section.find(tag)
    return default if element is None or not element.text else float(element.text)


def _parse_metrics(root, constants):
    """Reference geometry, under the property names the deck reads."""
    metrics = root.find("metrics")
    constants["metrics/Sw-sqft"] = _scalar(metrics, "wingarea")
    constants["metrics/bw-ft"] = _scalar(metrics, "wingspan")
    constants["metrics/cbarw-ft"] = _scalar(metrics, "chord")
    constants["metrics/Sh-sqft"] = _scalar(metrics, "htailarea")
    constants["metrics/lh-ft"] = _scalar(metrics, "htailarm")
    constants["metrics/Sv-sqft"] = _scalar(metrics, "vtailarea")
    constants["metrics/lv-ft"] = _scalar(metrics, "vtailarm")
    # the deck sometimes reads the reference area under an alias
    constants["aero/ref/area-ft2"] = constants["metrics/Sw-sqft"]
    return metrics


def _parse_mass(root, model):
    """Inertia, mass, and the arm from the CG to the aerodynamic
    reference point -- the thing that turns an aero moment about the
    reference point into one about the CG."""
    mass = root.find("mass_balance")
    ixx = _scalar(mass, "ixx")
    iyy = _scalar(mass, "iyy")
    izz = _scalar(mass, "izz")
    ixy = _scalar(mass, "ixy")
    ixz = _scalar(mass, "ixz")
    iyz = _scalar(mass, "iyz")
    model.inertia = np.array(
        [
            [ixx, -abs(ixy), -abs(ixz)],
            [-abs(ixy), iyy, -abs(iyz)],
            [-abs(ixz), -abs(iyz), izz],
        ]
    )
    model.mass_slugs = _scalar(mass, "emptywt") / 32.174049
    model.cg_inches = _location(mass, "CG")
    model.aero_reference_inches = _location(root.find("metrics"), "AERORP")


def _parse_aerodynamics(root, model):
    aero = root.find("aerodynamics")
    if aero is None or len(aero) == 0:
        elsewhere = [
            section
            for section in ("external_reactions", "buoyant_forces", "propulsion")
            if root.find(section) is not None
        ]
        raise UnsupportedElement(
            f"{model.name}: <aerodynamics> is empty. Its forces come from "
            f"{', '.join(elsewhere) or 'somewhere else'} -- a rotorcraft, an "
            f"airship or a model built out of <system> files -- and this "
            f"importer reads only the aerodynamic deck."
        )

    for element in aero:
        if element.tag == "function":
            model.prefunctions.append(_term(element, ""))

        elif element.tag == "axis":
            axis = element.get("name", "").upper()
            if axis in model.axes:
                raise UnsupportedElement(
                    f"{model.name}: two <axis name={axis!r}> blocks; merging "
                    f"them is easy but no shipped aircraft needs it, so this "
                    f"refuses rather than silently keeping one"
                )
            model.axes[axis] = [_term(fn, axis) for fn in element.findall("function")]

        elif element.tag in PROPERTY_TAGS:
            # a declared constant, and it WINS over the metrics aliases:
            # a helicopter that sets aero/ref/area-ft2 to its fuselage
            # area means it, and taking the wing area instead scales
            # every fuselage term by the ratio
            model.constants[element.text.strip()] = float(element.get("value", 0.0))

        elif element.tag in CHANGES_THE_MODEL:
            raise UnsupportedElement(
                f"{model.name}: <{element.tag}> is not implemented, and it "
                f"changes the answer rather than decorating it "
                f"({CHANGES_THE_MODEL[element.tag]}). The deck would import "
                f"with plausible numbers that are wrong, so it does not."
            )

        elif element.tag in IGNORED_TAGS:
            continue

        else:
            model.ignored.append(f"aerodynamics/{element.tag}")

    if not model.axes:
        raise UnsupportedElement(
            f"{model.name}: <aerodynamics> declares no <axis>, so there is "
            f"no force to import"
        )


def _term(element, axis):
    name = element.get("name", "")
    description = ""
    body = None
    for child in element:
        if child.tag == "description":
            description = (child.text or "").strip()
        elif child.tag in IGNORED_TAGS:
            continue
        else:
            body = child
    if body is None:
        raise UnsupportedElement(f"function {name!r} has no expression")
    return Term(name, description, _build(body, name or axis or "function"), axis)


def jsbsim_root():
    """Where the installed JSBSim keeps its aircraft, if it is installed."""
    try:
        import jsbsim
    except ImportError:
        return None
    return os.path.join(jsbsim.get_default_root_dir(), "aircraft")


def list_aircraft(root=None):
    """Names loadable by `load_jsbsim`, from `root` or the installed
    JSBSim's own data directory."""
    root = root or jsbsim_root()
    if root is None or not os.path.isdir(root):
        return []
    found = []
    for entry in sorted(os.listdir(root)):
        if os.path.isfile(os.path.join(root, entry, f"{entry}.xml")):
            found.append(entry)
    return found


def load_jsbsim(aircraft, root=None):
    """Parse an aircraft by name (from the JSBSim data root) or by path.

    Raises `UnsupportedElement`, naming the element, for any deck this
    importer cannot represent -- never a partial model.
    """
    path = aircraft
    if not os.path.isfile(path):
        base = root or jsbsim_root()
        if base is None:
            raise FileNotFoundError(
                f"{aircraft!r} is not a file and no JSBSim data root was "
                f"found. Pass root=..., or pip install jsbsim for its "
                f"bundled aircraft."
            )
        path = os.path.join(base, aircraft, f"{aircraft}.xml")
        if not os.path.isfile(path):
            available = ", ".join(list_aircraft(base)[:12])
            raise FileNotFoundError(
                f"no aircraft {aircraft!r} under {base}. Available: {available}, ..."
            )

    root_element = ET.parse(path).getroot()
    model = JSBSimModel(
        name=root_element.get("name", os.path.basename(path)), path=path
    )
    _parse_metrics(root_element, model.constants)
    _parse_mass(root_element, model)
    _parse_aerodynamics(root_element, model)

    for section in (
        "flight_control",
        "propulsion",
        "ground_reactions",
        "external_reactions",
        "system",
        "buoyant_forces",
    ):
        if root_element.find(section) is not None:
            model.ignored.append(section)
    return model


# ==============================================================================
# evaluation
# ==============================================================================
def _wind_to_body(alpha, beta):
    """Tw2b: the rotation that takes a wind-frame force into body axes."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    return np.array(
        [
            [ca * cb, -ca * sb, -sa],
            [sb, cb, 0.0],
            [sa * cb, -sa * sb, ca],
        ]
    )


class JSBSimAerodynamics(Block):
    """The forces and moments of an imported deck.

    Inputs  : the deck's `required_properties`, in sorted order -- state
              and control values it cannot work out for itself
    Outputs : [Fx, Fy, Fz, L, M, N] in body axes, pounds and pound-feet

    The port list is *derived from the file*: an aircraft whose deck
    never mentions flaps has no flap port. `model.required_properties`
    is the same list, and `block.inputs` carries the names, so a
    mis-wired deck is a wiring error rather than a silently zero term.

    Undeclared properties are an error by default. `strict=False`
    substitutes zero and records them in `.missing` instead, which is
    useful while exploring a deck and dangerous afterwards.
    """

    def __init__(self, model, cg_inches=None, strict=True, name=None):
        self.model = model
        self.strict = bool(strict)
        self.cg_inches = (
            np.asarray(model.cg_inches, dtype=float)
            if cg_inches is None
            else np.asarray(cg_inches, dtype=float)
        )
        self.required = list(model.required_properties)
        self.missing = set()
        self._values = {}

        super().__init__(
            num_inputs=len(self.required),
            num_outputs=6,
            name=name or f"{model.name}_aero",
            inputs=[(prop, None) for prop in self.required],
            outputs=[
                ("Fx", "lbs"),
                ("Fy", "lbs"),
                ("Fz", "lbs"),
                ("L", "lbs*ft"),
                ("M", "lbs*ft"),
                ("N", "lbs*ft"),
            ],
        )

    # ---- the property lookup handed to every term --------------------------
    def _lookup(self, name):
        try:
            return self._values[name]
        except KeyError:
            pass
        if self.strict:
            raise KeyError(
                f"{self.model.name}: the deck reads {name!r}, which nothing "
                f"supplied. It is in required_properties, so wire it, or "
                f"pass strict=False to treat it as zero."
            )
        self.missing.add(name)
        return 0.0

    def _evaluate(self, properties):
        """Run every term once, in order, and total each axis.

        Once, because a pre-function writes its value into the property
        tree for later terms to read -- evaluating a second time to get
        the axis sums would re-run those side effects.
        """
        self._values = dict(self.model.constants)
        self._values.update(properties)

        per_term = []
        for term in self.model.terms:
            value = term(self._lookup)
            if term.name:
                self._values[term.name] = value
            per_term.append(value)

        offset = len(self.model.prefunctions)
        sums = {}
        for axis, terms in self.model.axes.items():
            sums[axis] = float(sum(per_term[offset : offset + len(terms)]))
            offset += len(terms)
        return per_term, sums

    def coefficients(self, properties):
        """Every term's value, by name -- the deck opened up.

        The same breakdown JSBSim publishes under `aero/coefficient/*`,
        which is what makes a disagreement traceable to one term rather
        than to a total.
        """
        per_term, _ = self._evaluate(properties)
        return {
            term.name or term.description or f"term{k}": value
            for k, (term, value) in enumerate(zip(self.model.terms, per_term))
        }

    def axis_sums(self, properties):
        """The six axis totals, before any frame rotation."""
        return self._evaluate(properties)[1]

    def forces_and_moments(self, properties):
        """(force, moment) in body axes, from a full property mapping."""
        _, sums = self._evaluate(properties)

        # LIFT/DRAG/SIDE are wind-frame and get rotated; X/Y/Z are
        # already body axes and are added straight on. A deck uses one
        # convention or the other, but nothing stops it mixing them.
        wind = np.array(
            [-sums.get("DRAG", 0.0), sums.get("SIDE", 0.0), -sums.get("LIFT", 0.0)]
        )
        alpha = self._values.get("aero/alpha-rad", 0.0)
        beta = self._values.get("aero/beta-rad", 0.0)
        force = _wind_to_body(alpha, beta) @ wind
        force = force + np.array(
            [sums.get("X", 0.0), sums.get("Y", 0.0), sums.get("Z", 0.0)]
        )

        moment = np.array(
            [sums.get("ROLL", 0.0), sums.get("PITCH", 0.0), sums.get("YAW", 0.0)]
        )
        return force, moment + np.cross(self.arm(), force)

    def arm(self):
        """The moment arm to use for this evaluation.

        `inertia/cg-*-in` in the property mapping wins, because a CG
        that moves with fuel is the common case and the file's static
        one is only the empty-weight starting point.
        """
        cg = [
            self._values.get(f"inertia/cg-{axis}-in", self.cg_inches[k])
            for k, axis in enumerate("xyz")
        ]
        return self.model.arm(cg)

    def output(self, t, u):
        properties = dict(zip(self.required, np.asarray(u, dtype=float)))
        force, moment = self.forces_and_moments(properties)
        return np.concatenate([force, moment])


# ==============================================================================
# the standard derived properties
# ==============================================================================
def aero_properties(
    model,
    alpha=0.0,
    beta=0.0,
    mach=0.0,
    qbar=0.0,
    rates=(0.0, 0.0, 0.0),
    alphadot=0.0,
    betadot=0.0,
    altitude_agl=1e5,
    controls=None,
):
    """The properties a deck needs that follow from a flight state.

    Supplies the ones JSBSim computes internally -- `aero/qbar-psf`, the
    degree/radian pairs, the `b/2V` and `c/2V` factors that
    non-dimensionalize the rate derivatives, height in spans above the
    ground for the ground effect tables -- so a caller only has to give
    the state and the control positions.

    Anything a particular deck wants beyond this shows up in
    `block.missing` (with `strict=False`) or as a `KeyError` naming it.
    """
    span = model.constants.get("metrics/bw-ft", 1.0) or 1.0
    chord = model.constants.get("metrics/cbarw-ft", 1.0) or 1.0
    speed = np.sqrt(2.0 * qbar / 0.0023769) if qbar > 0.0 else 0.0

    p, q, r = rates
    properties = {
        "aero/alpha-rad": alpha,
        "aero/beta-rad": beta,
        "aero/mag-beta-rad": abs(beta),
        "aero/alpha-deg": np.degrees(alpha),
        "aero/beta-deg": np.degrees(beta),
        "aero/mag-beta-deg": abs(np.degrees(beta)),
        "aero/alphadot-rad_sec": alphadot,
        "aero/betadot-rad_sec": betadot,
        "aero/alphadot-deg_sec": np.degrees(alphadot),
        "aero/betadot-deg_sec": np.degrees(betadot),
        "aero/qbar-psf": qbar,
        "aero/qbar-area": qbar * model.constants.get("metrics/Sw-sqft", 0.0),
        "aero/h_b-mac-ft": altitude_agl / span,
        "velocities/mach": mach,
        "velocities/p-aero-rad_sec": p,
        "velocities/q-aero-rad_sec": q,
        "velocities/r-aero-rad_sec": r,
        "velocities/p-rad_sec": p,
        "velocities/q-rad_sec": q,
        "velocities/r-rad_sec": r,
        # b/2V and c/2V: zero at rest, where a rate derivative has no
        # airspeed to be referred to anyway
        "aero/bi2vel": span / (2.0 * speed) if speed > 1e-9 else 0.0,
        "aero/ci2vel": chord / (2.0 * speed) if speed > 1e-9 else 0.0,
    }
    properties.update(controls or {})
    return properties


# ==============================================================================
# the aircraft
# ==============================================================================
#: standard gravity, ft/s^2
GRAVITY_FPS2 = 32.174049
#: sea-level density, slug/ft^3 -- the reference for calibrated airspeed
RHO_SEA_LEVEL = 0.0023769


def _quaternion_rate(q, omega):
    q0, q1, q2, q3 = q
    p, r, s = omega
    return 0.5 * np.array(
        [
            -q1 * p - q2 * r - q3 * s,
            q0 * p + q2 * s - q3 * r,
            q0 * r - q1 * s + q3 * p,
            q0 * s + q1 * r - q2 * p,
        ]
    )


def body_to_inertial(q):
    """Rotation matrix from a scalar-first quaternion, body to inertial."""
    q0, q1, q2, q3 = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [
                1 - 2 * (q2**2 + q3**2),
                2 * (q1 * q2 - q0 * q3),
                2 * (q1 * q3 + q0 * q2),
            ],
            [
                2 * (q1 * q2 + q0 * q3),
                1 - 2 * (q1**2 + q3**2),
                2 * (q2 * q3 - q0 * q1),
            ],
            [
                2 * (q1 * q3 - q0 * q2),
                2 * (q2 * q3 + q0 * q1),
                1 - 2 * (q1**2 + q2**2),
            ],
        ]
    )


def euler_from_quaternion(q):
    """(roll, pitch, yaw) in radians, the 3-2-1 sequence."""
    q0, q1, q2, q3 = np.asarray(q, dtype=float) / np.linalg.norm(q)
    sin_pitch = np.clip(2.0 * (q0 * q2 - q3 * q1), -1.0, 1.0)
    return np.array(
        [
            np.arctan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1**2 + q2**2)),
            np.arcsin(sin_pitch),
            np.arctan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2**2 + q3**2)),
        ]
    )


def quaternion_from_euler(roll, pitch, yaw):
    """The inverse of `euler_from_quaternion`."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


class JSBSimAircraft(Block):
    """A JSBSim aerodynamic deck flying on the library's equations of motion.

    States (13), imperial and body-axis throughout:

        0-2    u, v, w        body velocity, ft/s
        3-6    q0, q1, q2, q3 attitude quaternion, body to inertial
        7-9    p, q, r        body rates, rad/s
        10-11  north, east    position, ft
        12     h              altitude above sea level, ft

    Inputs: whatever of the deck's properties the aircraft cannot work
    out for itself -- in practice the control positions, `fcs/*` -- and
    then six external force and moment components in body axes, which is
    where thrust goes. `control_ports` lists the first group on its own.

    Outputs: the thirteen states, then the flight condition (true
    airspeed, alpha, beta, dynamic pressure, Mach, the Euler angles,
    flight path angle, load factor, quaternion norm) and the
    aerodynamic force and moment.

    The quaternion is normalized in `output()` and never in the state:
    rescaling a state behind an integrator invalidates its error
    estimate. `qnorm` is reported so the drift is visible.

    Two properties this deliberately does not compute. `alphadot`
    depends on the force that depends on it, and `aero/cl-squared`
    depends on the lift being computed -- JSBSim resolves both with the
    previous step's value. Here they stay input ports, so the honest
    wiring is a filtered `Derivative` block from the alpha output back
    into the alphadot port: that block carries a state, so it closes the
    loop without creating an algebraic one. Left unwired they read zero,
    which drops the CLadot and Cmadot terms and with them some of the
    short-period damping.
    """

    #: properties the aircraft computes from its own state, and which
    #: therefore never become input ports
    STATE_DERIVED = frozenset(
        {
            "aero/alpha-rad",
            "aero/alpha-deg",
            "aero/beta-rad",
            "aero/beta-deg",
            "aero/mag-beta-rad",
            "aero/mag-beta-deg",
            "aero/qbar-psf",
            "aero/qbar-area",
            "aero/bi2vel",
            "aero/ci2vel",
            "aero/h_b-mac-ft",
            "velocities/mach",
            "velocities/vc-kts",
            "velocities/vt-fps",
            "velocities/p-rad_sec",
            "velocities/q-rad_sec",
            "velocities/r-rad_sec",
            "velocities/p-aero-rad_sec",
            "velocities/q-aero-rad_sec",
            "velocities/r-aero-rad_sec",
            "velocities/u-aero-fps",
            "velocities/v-aero-fps",
            "velocities/w-aero-fps",
            "atmosphere/rho-slugs_ft3",
            "inertia/weight-lbs",
            "inertia/cg-x-in",
            "inertia/cg-y-in",
            "inertia/cg-z-in",
            "position/h-sl-ft",
            "position/h-agl-ft",
        }
    )

    def __init__(
        self,
        model,
        weight_lbs=None,
        inertia=None,
        cg_inches=None,
        ground_elevation_ft=0.0,
        strict=False,
        name=None,
    ):
        self.model = model
        self.aero = JSBSimAerodynamics(model, cg_inches=cg_inches, strict=strict)
        self.weight_lbs = (
            model.mass_slugs * GRAVITY_FPS2 if weight_lbs is None else float(weight_lbs)
        )
        if self.weight_lbs <= 0.0:
            raise ValueError(
                f"{model.name}: the file gives no positive empty weight; "
                f"pass weight_lbs=... explicitly"
            )
        self.mass_slugs = self.weight_lbs / GRAVITY_FPS2
        self.inertia = (
            np.asarray(model.inertia, dtype=float)
            if inertia is None
            else np.atleast_2d(np.asarray(inertia, dtype=float))
        )
        if np.min(np.linalg.eigvalsh(self.inertia)) <= 0.0:
            raise ValueError(
                f"{model.name}: the inertia tensor from the file is not "
                f"positive definite. Pass inertia=... explicitly."
            )
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.ground_elevation_ft = float(ground_elevation_ft)

        #: the deck properties this block cannot supply: the controls
        self.control_ports = [
            prop for prop in model.required_properties if prop not in self.STATE_DERIVED
        ]
        external = ["Fx_ext", "Fy_ext", "Fz_ext", "L_ext", "M_ext", "N_ext"]

        super().__init__(
            num_inputs=len(self.control_ports) + 6,
            num_outputs=29,
            num_states=13,
            name=name or model.name,
            inputs=[(prop, None) for prop in self.control_ports]
            + [(port, "lbs" if port[0] == "F" else "lbs*ft") for port in external],
            outputs=[
                ("u", "ft/s"),
                ("v", "ft/s"),
                ("w", "ft/s"),
                ("q0", None),
                ("q1", None),
                ("q2", None),
                ("q3", None),
                ("p", "rad/s"),
                ("q", "rad/s"),
                ("r", "rad/s"),
                ("north", "ft"),
                ("east", "ft"),
                ("h", "ft"),
                ("vt", "ft/s"),
                ("alpha", "rad"),
                ("beta", "rad"),
                ("qbar", "lbs/ft^2"),
                ("mach", None),
                ("phi", "rad"),
                ("theta", "rad"),
                ("psi", "rad"),
                ("gamma", "rad"),
                ("nz", None),
                ("qnorm", None),
                ("Fx_aero", "lbs"),
                ("Fy_aero", "lbs"),
                ("Fz_aero", "lbs"),
                ("L_aero", "lbs*ft"),
                ("M_aero", "lbs*ft"),
            ],
            states=[
                ("u", "ft/s"),
                ("v", "ft/s"),
                ("w", "ft/s"),
                ("q0", None),
                ("q1", None),
                ("q2", None),
                ("q3", None),
                ("p", "rad/s"),
                ("q", "rad/s"),
                ("r", "rad/s"),
                ("north", "ft"),
                ("east", "ft"),
                ("h", "ft"),
            ],
        )
        self.x0 = self.steady_state(vt=200.0, altitude=5000.0)

    # ---- flight condition --------------------------------------------------
    def condition(self, x):
        """(vt, alpha, beta, mach, qbar, rho) from the state."""
        from .f16 import atmosphere_imperial

        u, v, w = float(x[0]), float(x[1]), float(x[2])
        vt = float(np.sqrt(u * u + v * v + w * w))
        alpha = float(np.arctan2(w, u)) if abs(u) > 1e-9 or abs(w) > 1e-9 else 0.0
        beta = float(np.arcsin(np.clip(v / vt, -1.0, 1.0))) if vt > 1e-9 else 0.0
        mach, qbar, rho = atmosphere_imperial(vt, float(x[12]))
        return vt, alpha, beta, mach, qbar, rho

    def properties(self, x, controls=None):
        """The full property mapping the deck sees at this state."""
        vt, alpha, beta, mach, qbar, rho = self.condition(x)
        altitude_agl = max(float(x[12]) - self.ground_elevation_ft, 0.0)
        values = aero_properties(
            self.model,
            alpha=alpha,
            beta=beta,
            mach=mach,
            qbar=qbar,
            rates=(float(x[7]), float(x[8]), float(x[9])),
            altitude_agl=altitude_agl,
        )
        values.update(
            {
                "atmosphere/rho-slugs_ft3": rho,
                "velocities/vt-fps": vt,
                "velocities/vc-kts": vt * np.sqrt(rho / RHO_SEA_LEVEL) / 1.68781,
                "velocities/u-aero-fps": float(x[0]),
                "velocities/v-aero-fps": float(x[1]),
                "velocities/w-aero-fps": float(x[2]),
                "inertia/weight-lbs": self.weight_lbs,
                "position/h-sl-ft": float(x[12]),
                "position/h-agl-ft": altitude_agl,
            }
        )
        # b/2V and c/2V refer to the TRUE airspeed. aero_properties can
        # only infer a speed from qbar at sea-level density, which is
        # wrong everywhere else, so they are recomputed here.
        span = self.model.constants.get("metrics/bw-ft", 1.0) or 1.0
        chord = self.model.constants.get("metrics/cbarw-ft", 1.0) or 1.0
        values["aero/bi2vel"] = span / (2.0 * vt) if vt > 1e-9 else 0.0
        values["aero/ci2vel"] = chord / (2.0 * vt) if vt > 1e-9 else 0.0
        values.update(controls or {})
        return values

    # ---- forces ------------------------------------------------------------
    def _split(self, u):
        u = np.asarray(u, dtype=float) if u is not None else np.zeros(self.num_inputs)
        controls = dict(zip(self.control_ports, u[: len(self.control_ports)]))
        external = u[len(self.control_ports) :]
        return controls, external[:3], external[3:6]

    def aerodynamic_load(self, x, u=None):
        """(force, moment) from the deck alone, in body axes."""
        controls, _, _ = self._split(u)
        return self.aero.forces_and_moments(self.properties(x, controls))

    def forces(self, x, u=None):
        """(force, moment) in body axes: aerodynamic, plus gravity, plus
        whatever is wired into the external ports."""
        controls, external_force, external_moment = self._split(u)
        force, moment = self.aero.forces_and_moments(self.properties(x, controls))
        # gravity acts down in the inertial frame, so it reaches the body
        # axes through the transpose of the attitude
        gravity = body_to_inertial(x[3:7]).T @ np.array([0.0, 0.0, self.weight_lbs])
        return force + gravity + external_force, moment + external_moment

    def derivative(self, t, x, u):
        omega = np.asarray(x[7:10], dtype=float)
        velocity = np.asarray(x[0:3], dtype=float)
        force, moment = self.forces(x, u)

        acceleration = force / self.mass_slugs - np.cross(omega, velocity)
        angular = self.inertia_inv @ (moment - np.cross(omega, self.inertia @ omega))
        inertial_velocity = body_to_inertial(x[3:7]) @ velocity

        return np.concatenate(
            [
                acceleration,
                _quaternion_rate(x[3:7], omega),
                angular,
                inertial_velocity[:2],
                [-inertial_velocity[2]],  # z runs down, altitude runs up
            ]
        )

    def output(self, t, x, u):
        vt, alpha, beta, mach, qbar, _ = self.condition(x)
        quaternion = np.asarray(x[3:7], dtype=float)
        norm = float(np.linalg.norm(quaternion))
        phi, theta, psi = euler_from_quaternion(quaternion)

        aero_force, aero_moment = self.aerodynamic_load(x, u)
        # load factor: what an accelerometer at the CG reads, in g, up
        # positive -- gravity does not register on one
        nz = -aero_force[2] / self.weight_lbs

        inertial_velocity = body_to_inertial(quaternion) @ np.asarray(x[0:3], float)
        gamma = (
            float(np.arcsin(np.clip(-inertial_velocity[2] / vt, -1.0, 1.0)))
            if vt > 1e-9
            else 0.0
        )

        return np.concatenate(
            [
                np.asarray(x[:3], dtype=float),
                quaternion / (norm if norm > 0.0 else 1.0),
                np.asarray(x[7:13], dtype=float),
                [vt, alpha, beta, qbar, mach, phi, theta, psi, gamma, nz, norm],
                aero_force,
                aero_moment[:2],
            ]
        )

    # ---- trim --------------------------------------------------------------
    def trim_level(
        self,
        vt=200.0,
        altitude=5000.0,
        gamma=0.0,
        pitch_control=None,
        controls=None,
        guess=(0.03, 0.0, 0.0),
        alpha_limit=np.radians(25.0),
    ):
        """Solve for straight, wings-level flight at `vt` and `altitude`.

        Returns `(x, u)` -- a full state vector and a full input vector,
        ready to hand to a `System`.

        Three unknowns, three equations: angle of attack, the pitch
        control, and thrust along the body x axis, against `u_dot`,
        `w_dot` and `q_dot`. Everything else is fixed by the geometry of
        the condition -- wings level, no sideslip, no rates -- and the
        lateral equations are satisfied by symmetry.

        The thrust unknown is a fraction of the weight, not a force in
        pounds. Two angles in radians and a force in pounds are five
        orders of magnitude apart, and a least-squares step sized for
        the angles moves the thrust by nothing at all -- which looks
        exactly like an aeroplane that cannot be trimmed. `guess` is in
        those same units: (alpha rad, control rad, thrust/weight).

        Note what is *not* in the residual: the position rates. `north`
        and `east` change at hundreds of feet per second in trimmed
        flight, so a trim that drove every state derivative to zero
        would be asking the aeroplane to stop. `khimsim.analysis.trim`
        does drive all of them, which is why it is the wrong tool here
        and this is not a wrapper around it.

        `gamma` is the flight path angle, so a climb is a trim too --
        the same three unknowns, a different pitch attitude.

        `alpha_limit` is what makes an unflyable condition fail. Thrust
        here is unlimited and fixed to the body x axis, so below flying
        speed the solver will happily stand the aeroplane on its tail
        and hold it up on thrust alone -- a mathematically exact trim of
        a physically absurd attitude, and one where the deck is far
        outside the incidence its tables cover. Refusing past a plausible
        angle of attack is what turns that into an answer you can trust.
        """
        from scipy.optimize import least_squares

        if pitch_control is None:
            pitch_control = next(
                (port for port in self.control_ports if "elevator" in port), None
            )
            if pitch_control is None:
                raise ValueError(
                    f"{self.name}: no port with 'elevator' in its name; name "
                    f"the pitch control explicitly with pitch_control=..."
                )
        if pitch_control not in self.control_ports:
            raise ValueError(
                f"{self.name}: {pitch_control!r} is not a control port. "
                f"Available: {self.control_ports}"
            )
        pitch_index = self.control_ports.index(pitch_control)
        thrust_index = len(self.control_ports)  # Fx_ext

        fixed = dict(controls or {})
        unknown = set(fixed) - set(self.control_ports)
        if unknown:
            raise ValueError(f"{self.name}: not control ports: {sorted(unknown)}")

        def unpack(z):
            alpha, deflection, thrust_fraction = z
            thrust = thrust_fraction * self.weight_lbs
            x = self.steady_state(vt=vt, altitude=altitude, alpha=alpha)
            # pitched to alpha + gamma so the flight path sits at gamma
            x[3:7] = quaternion_from_euler(0.0, alpha + gamma, 0.0)
            x[0], x[2] = vt * np.cos(alpha), vt * np.sin(alpha)

            u = np.zeros(self.num_inputs)
            for port, value in fixed.items():
                u[self.control_ports.index(port)] = value
            u[pitch_index] = deflection
            u[thrust_index] = thrust
            return x, u

        def residual(z):
            x, u = unpack(z)
            dx = self.derivative(0.0, x, u)
            return np.array([dx[0], dx[2], dx[8]])  # u_dot, w_dot, q_dot

        solution = least_squares(
            residual,
            np.asarray(guess, dtype=float),
            x_scale="jac",
            xtol=1e-14,
            ftol=1e-14,
            gtol=1e-14,
        )
        worst = float(np.max(np.abs(residual(solution.x))))
        if worst > 1e-6:
            raise RuntimeError(
                f"{self.name}: no level trim at vt={vt:g} ft/s, h={altitude:g} ft "
                f"(worst residual {worst:.3g}). The condition may be outside the "
                f"deck's envelope, or the pitch control may not have the "
                f"authority; try another speed or a different guess."
            )

        alpha = float(solution.x[0])
        if abs(alpha) > alpha_limit:
            raise RuntimeError(
                f"{self.name}: the only level trim at vt={vt:g} ft/s, "
                f"h={altitude:g} ft needs alpha = {np.degrees(alpha):.1f} deg, "
                f"past the {np.degrees(alpha_limit):.0f} deg limit. Below flying "
                f"speed the solver holds the aeroplane up on thrust alone, "
                f"which is exact and useless. Fly faster, or raise "
                f"alpha_limit if you mean it."
            )
        return unpack(solution.x)

    # ---- starting points ---------------------------------------------------
    def steady_state(self, vt=200.0, altitude=5000.0, alpha=0.0, heading=0.0):
        """A state vector for wings-level flight at `vt` and `altitude`,
        with the body pitched to `alpha` so the flight path is level.

        Not a trim -- it is where a trim starts. `khimsim.analysis.trim`
        does the solving, with the control ports as its free inputs.
        """
        return np.concatenate(
            [
                [vt * np.cos(alpha), 0.0, vt * np.sin(alpha)],
                quaternion_from_euler(0.0, float(alpha), heading),
                [0.0, 0.0, 0.0],
                [0.0, 0.0, altitude],
            ]
        )
