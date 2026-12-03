"""
The JSBSim importer.

Two halves. The first parses inline XML and needs nothing installed: it
pins the table shapes, the expression operators, and every refusal.

The second is the one that matters. It loads the aircraft JSBSim ships,
sets a flight state in a *live* JSBSim, reads the deck's own required
properties out of its property tree, and compares body forces and
moments term for term. That is not a regression test against a stored
answer -- it is the specification, checked against the implementation
the format belongs to.
"""

import numpy as np
import pytest

from blocksim import Constant, Simulator, System
from blocksim.rotation import (
    body_to_inertial,
    euler_from_quaternion,
    quaternion_from_euler,
)
from blocksim.jsbsim import (
    JSBSimAerodynamics,
    JSBSimAircraft,
    UnsupportedElement,
    _wind_to_body,
    aero_properties,
    jsbsim_root,
    list_aircraft,
    load_jsbsim,
)

# a spread: airliners, fighters, a glider, a rocket plane, a helicopter,
# a bomb, and the one aircraft whose deck is written in degrees
SAMPLE = [
    "737",
    "B747",
    "c172p",
    "f16",
    "X15",
    "Shuttle",
    "T37",
    "p51d",
    "ah1s",
    "mk82",
    "XB-70",
    "sgs233",
]


def write(tmp_path, aerodynamics, metrics="", mass=""):
    """A minimal aircraft file wrapping `aerodynamics`."""
    text = f"""<?xml version="1.0"?>
    <fdm_config name="TEST" version="2.0">
      <metrics>
        <wingarea unit="FT2">100</wingarea>
        <wingspan unit="FT">30</wingspan>
        <chord unit="FT">5</chord>
        {metrics}
      </metrics>
      <mass_balance>
        <ixx unit="SLUG*FT2">100</ixx>
        <iyy unit="SLUG*FT2">200</iyy>
        <izz unit="SLUG*FT2">300</izz>
        <emptywt unit="LBS">3218</emptywt>
        {mass}
      </mass_balance>
      <aerodynamics>{aerodynamics}</aerodynamics>
    </fdm_config>"""
    path = tmp_path / "TEST.xml"
    path.write_text(text)
    return load_jsbsim(str(path))


AXIS = """
  <axis name="LIFT">
    <function name="aero/coefficient/CL">
      <description>lift</description>
      <product>
        <property>aero/qbar-psf</property>
        <property>metrics/Sw-sqft</property>
        <property>aero/alpha-rad</property>
        <value>5.0</value>
      </product>
    </function>
  </axis>
"""


# ==============================================================================
# the parser
# ==============================================================================
def test_metrics_become_properties_the_deck_can_read(tmp_path):
    model = write(tmp_path, AXIS)
    assert model.constants["metrics/Sw-sqft"] == 100.0
    assert model.constants["metrics/bw-ft"] == 30.0
    assert model.constants["metrics/cbarw-ft"] == 5.0


def test_only_what_the_file_cannot_supply_becomes_a_port(tmp_path):
    """Sw and qbar are both read by the term, but one is in the file."""
    model = write(tmp_path, AXIS)
    assert "metrics/Sw-sqft" not in model.required_properties
    assert "aero/qbar-psf" in model.required_properties

    block = model.aerodynamics()
    assert [port.name for port in block.inputs] == model.required_properties


def test_alpha_and_beta_are_required_even_when_unmentioned(tmp_path):
    """The wind-to-body rotation needs them whatever the deck reads, and
    a deck written in degrees never mentions the radians."""
    degrees_only = AXIS.replace("aero/alpha-rad", "aero/alpha-deg")
    model = write(tmp_path, degrees_only)
    assert "aero/alpha-rad" in model.required_properties
    assert "aero/beta-rad" in model.required_properties


def test_a_declared_property_beats_the_metrics_alias(tmp_path):
    """A helicopter that sets aero/ref/area-ft2 to its fuselage area
    means it -- taking the wing area instead scales every term it
    multiplies."""
    aero = (
        """
      <property value="7.5">aero/ref/area-ft2</property>
    """
        + AXIS
    )
    model = write(tmp_path, aero)
    assert model.constants["aero/ref/area-ft2"] == 7.5
    assert model.constants["metrics/Sw-sqft"] == 100.0


def test_a_prefunction_is_visible_to_later_terms(tmp_path):
    aero = """
      <function name="aero/function/k">
        <product><value>2.0</value><value>3.0</value></product>
      </function>
      <axis name="LIFT">
        <function name="aero/coefficient/CL">
          <product>
            <property>aero/function/k</property>
            <value>10.0</value>
          </product>
        </function>
      </axis>
    """
    model = write(tmp_path, aero)
    assert "aero/function/k" not in model.required_properties  # it defines it
    block = model.aerodynamics()
    values = block.coefficients({"aero/alpha-rad": 0.0, "aero/beta-rad": 0.0})
    assert values["aero/function/k"] == 6.0
    assert values["aero/coefficient/CL"] == 60.0


# ---- tables ---------------------------------------------------------------
def table_model(tmp_path, table_xml):
    return write(
        tmp_path,
        f"""<axis name="LIFT">
              <function name="aero/coefficient/CL">{table_xml}</function>
            </axis>""",
    )


def test_a_one_dimensional_table_interpolates_and_clips(tmp_path):
    model = table_model(
        tmp_path,
        """<table>
             <independentVar>aero/alpha-rad</independentVar>
             <tableData>
               0.0   0.0
               1.0   10.0
               2.0   30.0
             </tableData>
           </table>""",
    )
    block = model.aerodynamics()

    def value(alpha):
        return block.coefficients({"aero/alpha-rad": alpha, "aero/beta-rad": 0.0})[
            "aero/coefficient/CL"
        ]

    assert value(0.5) == pytest.approx(5.0)
    assert value(1.5) == pytest.approx(20.0)
    # JSBSim holds the edge value rather than extrapolating
    assert value(-3.0) == pytest.approx(0.0)
    assert value(9.0) == pytest.approx(30.0)


def test_a_two_dimensional_table_reads_rows_then_columns(tmp_path):
    model = table_model(
        tmp_path,
        """<table>
             <independentVar lookup="row">aero/alpha-rad</independentVar>
             <independentVar lookup="column">aero/beta-rad</independentVar>
             <tableData>
                       0.0    1.0
               0.0     0.0    2.0
               1.0    10.0   14.0
             </tableData>
           </table>""",
    )
    block = model.aerodynamics()

    def value(alpha, beta):
        return block.coefficients({"aero/alpha-rad": alpha, "aero/beta-rad": beta})[
            "aero/coefficient/CL"
        ]

    assert value(0.0, 0.0) == pytest.approx(0.0)
    assert value(1.0, 0.0) == pytest.approx(10.0)
    assert value(0.0, 1.0) == pytest.approx(2.0)
    assert value(0.5, 0.5) == pytest.approx(6.5)  # bilinear


def test_a_three_dimensional_table_interpolates_between_its_sheets(tmp_path):
    model = table_model(
        tmp_path,
        """<table>
             <independentVar lookup="row">aero/alpha-rad</independentVar>
             <independentVar lookup="column">aero/beta-rad</independentVar>
             <independentVar lookup="table">velocities/mach</independentVar>
             <tableData breakPoint="0.0">
                       0.0    1.0
               0.0     0.0    0.0
               1.0     0.0    0.0
             </tableData>
             <tableData breakPoint="1.0">
                       0.0    1.0
               0.0    10.0   10.0
               1.0    10.0   10.0
             </tableData>
           </table>""",
    )
    block = model.aerodynamics()

    def value(mach):
        return block.coefficients(
            {"aero/alpha-rad": 0.5, "aero/beta-rad": 0.5, "velocities/mach": mach}
        )["aero/coefficient/CL"]

    assert value(0.0) == pytest.approx(0.0)
    assert value(1.0) == pytest.approx(10.0)
    assert value(0.25) == pytest.approx(2.5)
    assert value(3.0) == pytest.approx(10.0)  # clipped, like every axis


def test_a_single_row_table_is_a_constant(tmp_path):
    model = table_model(
        tmp_path,
        """<table>
             <independentVar>aero/alpha-rad</independentVar>
             <tableData> 0.3  7.0 </tableData>
           </table>""",
    )
    block = model.aerodynamics()
    for alpha in (-1.0, 0.3, 5.0):
        assert block.coefficients({"aero/alpha-rad": alpha, "aero/beta-rad": 0.0})[
            "aero/coefficient/CL"
        ] == pytest.approx(7.0)


# ---- operators ------------------------------------------------------------
@pytest.mark.parametrize(
    "expression, expected",
    [
        ("<product><value>3</value><value>4</value></product>", 12.0),
        ("<sum><value>3</value><value>4</value></sum>", 7.0),
        ("<difference><value>10</value><value>4</value></difference>", 6.0),
        ("<quotient><value>10</value><value>4</value></quotient>", 2.5),
        ("<pow><value>2</value><value>10</value></pow>", 1024.0),
        ("<abs><value>-3.5</value></abs>", 3.5),
        ("<min><value>3</value><value>-1</value></min>", -1.0),
        ("<max><value>3</value><value>-1</value></max>", 3.0),
        ("<sin><value>0</value></sin>", 0.0),
        ("<cos><value>0</value></cos>", 1.0),
        ("<atan2><value>1</value><value>1</value></atan2>", np.pi / 4),
        ("<todegrees><value>3.14159265358979</value></todegrees>", 180.0),
        ("<v>2.5</v>", 2.5),
    ],
)
def test_each_operator(tmp_path, expression, expected):
    model = table_model(tmp_path, expression)
    block = model.aerodynamics()
    assert block.coefficients({"aero/alpha-rad": 0.0, "aero/beta-rad": 0.0})[
        "aero/coefficient/CL"
    ] == pytest.approx(expected)


def test_dividing_by_zero_gives_zero_rather_than_an_exception(tmp_path):
    """JSBSim's own convention, and a deck relies on it at zero
    airspeed."""
    model = table_model(
        tmp_path, "<quotient><value>1</value><value>0</value></quotient>"
    )
    block = model.aerodynamics()
    assert (
        block.coefficients({"aero/alpha-rad": 0.0, "aero/beta-rad": 0.0})[
            "aero/coefficient/CL"
        ]
        == 0.0
    )


# ---- frames ---------------------------------------------------------------
def test_the_wind_to_body_rotation_is_orthonormal():
    for alpha, beta in ((0.0, 0.0), (0.2, -0.1), (1.0, 0.5)):
        matrix = _wind_to_body(alpha, beta)
        assert np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(matrix) == pytest.approx(1.0)


def test_lift_becomes_minus_body_z_at_zero_incidence(tmp_path):
    """Straight and level, lift is up and up is -Z."""
    model = write(tmp_path, AXIS)
    block = model.aerodynamics()
    force, _ = block.forces_and_moments(
        {"aero/alpha-rad": 0.0, "aero/beta-rad": 0.0, "aero/qbar-psf": 10.0}
    )
    assert force[0] == pytest.approx(0.0, abs=1e-12)
    assert force[1] == pytest.approx(0.0, abs=1e-12)
    assert force[2] == pytest.approx(0.0, abs=1e-12)  # alpha is zero, so is CL

    force, _ = block.forces_and_moments(
        {"aero/alpha-rad": 0.1, "aero/beta-rad": 0.0, "aero/qbar-psf": 10.0}
    )
    lift = 10.0 * 100.0 * 0.1 * 5.0
    assert force[2] == pytest.approx(-lift * np.cos(0.1))
    assert force[0] == pytest.approx(-lift * -np.sin(0.1))


def test_the_moment_arm_comes_from_the_cg_and_the_reference_point(tmp_path):
    model = write(
        tmp_path,
        AXIS,
        metrics='<location name="AERORP" unit="IN"><x>0</x><y>0</y><z>0</z></location>',
        mass='<location name="CG" unit="IN"><x>12</x><y>0</y><z>-24</z></location>',
    )
    # structural x runs aft and z runs up, so both flip going to body axes
    assert np.allclose(model.moment_arm, [1.0, 0.0, -2.0])


def test_a_running_cg_overrides_the_static_one(tmp_path):
    """Fuel moves the CG, and the file only records where it started."""
    model = write(
        tmp_path,
        AXIS,
        mass='<location name="CG" unit="IN"><x>12</x><y>0</y><z>0</z></location>',
    )
    block = model.aerodynamics()
    block.forces_and_moments(
        {"aero/alpha-rad": 0.1, "aero/beta-rad": 0.0, "aero/qbar-psf": 10.0}
    )
    assert np.allclose(block.arm(), [1.0, 0.0, 0.0])

    block.forces_and_moments(
        {
            "aero/alpha-rad": 0.1,
            "aero/beta-rad": 0.0,
            "aero/qbar-psf": 10.0,
            "inertia/cg-x-in": 36.0,
        }
    )
    assert np.allclose(block.arm(), [3.0, 0.0, 0.0])


# ---- refusals -------------------------------------------------------------
def test_an_unknown_property_is_named_rather_than_zeroed(tmp_path):
    model = write(tmp_path, AXIS)
    block = model.aerodynamics(strict=True)
    with pytest.raises(KeyError, match="aero/qbar-psf"):
        block.forces_and_moments({"aero/alpha-rad": 0.1, "aero/beta-rad": 0.0})


def test_lenient_mode_records_what_it_substituted(tmp_path):
    model = write(tmp_path, AXIS)
    block = model.aerodynamics(strict=False)
    block.forces_and_moments({"aero/alpha-rad": 0.1, "aero/beta-rad": 0.0})
    assert "aero/qbar-psf" in block.missing


def test_an_unimplemented_operator_is_refused_by_name(tmp_path):
    with pytest.raises(UnsupportedElement, match="ifthen"):
        table_model(tmp_path, "<ifthen><value>1</value></ifthen>")


def test_a_moving_reference_point_is_refused(tmp_path):
    """It changes the point the moments act about, so importing without
    it gives plausible numbers that are wrong."""
    aero = "<aero_ref_pt_shift_x><value>1</value></aero_ref_pt_shift_x>" + AXIS
    with pytest.raises(UnsupportedElement, match="moments act about"):
        write(tmp_path, aero)


def test_stall_limits_are_recorded_but_not_refused(tmp_path):
    """They feed JSBSim's stall warning, not the force build-up -- and
    every aircraft carrying them still cross-validates exactly."""
    aero = "<alphalimits unit='DEG'><min>-5</min><max>16</max></alphalimits>" + AXIS
    model = write(tmp_path, aero)
    assert "aerodynamics/alphalimits" in model.ignored


def test_an_empty_deck_says_where_the_forces_actually_are(tmp_path):
    with pytest.raises(UnsupportedElement, match="empty"):
        write(tmp_path, "")


def test_a_deck_with_no_axis_is_refused(tmp_path):
    with pytest.raises(UnsupportedElement, match="no <axis>"):
        write(tmp_path, "<property value='1'>aero/x</property>")


def test_a_missing_aircraft_lists_what_there_is():
    with pytest.raises(FileNotFoundError):
        load_jsbsim("no-such-aeroplane", root="/definitely/not/here")


# ---- derived properties ---------------------------------------------------
def test_aero_properties_supplies_the_standard_derived_ones(tmp_path):
    model = write(tmp_path, AXIS)
    properties = aero_properties(
        model,
        alpha=0.1,
        beta=-0.05,
        mach=0.4,
        qbar=120.0,
        rates=(0.01, 0.02, 0.03),
        altitude_agl=1500.0,
    )
    assert properties["aero/alpha-deg"] == pytest.approx(np.degrees(0.1))
    assert properties["aero/mag-beta-rad"] == pytest.approx(0.05)
    assert properties["aero/qbar-area"] == pytest.approx(120.0 * 100.0)
    assert properties["aero/h_b-mac-ft"] == pytest.approx(1500.0 / 30.0)

    speed = np.sqrt(2.0 * 120.0 / 0.0023769)
    assert properties["aero/bi2vel"] == pytest.approx(30.0 / (2 * speed))
    assert properties["aero/ci2vel"] == pytest.approx(5.0 / (2 * speed))


def test_the_rate_factors_are_zero_at_rest(tmp_path):
    """b/2V has no airspeed to be referred to, and a rate derivative has
    nothing to act on."""
    model = write(tmp_path, AXIS)
    properties = aero_properties(model, qbar=0.0)
    assert properties["aero/bi2vel"] == 0.0
    assert properties["aero/ci2vel"] == 0.0


# ==============================================================================
# against a live JSBSim
# ==============================================================================
jsbsim = pytest.importorskip("jsbsim")

if jsbsim_root() is None:  # pragma: no cover - depends on the install
    pytest.skip("no JSBSim aircraft data installed", allow_module_level=True)


def flown(name, alpha=4.0, beta=3.0):
    """A JSBSim instance at a fixed, deliberately asymmetric condition --
    rates and controls all nonzero, so no term can hide behind a zero."""
    fdm = jsbsim.FGFDMExec(None)
    fdm.set_debug_level(0)
    fdm.load_model(name)
    # several aircraft declare an <output> section and would otherwise
    # scatter CSV files through whatever directory pytest ran in
    fdm.disable_output()
    fdm["ic/h-sl-ft"] = 8000.0
    fdm["ic/vc-kts"] = 200.0
    fdm["ic/alpha-deg"] = alpha
    fdm["ic/beta-deg"] = beta
    fdm["ic/p-rad_sec"] = 0.05
    fdm["ic/q-rad_sec"] = 0.03
    fdm["ic/r-rad_sec"] = -0.02
    fdm.run_ic()
    fdm["fcs/elevator-cmd-norm"] = 0.15
    fdm["fcs/aileron-cmd-norm"] = -0.2
    fdm["fcs/rudder-cmd-norm"] = 0.1
    for _ in range(3):
        fdm.run()
    return fdm


def properties_from(fdm, model):
    values = {}
    for name in model.required_properties:
        try:
            values[name] = fdm[name]
        except Exception:  # a deck may read a property its own systems make
            pass
    for axis in "xyz":
        values[f"inertia/cg-{axis}-in"] = fdm[f"inertia/cg-{axis}-in"]
    return values


@pytest.mark.parametrize("name", SAMPLE)
def test_forces_and_moments_match_a_live_jsbsim(name):
    """The specification, checked against the implementation that owns
    the format: same state in, same six numbers out."""
    if name not in list_aircraft():
        pytest.skip(f"{name} is not in this JSBSim's aircraft directory")

    fdm = flown(name)
    model = load_jsbsim(name)
    block = model.aerodynamics(strict=False)
    force, moment = block.forces_and_moments(properties_from(fdm, model))

    expected_force = np.array(
        [
            fdm["forces/fbx-aero-lbs"],
            fdm["forces/fby-aero-lbs"],
            fdm["forces/fbz-aero-lbs"],
        ]
    )
    expected_moment = np.array(
        [
            fdm["moments/l-aero-lbsft"],
            fdm["moments/m-aero-lbsft"],
            fdm["moments/n-aero-lbsft"],
        ]
    )
    assert not block.missing, f"unsupplied properties: {sorted(block.missing)}"
    assert np.allclose(force, expected_force, rtol=1e-9, atol=1e-6)
    assert np.allclose(moment, expected_moment, rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("name", ["737", "f16"])
def test_every_term_matches_the_one_jsbsim_publishes(name):
    """Not just the totals. A disagreement should be traceable to one
    coefficient, which is what `coefficients()` is for."""
    if name not in list_aircraft():
        pytest.skip(f"{name} is not installed")

    fdm = flown(name)
    model = load_jsbsim(name)
    block = model.aerodynamics(strict=False)
    mine = block.coefficients(properties_from(fdm, model))

    compared = 0
    for term, value in mine.items():
        if not term.startswith("aero/coefficient/"):
            continue
        assert value == pytest.approx(fdm[term], rel=1e-9, abs=1e-9), term
        compared += 1
    assert compared > 5


def test_the_catalogue_parses_or_says_why():
    """Every shipped aircraft either imports or raises a refusal naming
    the feature -- never a partial model."""
    names = list_aircraft()
    assert len(names) > 20

    imported, refused = 0, {}
    for name in names:
        try:
            model = load_jsbsim(name)
        except UnsupportedElement as exc:
            refused[name] = str(exc)
            continue
        assert model.axes, name
        assert model.terms, name
        imported += 1

    assert imported >= 50, f"only {imported} imported; refused {sorted(refused)}"
    for name, reason in refused.items():
        assert any(
            phrase in reason
            for phrase in ("empty", "4-D", "moments act about", "no <axis>")
        ), f"{name}: unexplained refusal {reason}"


def test_the_block_is_wired_by_its_declared_ports():
    """The port list is derived from the file, so driving the block
    through `output()` must give what the direct call gives."""
    model = load_jsbsim("T37")
    fdm = flown("T37")
    block = model.aerodynamics(strict=False)

    values = properties_from(fdm, model)
    direct = np.concatenate(block.forces_and_moments(values))
    through_ports = block.output(
        0.0, np.array([values.get(name, 0.0) for name in block.required])
    )
    # the port path cannot see inertia/cg-*-in, so compare against the
    # same call made without it
    static = dict(values)
    for axis in "xyz":
        static.pop(f"inertia/cg-{axis}-in")
    assert np.allclose(through_ports, np.concatenate(block.forces_and_moments(static)))
    assert direct.shape == (6,)
    assert isinstance(block, JSBSimAerodynamics)


# ==============================================================================
# the aircraft
# ==============================================================================
FLIGHT = [
    # aircraft, weight lb, true airspeed ft/s, altitude ft, expected L/D band
    ("737", 90000.0, 450.0, 20000.0, (12.0, 30.0)),
    ("B747", 550000.0, 700.0, 30000.0, (12.0, 30.0)),
    ("c172p", 2300.0, 180.0, 5000.0, (6.0, 16.0)),
    ("f16", 20500.0, 600.0, 15000.0, (5.0, 14.0)),
    ("X15", 15000.0, 1200.0, 60000.0, (2.0, 8.0)),
]


def aircraft(name, weight):
    return JSBSimAircraft(load_jsbsim(name), weight_lbs=weight, name=name)


def flown_system(block, u):
    """`block` with every input port held at the trimmed value."""
    system = System()
    system.add(block)
    for port in range(block.num_inputs):
        source = system.add(Constant(float(u[port]), name=f"u{port}"))
        system.connect(source, 0, block, port)
    return system.compile()


# ---- quaternion helpers ---------------------------------------------------
def test_the_euler_conversions_invert_each_other():
    rng = np.random.default_rng(0)
    for _ in range(30):
        angles = rng.uniform(-1.0, 1.0, 3) * np.array([np.pi, np.pi / 2.5, np.pi])
        recovered = euler_from_quaternion(quaternion_from_euler(*angles))
        assert np.allclose(recovered, angles, atol=1e-12)


def test_the_attitude_matrix_is_a_rotation():
    for angles in ((0, 0, 0), (0.3, -0.2, 1.1), (np.pi / 2, 0.4, -2.0)):
        matrix = body_to_inertial(quaternion_from_euler(*angles))
        assert np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(matrix) == pytest.approx(1.0)


def test_level_pitch_puts_the_nose_where_it_was_asked():
    quaternion = quaternion_from_euler(0.0, np.radians(10.0), 0.0)
    # body x, rotated into the inertial frame, should point 10 degrees up
    forward = body_to_inertial(quaternion) @ np.array([1.0, 0.0, 0.0])
    assert np.arcsin(-forward[2]) == pytest.approx(np.radians(10.0))


# ---- ports ----------------------------------------------------------------
def test_the_state_derived_properties_are_not_ports():
    """The aircraft knows its own alpha; asking for it would be asking
    the caller to compute the thing the block exists to compute."""
    block = aircraft("737", 90000.0)
    for prop in (
        "aero/alpha-rad",
        "aero/qbar-psf",
        "velocities/mach",
        "aero/bi2vel",
        "inertia/weight-lbs",
    ):
        assert prop not in block.control_ports
    assert any("elevator" in port for port in block.control_ports)


def test_the_external_ports_come_last_and_are_six():
    block = aircraft("737", 90000.0)
    names = [port.name for port in block.inputs]
    assert names[: len(block.control_ports)] == block.control_ports
    assert names[len(block.control_ports) :] == [
        "Fx_ext",
        "Fy_ext",
        "Fz_ext",
        "L_ext",
        "M_ext",
        "N_ext",
    ]


def test_alphadot_stays_a_port_rather_than_being_guessed():
    """It depends on the force that depends on it. JSBSim uses the last
    step's value; here it is wired, or it is zero and says so."""
    block = aircraft("737", 90000.0)
    assert "aero/alphadot-rad_sec" in block.control_ports


# ---- the flight condition -------------------------------------------------
def test_the_condition_comes_back_out_of_the_state():
    block = aircraft("c172p", 2300.0)
    x = block.steady_state(vt=250.0, altitude=8000.0, alpha=0.1)
    vt, alpha, beta, mach, qbar, rho = block.condition(x)
    assert vt == pytest.approx(250.0)
    assert alpha == pytest.approx(0.1)
    assert beta == pytest.approx(0.0, abs=1e-12)
    assert qbar == pytest.approx(0.5 * rho * 250.0**2)
    assert 0.0 < mach < 0.4


def test_sideslip_shows_up_in_beta():
    block = aircraft("c172p", 2300.0)
    x = block.steady_state(vt=200.0, altitude=5000.0)
    x[1] = 20.0  # a lateral velocity component
    _, _, beta, _, _, _ = block.condition(x)
    assert beta == pytest.approx(np.arcsin(20.0 / np.linalg.norm(x[:3])))


def test_the_rate_factors_use_true_airspeed():
    """b/2V, not b over whatever speed sea-level density implies -- at
    altitude those differ by tens of percent, and every rate derivative
    scales with it."""
    block = aircraft("737", 90000.0)
    x = block.steady_state(vt=450.0, altitude=30000.0)
    values = block.properties(x)
    span = block.model.constants["metrics/bw-ft"]
    assert values["aero/bi2vel"] == pytest.approx(span / (2.0 * 450.0))


# ---- forces ---------------------------------------------------------------
def test_gravity_acts_down_the_body_z_axis_when_level():
    block = aircraft("c172p", 2300.0)
    x = block.steady_state(vt=0.0, altitude=5000.0)
    force, _ = block.forces(x, np.zeros(block.num_inputs))
    # no airspeed, so nothing but weight
    assert force[0] == pytest.approx(0.0, abs=1e-9)
    assert force[1] == pytest.approx(0.0, abs=1e-9)
    assert force[2] == pytest.approx(2300.0, rel=1e-12)


def test_gravity_rotates_with_the_aeroplane():
    """Nose up, and part of the weight moves onto the body x axis."""
    block = aircraft("c172p", 2300.0)
    x = block.steady_state(vt=0.0, altitude=5000.0)
    x[3:7] = quaternion_from_euler(0.0, np.radians(30.0), 0.0)
    force, _ = block.forces(x, np.zeros(block.num_inputs))
    assert force[0] == pytest.approx(-2300.0 * np.sin(np.radians(30.0)))
    assert force[2] == pytest.approx(2300.0 * np.cos(np.radians(30.0)))


def test_the_external_ports_add_straight_on():
    block = aircraft("737", 90000.0)
    x = block.steady_state(vt=400.0, altitude=10000.0, alpha=0.05)
    quiet = np.zeros(block.num_inputs)
    pushed = quiet.copy()
    pushed[len(block.control_ports)] = 5000.0  # Fx_ext
    pushed[len(block.control_ports) + 4] = 1234.0  # M_ext

    force_a, moment_a = block.forces(x, quiet)
    force_b, moment_b = block.forces(x, pushed)
    assert force_b[0] - force_a[0] == pytest.approx(5000.0)
    assert moment_b[1] - moment_a[1] == pytest.approx(1234.0)


def test_a_free_fall_accelerates_at_one_g():
    block = aircraft("c172p", 2300.0)
    x = block.steady_state(vt=0.0, altitude=5000.0)
    dx = block.derivative(0.0, x, np.zeros(block.num_inputs))
    assert dx[2] == pytest.approx(32.174049, rel=1e-9)  # w_dot, body z is down


# ---- trim -----------------------------------------------------------------
@pytest.mark.parametrize("name, weight, vt, altitude, ld_band", FLIGHT)
def test_level_trim_closes_its_three_equations(name, weight, vt, altitude, ld_band):
    if name not in list_aircraft():
        pytest.skip(f"{name} is not installed")

    block = aircraft(name, weight)
    x, u = block.trim_level(vt=vt, altitude=altitude)
    dx = block.derivative(0.0, x, u)

    assert abs(dx[0]) < 1e-8, "u_dot"
    assert abs(dx[2]) < 1e-8, "w_dot"
    assert abs(dx[8]) < 1e-8, "q_dot"
    # and the condition really is the one asked for
    trimmed_vt, alpha, beta, _, _, _ = block.condition(x)
    assert trimmed_vt == pytest.approx(vt)
    assert beta == pytest.approx(0.0, abs=1e-12)
    assert abs(np.degrees(alpha)) < 20.0


@pytest.mark.parametrize("name, weight, vt, altitude, ld_band", FLIGHT)
def test_the_trimmed_thrust_implies_a_believable_lift_to_drag(
    name, weight, vt, altitude, ld_band
):
    """In level flight thrust equals drag and lift equals weight, so the
    trimmed thrust *is* the lift-to-drag ratio -- and that is a number
    with well known values per aircraft class."""
    if name not in list_aircraft():
        pytest.skip(f"{name} is not installed")

    block = aircraft(name, weight)
    _, u = block.trim_level(vt=vt, altitude=altitude)
    thrust = u[len(block.control_ports)]
    assert thrust > 0.0
    lift_to_drag = weight / thrust
    assert ld_band[0] < lift_to_drag < ld_band[1], f"L/D {lift_to_drag:.1f}"


@pytest.mark.parametrize("name, weight, vt, altitude, _band", FLIGHT)
def test_a_trimmed_aeroplane_flies_hands_off(name, weight, vt, altitude, _band):
    """The real test of a trim: let go for half a minute and nothing
    should move."""
    if name not in list_aircraft():
        pytest.skip(f"{name} is not installed")

    block = aircraft(name, weight)
    x, u = block.trim_level(vt=vt, altitude=altitude)
    block.x0 = x
    system = flown_system(block, u)

    result = Simulator(system, method="RK45", rtol=1e-10, atol=1e-12).run(0.0, 30.0)
    index = system.blocks_spec[block].output_index
    altitude_history = result.y[index[12]]
    speed_history = result.y[index[13]]

    assert np.max(np.abs(altitude_history - altitude)) < 1.0
    assert np.max(np.abs(speed_history - vt)) < 0.1
    # and the quaternion has not drifted off the unit sphere
    assert np.max(np.abs(result.y[index[23]] - 1.0)) < 1e-9


def test_climbing_costs_more_thrust_than_level_flight():
    """gamma is just another trim, and it should need thrust to hold."""
    block = aircraft("737", 90000.0)
    _, level = block.trim_level(vt=450.0, altitude=20000.0, gamma=0.0)
    x, climb = block.trim_level(vt=450.0, altitude=20000.0, gamma=np.radians(5.0))

    thrust = len(block.control_ports)
    assert climb[thrust] > level[thrust]
    # and the flight path really is 5 degrees up
    velocity = body_to_inertial(x[3:7]) @ x[:3]
    assert np.arcsin(-velocity[2] / 450.0) == pytest.approx(np.radians(5.0), abs=1e-6)


def test_a_trim_below_flying_speed_is_refused():
    """There IS a mathematically exact trim down there -- thrust is
    unlimited along the body x axis, so the solver stands the aeroplane
    on its tail and hovers. The angle of attack limit is what turns that
    into a refusal instead of an answer."""
    block = aircraft("737", 90000.0)
    with pytest.raises(RuntimeError, match="past the 25 deg limit"):
        block.trim_level(vt=40.0, altitude=20000.0)

    # and it can be overridden by someone who means it
    x, u = block.trim_level(vt=40.0, altitude=20000.0, alpha_limit=np.pi)
    assert abs(block.derivative(0.0, x, u)[2]) < 1e-8


def test_the_pitch_control_can_be_named():
    block = aircraft("737", 90000.0)
    x, u = block.trim_level(
        vt=450.0, altitude=20000.0, pitch_control="fcs/elevator-pos-rad"
    )
    assert abs(block.derivative(0.0, x, u)[8]) < 1e-8

    with pytest.raises(ValueError, match="not a control port"):
        block.trim_level(vt=450.0, altitude=20000.0, pitch_control="fcs/nonsense")


def test_other_controls_can_be_held_at_a_value_through_the_trim():
    block = aircraft("737", 90000.0)
    _, clean = block.trim_level(vt=450.0, altitude=20000.0)
    _, flapped = block.trim_level(
        vt=450.0, altitude=20000.0, controls={"fcs/flap-pos-norm": 1.0}
    )
    flap = block.control_ports.index("fcs/flap-pos-norm")
    assert clean[flap] == 0.0
    assert flapped[flap] == 1.0
    # flaps down at cruise speed: more lift, so less alpha is needed
    assert not np.allclose(clean, flapped)

    with pytest.raises(ValueError, match="not control ports"):
        block.trim_level(vt=450.0, altitude=20000.0, controls={"nope": 1.0})


# ---- linearized behaviour --------------------------------------------------
def test_the_short_period_is_where_a_transport_short_period_should_be():
    """Trim, linearize with the library's own tools, and look at the
    modes: a 737 at cruise has a short period of order 1 rad/s and a
    slow, lightly damped phugoid well below it."""
    from blocksim.analysis import damp, linearize

    block = aircraft("737", 90000.0)
    x, u = block.trim_level(vt=450.0, altitude=20000.0)
    block.x0 = x
    system = flown_system(block, u)

    elevator = block.control_ports.index("fcs/elevator-pos-rad")
    sources = [b for b in system.blocks if b.name == f"u{elevator}"]
    model = linearize(system, x, inputs=[(sources[0], 0)], outputs=[(block, 14)])
    poles, wn, zeta, _ = damp(model)

    oscillatory = [
        k for k in range(len(poles)) if poles[k].imag > 1e-6 and poles[k].real < 0.0
    ]
    assert oscillatory, "a trimmed aeroplane should have oscillatory modes"

    short_period = max(oscillatory, key=lambda k: wn[k])
    assert 0.5 < wn[short_period] < 4.0
    assert 0.05 < zeta[short_period] < 1.0
    # everything is stable, which a transport at cruise had better be
    assert np.max(poles.real) < 1e-6


# ---- construction ---------------------------------------------------------
def test_the_weight_and_inertia_can_be_overridden():
    model = load_jsbsim("737")
    from_file = JSBSimAircraft(model)
    assert from_file.weight_lbs == pytest.approx(model.mass_slugs * 32.174049)

    heavier = JSBSimAircraft(model, weight_lbs=120000.0)
    assert heavier.weight_lbs == 120000.0
    assert heavier.mass_slugs == pytest.approx(120000.0 / 32.174049)


def test_a_singular_inertia_tensor_is_refused():
    model = load_jsbsim("737")
    with pytest.raises(ValueError, match="positive definite"):
        JSBSimAircraft(model, inertia=np.diag([1.0, -1.0, 1.0]))


def test_the_block_runs_through_its_ports():
    """`output()` driven by the port vector must agree with the direct
    calls, or the wiring means something different from the API."""
    block = aircraft("c172p", 2300.0)
    x, u = block.trim_level(vt=180.0, altitude=5000.0)
    out = block.output(0.0, x, u)

    assert out.shape == (29,)
    vt, alpha, beta, _, qbar, _ = block.condition(x)
    assert out[13] == pytest.approx(vt)
    assert out[14] == pytest.approx(alpha)
    assert out[15] == pytest.approx(beta)
    assert out[16] == pytest.approx(qbar)
    assert out[23] == pytest.approx(1.0)  # quaternion norm

    force, moment = block.aerodynamic_load(x, u)
    assert np.allclose(out[24:27], force)
    assert np.allclose(out[27:29], moment[:2])


def test_load_factor_is_one_g_in_level_flight():
    """An accelerometer in trimmed level flight reads 1 g, because the
    lift it is measuring is holding the aeroplane up."""
    block = aircraft("737", 90000.0)
    x, u = block.trim_level(vt=450.0, altitude=20000.0)
    assert block.output(0.0, x, u)[22] == pytest.approx(1.0, rel=0.05)
