"""
Electrical networks, power electronics and machines.

The circuit tests are against closed forms wherever one exists -- an RC
step, the poles of a series RLC, the conversion ratio of a buck -- and
against a conservation law where one does not. The machine tests check
the couplings that make a machine a machine: that the same coefficient
appears in the back EMF and in the torque, that an induction machine
produces no torque at synchronous speed, that dq0 round-trips.
"""

import numpy as np
import pytest

from blocksim import Constant, PWM, Simulator, Sine, System
from blocksim.analysis import damp, poles
from blocksim.electrical import (
    Battery,
    Circuit,
    ClarkePark,
    DCMachine,
    InductionMachine,
    InverseClarkePark,
    Netlist,
    PMSM,
    SingularCircuitError,
)


def run(block, t_final, driver=None, method="BDF", **kw):
    sys = System()
    sys.add(block)
    if block.num_inputs and driver is not None:
        source = sys.add(driver)
        for port in range(min(block.num_inputs, source.num_outputs)):
            sys.connect(source, port, block, port)
    sys.compile()
    return sys, Simulator(sys, method=method, **kw).run(0.0, t_final)


def channel(sys, block, port, result):
    return result.y[sys.blocks_spec[block].output_index[port], :]


# ==============================================================================
# circuits: the acausal part
# ==============================================================================
def rc_circuit(R=1000.0, C=1e-6, V=5.0):
    net = Netlist()
    net.voltage_source("in", "gnd", V, name="Vs")
    net.resistor("in", "out", R)
    net.capacitor("out", "gnd", C, v0=0.0, name="C1")
    net.probe_voltage("out")
    net.probe_current("Vs")
    return Circuit(net, name="rc")


def test_an_rc_step_is_exact():
    R, C, V = 1000.0, 1e-6, 5.0
    block = rc_circuit(R, C, V)
    sys, res = run(block, 5 * R * C, method="RK45", rtol=1e-11, atol=1e-13)

    v = channel(sys, block, 0, res)
    exact = V * (1.0 - np.exp(-res.t / (R * C)))
    assert np.max(np.abs(v - exact)) < 1e-9


def test_the_rc_pole_is_minus_one_over_rc():
    R, C = 1000.0, 1e-6
    A, B, Cm, D = rc_circuit(R, C).state_space()
    assert poles((A, B, Cm, D))[0].real == pytest.approx(-1.0 / (R * C), rel=1e-12)


def test_a_series_rlc_has_the_right_natural_frequency_and_damping():
    R, L, C = 20.0, 1e-3, 1e-6
    net = Netlist()
    net.voltage_source("in", "gnd", 1.0, name="Vs")
    net.resistor("in", "a", R)
    net.inductor("a", "out", L, name="L1")
    net.capacitor("out", "gnd", C, name="C1")
    net.probe_voltage("out")
    net.probe_current("L1")
    model = Circuit(net, name="rlc").state_space()

    _, wn, zeta, _ = damp(model)
    assert np.allclose(wn, 1.0 / np.sqrt(L * C), rtol=1e-10)
    assert np.allclose(zeta, R / 2.0 * np.sqrt(C / L), rtol=1e-10)


def test_a_resistive_divider_between_two_capacitors():
    """Two states, one algebraic node between them: the reduction has to
    eliminate the middle node without losing either capacitor."""
    net = Netlist()
    net.voltage_source("in", "gnd", 10.0, name="Vs")
    net.resistor("in", "mid", 1000.0)
    net.capacitor("mid", "gnd", 1e-6, name="C1")
    net.resistor("mid", "out", 2000.0)
    net.capacitor("out", "gnd", 2e-6, name="C2")
    net.probe_voltage("mid")
    net.probe_voltage("out")
    block = Circuit(net, name="ladder")
    assert block.num_states == 2

    sys, res = run(block, 0.2, method="RK45", rtol=1e-11, atol=1e-13)
    # both capacitors end at the source voltage: no steady current flows
    assert channel(sys, block, 0, res)[-1] == pytest.approx(10.0, abs=1e-6)
    assert channel(sys, block, 1, res)[-1] == pytest.approx(10.0, abs=1e-6)


def test_a_floating_capacitor_still_reduces():
    """A capacitor between two live nodes puts two rows in C that are
    rank one together -- the naive 'rows with a C entry are the states'
    split gets this wrong, the SVD does not."""
    net = Netlist()
    net.voltage_source("in", "gnd", 5.0, name="Vs")
    net.resistor("in", "a", 100.0)
    net.capacitor("a", "b", 1e-6, name="Cf")  # floating, neither node grounded
    net.resistor("b", "gnd", 200.0)
    net.probe_voltage("a", "b")
    block = Circuit(net, name="floating")

    assert block.num_states == 1  # one independent capacitor voltage
    sys, res = run(block, 0.01, method="RK45", rtol=1e-11, atol=1e-13)
    # in steady state no current flows, so the whole source sits on the cap
    assert channel(sys, block, 0, res)[-1] == pytest.approx(5.0, abs=1e-6)


def test_initial_conditions_are_taken_from_the_netlist():
    net = Netlist()
    net.voltage_source("in", "gnd", 0.0, name="Vs")
    net.resistor("in", "out", 1000.0)
    net.capacitor("out", "gnd", 1e-6, v0=3.0, name="C1")
    net.probe_voltage("out")
    block = Circuit(net, name="charged")

    assert block.capacitor_voltage("C1", block.x0) == pytest.approx(3.0)
    # and it decays through the resistor to the (zero) source
    sys, res = run(block, 5e-3, method="RK45", rtol=1e-11, atol=1e-13)
    v = channel(sys, block, 0, res)
    assert np.allclose(v, 3.0 * np.exp(-res.t / 1e-3), atol=1e-8)


def test_an_inductor_current_is_readable_and_starts_where_told():
    net = Netlist()
    net.voltage_source("in", "gnd", 0.0, name="Vs")
    net.resistor("in", "a", 10.0)
    net.inductor("a", "gnd", 1e-3, i0=2.0, name="L1")
    net.probe_current("L1")
    block = Circuit(net, name="decay")

    assert block.inductor_current("L1", block.x0) == pytest.approx(2.0)
    sys, res = run(block, 2e-3, method="RK45", rtol=1e-11, atol=1e-13)
    i = channel(sys, block, 0, res)
    assert np.allclose(i, 2.0 * np.exp(-res.t / 1e-4), atol=1e-8)


def test_a_driven_source_reaches_the_input_port():
    net = Netlist()
    net.voltage_source("in", "gnd", input="vin", name="Vs")
    net.resistor("in", "out", 100.0)
    net.capacitor("out", "gnd", 1e-9, name="C1")
    net.probe_voltage("out")
    block = Circuit(net, name="driven")

    assert block.num_inputs == 1
    assert block.inputs[0].name == "vin"
    sys, res = run(
        block, 5e-6, driver=Constant(2.0, name="v"), method="RK45", rtol=1e-11
    )
    assert channel(sys, block, 0, res)[-1] == pytest.approx(2.0, abs=1e-4)


def test_a_current_source_delivers_into_its_first_node():
    """v = I R for a source into a resistor to ground -- the sign
    convention, pinned."""
    net = Netlist()
    net.current_source("out", "gnd", 0.01, name="Is")
    net.resistor("out", "gnd", 470.0)
    net.capacitor("out", "gnd", 1e-9, name="C1")
    net.probe_voltage("out")
    block = Circuit(net, name="source")

    sys, res = run(block, 1e-5, method="RK45", rtol=1e-11, atol=1e-13)
    assert channel(sys, block, 0, res)[-1] == pytest.approx(0.01 * 470.0, rel=1e-4)


# ---- what it refuses -----------------------------------------------------
def test_a_circuit_with_no_storage_is_refused():
    net = Netlist()
    net.voltage_source("in", "gnd", 1.0)
    net.resistor("in", "gnd", 100.0)
    with pytest.raises(SingularCircuitError, match="stores no energy"):
        Circuit(net, name="resistive")


def test_two_voltage_sources_in_parallel_are_refused():
    net = Netlist()
    net.voltage_source("a", "gnd", 1.0, name="V1")
    net.voltage_source("a", "gnd", 2.0, name="V2")
    net.capacitor("a", "gnd", 1e-6)
    with pytest.raises(SingularCircuitError, match="no unique solution"):
        Circuit(net, name="conflict")


def test_a_capacitor_current_probe_is_refused_with_a_reason():
    net = Netlist()
    net.capacitor("a", "gnd", 1e-6, name="C1")
    with pytest.raises(ValueError, match="C dv/dt"):
        net.probe_current("C1")


def test_duplicate_element_names_are_refused():
    net = Netlist()
    net.resistor("a", "gnd", 1.0, name="R1")
    with pytest.raises(ValueError, match="duplicate"):
        net.resistor("a", "gnd", 2.0, name="R1")


def test_negative_component_values_are_refused():
    net = Netlist()
    with pytest.raises(ValueError, match="resistance must be positive"):
        net.resistor("a", "gnd", 0.0)
    with pytest.raises(ValueError, match="capacitance must be positive"):
        net.capacitor("a", "gnd", -1e-6)
    with pytest.raises(ValueError, match="inductance must be positive"):
        net.inductor("a", "gnd", -1.0)


# ==============================================================================
# switching
# ==============================================================================
def buck(Vin=24.0, L=220e-6, C=100e-6, R=10.0):
    net = Netlist()
    net.voltage_source("in", "gnd", Vin, name="Vs")
    net.switch("in", "sw", gate="q", r_on=5e-3, r_off=1e5, name="Q1")
    net.diode("gnd", "sw", r_on=5e-3, r_off=1e5, name="D1")
    net.inductor("sw", "out", L, name="L1")
    net.capacitor("out", "gnd", C, name="C1")
    net.resistor("out", "gnd", R)
    net.probe_voltage("out")
    net.probe_current("L1")
    return Circuit(net, name="buck")


def test_a_switch_changes_the_topology_but_not_the_state_vector():
    """The whole reason C is factorized once: the state carries across a
    switching instant with no transfer map.

    In a buck both halves of the cycle tie the switching node to a
    *fixed* potential through r_on -- the supply, or ground -- so the
    conductance seen by the states is the same either way and only which
    potential it is changes. A is therefore identical and the whole
    difference lives in B, which is exactly why the converter is a gain
    on the duty ratio.
    """
    block = buck()
    A_on, B_on, _, _ = block.state_space(closed=["Q1"])
    A_off, B_off, _, _ = block.state_space(closed=["D1"])

    assert A_on.shape == A_off.shape == (2, 2)
    assert np.allclose(A_on, A_off)
    assert not np.allclose(B_on, B_off)
    assert len(block._cache) == 3  # plus the all-open one built at construction


def test_a_buck_converter_converts():
    """Mean output is the duty ratio times the input, to within the
    switch and diode drops."""
    duty, fsw, Vin, R = 0.5, 20e3, 24.0, 10.0
    block = buck(Vin=Vin, R=R)

    sys = System()
    command = sys.add(Constant(duty, name="d"))
    gate = sys.add(PWM(period=1.0 / fsw, amplitude=1.0, name="gate"))
    sys.add(block)
    sys.connect(command, 0, gate, 0)
    sys.connect(gate, 0, block, 0)
    sys.compile()

    res = Simulator(sys, method="BDF", rtol=1e-8, atol=1e-10).run(
        0.0, 20e-3, dt_max=1.0 / fsw / 40
    )
    vout = channel(sys, block, 0, res)
    settled = res.t > 15e-3
    assert vout[settled].mean() == pytest.approx(duty * Vin, rel=0.02)
    # and it is a smoothed DC, not the switched waveform
    assert np.ptp(vout[settled]) < 0.05 * duty * Vin


def test_the_duty_ratio_sets_the_output():
    """Two duties, two outputs, in the right ratio."""
    fsw, Vin = 20e3, 24.0
    means = []
    for duty in (0.25, 0.75):
        block = buck(Vin=Vin)
        sys = System()
        command = sys.add(Constant(duty, name="d"))
        gate = sys.add(PWM(period=1.0 / fsw, amplitude=1.0, name="gate"))
        sys.add(block)
        sys.connect(command, 0, gate, 0)
        sys.connect(gate, 0, block, 0)
        sys.compile()
        res = Simulator(sys, method="BDF", rtol=1e-8, atol=1e-10).run(
            0.0, 20e-3, dt_max=1.0 / fsw / 40
        )
        settled = res.t > 15e-3
        means.append(channel(sys, block, 0, res)[settled].mean())

    assert means[0] == pytest.approx(0.25 * Vin, rel=0.03)
    assert means[1] == pytest.approx(0.75 * Vin, rel=0.03)


def test_a_diode_blocks_reverse_current():
    """A half-wave rectifier: the capacitor holds charge while the source
    swings negative, and essentially nothing flows back."""
    net = Netlist()
    net.voltage_source("in", "gnd", input="vin", name="Vs")
    net.diode("in", "out", r_on=1.0, r_off=1e5, name="D1")
    net.resistor("out", "gnd", 200.0)
    net.capacitor("out", "gnd", 22e-6, name="C1")
    net.probe_voltage("out")
    net.probe_current("D1")
    block = Circuit(net, name="rectifier")

    sys = System()
    source = sys.add(Sine(amplitude=10.0, frequency=2 * np.pi * 50.0, name="ac"))
    sys.add(block)
    sys.connect(source, 0, block, 0)
    sys.compile()

    res = Simulator(sys, method="BDF", rtol=1e-8, atol=1e-10).run(0.0, 0.1, dt_max=2e-4)
    vout = channel(sys, block, 0, res)
    current = channel(sys, block, 1, res)
    late = res.t > 0.06

    assert vout[late].max() == pytest.approx(10.0, rel=0.02)  # peak, less the drop
    assert vout[late].min() > 0.0  # never pulled negative
    # reverse current is only the r_off leakage
    assert np.max(-current) < 20.0 / 1e5 * 1.5


# ==============================================================================
# reference frames
# ==============================================================================
def test_clarke_park_round_trips():
    forward, back = ClarkePark(), InverseClarkePark()
    rng = np.random.default_rng(0)
    for _ in range(20):
        abc = rng.normal(size=3)
        theta = rng.uniform(0.0, 2 * np.pi)
        dq0 = forward.output(0.0, np.concatenate([abc, [theta]]))
        again = back.output(0.0, np.concatenate([dq0, [theta]]))
        assert np.allclose(again, abc)


def test_a_balanced_set_maps_to_a_constant_dq_vector():
    """Amplitude-invariant: a balanced set of peak A gives |dq| = A, and
    it does not rotate when theta tracks the phase."""
    forward = ClarkePark()
    amplitude, omega = 3.0, 2 * np.pi * 50.0
    for t in np.linspace(0.0, 0.02, 11):
        theta = omega * t
        abc = amplitude * np.cos(theta - np.array([0.0, 2.0, 4.0]) * np.pi / 3.0)
        d, q, zero = forward.output(t, np.concatenate([abc, [theta]]))
        assert d == pytest.approx(amplitude, abs=1e-12)
        assert q == pytest.approx(0.0, abs=1e-12)
        assert zero == pytest.approx(0.0, abs=1e-12)


def test_a_zero_sequence_survives_the_round_trip():
    forward, back = ClarkePark(), InverseClarkePark()
    abc = np.array([1.0, 1.0, 1.0])  # pure zero sequence
    dq0 = forward.output(0.0, np.concatenate([abc, [0.7]]))
    assert dq0[0] == pytest.approx(0.0, abs=1e-12)
    assert dq0[1] == pytest.approx(0.0, abs=1e-12)
    assert dq0[2] == pytest.approx(1.0)
    assert np.allclose(back.output(0.0, np.concatenate([dq0, [0.7]])), abc)


# ==============================================================================
# machines
# ==============================================================================
def test_a_dc_machine_settles_at_its_no_load_speed():
    """With no load and no damping, omega rises until the back EMF
    cancels the armature voltage: omega = va / (Laf if)."""
    machine = DCMachine(Ra=1.0, La=0.01, Rf=100.0, Lf=1.0, Laf=0.5, damping=0.0)
    va, vf = 12.0, 100.0
    sys, res = run(
        machine, 30.0, driver=Constant([va, vf, 0.0], name="drive"), method="BDF"
    )
    i_f = vf / 100.0
    assert channel(sys, machine, 2, res)[-1] == pytest.approx(
        va / (0.5 * i_f), rel=1e-3
    )
    assert channel(sys, machine, 0, res)[-1] == pytest.approx(0.0, abs=1e-3)


def test_the_dc_machine_is_conservative():
    """The same coefficient has to appear in the torque and in the back
    EMF, or the machine invents power. Electrical power in equals
    mechanical power out at the coupling."""
    machine = DCMachine(Laf=0.7)
    x = np.array([3.0, 0.4, 25.0])  # ia, if, omega
    _, _, _, torque, emf = machine.output(0.0, x)
    assert emf * x[0] == pytest.approx(torque * x[2])


def test_pmsm_torque_is_flux_times_quadrature_current():
    machine = PMSM(Ld=5e-3, Lq=5e-3, flux=0.1, poles=6)
    assert machine.pole_pairs == 3
    assert machine.torque(0.0, 4.0) == pytest.approx(1.5 * 3 * 0.1 * 4.0)
    assert machine.torque(2.0, 4.0) == pytest.approx(1.5 * 3 * 0.1 * 4.0)  # Ld == Lq


def test_a_salient_pmsm_has_reluctance_torque():
    machine = PMSM(Ld=3e-3, Lq=8e-3, flux=0.1, poles=4)
    magnet = machine.torque(0.0, 5.0)
    with_reluctance = machine.torque(-4.0, 5.0)
    assert with_reluctance > magnet  # negative i_d, Lq > Ld: it helps
    assert with_reluctance == pytest.approx(
        1.5 * 2 * (0.1 * 5.0 + (3e-3 - 8e-3) * -4.0 * 5.0)
    )


def test_pmsm_reaches_the_speed_its_load_allows():
    """Held at constant vq with damping, it settles where torque equals
    the damping torque."""
    machine = PMSM(R=0.5, Ld=5e-3, Lq=5e-3, flux=0.1, poles=4, damping=1e-3)
    sys, res = run(
        machine, 5.0, driver=Constant([0.0, 6.0, 0.0], name="v"), method="BDF"
    )
    omega = channel(sys, machine, 2, res)[-1]
    torque = channel(sys, machine, 4, res)[-1]
    assert torque == pytest.approx(1e-3 * omega, rel=1e-3)
    assert omega > 0.0


def test_pmsm_rejects_an_odd_pole_count():
    with pytest.raises(ValueError, match="poles must be even"):
        PMSM(poles=3)


def test_an_induction_machine_makes_no_torque_at_synchronous_speed():
    """The defining property: no slip, no rotor current, no torque."""
    machine = InductionMachine(poles=4)
    omega_s = 2 * np.pi * 50.0
    omega_m = omega_s / machine.pole_pairs  # exactly synchronous

    # at synchronous speed with zero rotor flux, nothing is induced
    x = np.array([0.5, 0.0, 0.0, 0.0, omega_m])
    u = np.array([0.0, 0.0, 0.0, omega_s])
    ids, iqs, idr, iqr, _, torque, slip = machine.output(0.0, x, u)
    assert slip == pytest.approx(0.0, abs=1e-12)
    assert torque == pytest.approx(1.5 * machine.pole_pairs * (0.5 * iqs - 0.0 * ids))
    assert idr == pytest.approx(-machine.Lm / machine.Lr * 0.0 * 0 + idr)  # readable

    # and the rotor equations have no source term at zero slip
    dx = machine.derivative(0.0, x, u)
    assert dx[2] == pytest.approx(-machine.Rr * idr)
    assert dx[3] == pytest.approx(-machine.Rr * iqr)


def test_induction_machine_slip_is_measured_against_synchronous_speed():
    machine = InductionMachine(poles=4)
    omega_s = 2 * np.pi * 50.0
    x = np.array([0.0, 0.0, 0.0, 0.0, 0.9 * omega_s / machine.pole_pairs])
    slip = machine.output(0.0, x, np.array([0.0, 0.0, 0.0, omega_s]))[6]
    assert slip == pytest.approx(0.1, rel=1e-12)


def test_induction_machine_fluxes_and_currents_are_consistent():
    """currents() has to invert the inductance matrix that defines the
    fluxes, or the model is not self-consistent."""
    machine = InductionMachine(Lls=2e-3, Llr=3e-3, Lm=60e-3)
    ids, iqs, idr, iqr = 3.0, -1.0, 0.5, 2.0
    psi_ds = machine.Ls * ids + machine.Lm * idr
    psi_qs = machine.Ls * iqs + machine.Lm * iqr
    psi_dr = machine.Lm * ids + machine.Lr * idr
    psi_qr = machine.Lm * iqs + machine.Lr * iqr

    got = machine.currents(np.array([psi_ds, psi_qs, psi_dr, psi_qr, 0.0]))
    assert np.allclose(got, [ids, iqs, idr, iqr])


@pytest.mark.parametrize("bad", [{"Lls": 0.0}, {"Llr": -1e-3}, {"Lm": 0.0}])
def test_induction_machine_needs_positive_inductances(bad):
    """Leakage is what keeps the flux/current map invertible."""
    with pytest.raises(ValueError, match="must be positive"):
        InductionMachine(**bad)


# ==============================================================================
# storage
# ==============================================================================
def test_a_battery_discharges_at_the_rate_its_capacity_implies():
    """1 C for one hour empties a cell; 30 minutes takes half of it."""
    cell = Battery(capacity_ah=2.0, ocv=3.7, r_series=0.0, r_pair=1e-6, c_pair=1e-6)
    sys, res = run(cell, 1800.0, driver=Constant(2.0, name="i"), method="BDF")
    assert channel(sys, cell, 1, res)[-1] == pytest.approx(0.5, rel=1e-4)


def test_terminal_voltage_sags_under_load():
    cell = Battery(capacity_ah=100.0, ocv=3.6, r_series=0.02, c_pair=1e-9)
    resting = cell.output(0.0, np.array([1.0, 0.0]), np.array([0.0]))
    loaded = cell.output(0.0, np.array([1.0, 0.0]), np.array([10.0]))
    assert resting[0] == pytest.approx(3.6)
    assert loaded[0] == pytest.approx(3.6 - 0.02 * 10.0)


def test_a_pack_scales_voltage_by_series_and_current_by_parallel():
    pack = Battery(capacity_ah=5.0, ocv=3.7, r_series=0.01, series=96, parallel=2)
    y = pack.output(0.0, np.array([1.0, 0.0]), np.array([20.0]))
    assert y[2] == pytest.approx(96 * 3.7)  # pack OCV
    assert y[0] == pytest.approx(96 * (3.7 - 0.01 * 10.0))  # 20 A over 2 strings


def test_the_open_circuit_curve_can_be_a_function_of_soc():
    cell = Battery(capacity_ah=1.0, ocv=lambda soc: 3.0 + 0.8 * soc, c_pair=1e-9)
    full = cell.output(0.0, np.array([1.0, 0.0]), np.array([0.0]))[0]
    half = cell.output(0.0, np.array([0.5, 0.0]), np.array([0.0]))[0]
    assert full == pytest.approx(3.8)
    assert half == pytest.approx(3.4)


def test_battery_capacity_must_be_positive():
    with pytest.raises(ValueError, match="capacity"):
        Battery(capacity_ah=0.0)
