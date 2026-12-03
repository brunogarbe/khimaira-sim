# ruff: noqa: F401, F403
"""
blocksim -- hybrid dynamical system (block diagram) simulation.

Importing this package is CHEAP: nothing but the logging helpers is loaded
up front. Every block library is pulled in lazily, on first use of a name
it exports (PEP 562 module __getattr__), so a script that only builds an
ODE model never pays for scipy.signal, the FMU bridge or the F-16 model.

    from blocksim import System, Simulator, Integrator   # loads core,
                                                        # sources, math,
                                                        # continuous only

The names and the modules they come from are listed in
`_SUBMODULE_EXPORTS` below. It is a static map on purpose -- discovering
it at import time would mean importing everything, which is the cost this
exists to avoid. `test/test_lazy_imports.py` regenerates it from each
module's `__all__` and fails if the two have drifted apart, so adding a
block means adding it to that module's `__all__` and here.
"""

import importlib
from typing import TYPE_CHECKING

from ._logging import (
    get_logger,
    enable_logging,
    disable_logging,
    set_log_level,
    SUBSYSTEMS,
)

_SUBMODULE_EXPORTS = {
    "core": (
        "AlgebraicGroup",
        "AlgebraicLoopError",
        "AlgebraicSolver",
        "Block",
        "BlockData",
        "BlockOrderError",
        "BlockSpec",
        "Clock",
        "Connection",
        "DynamicClock",
        "EventHandler",
        "FeedbackLoop",
        "FsolveAlgebraicSolver",
        "ListClock",
        "MassMatrixError",
        "NotImplementedFunctionError",
        "PartialOutputs",
        "PeriodicClock",
        "Port",
        "PortBundle",
        "PortRef",
        "Region",
        "ScaledAlgebraicSolver",
        "Scheduler",
        "SchedulerEvent",
        "ScipySolver",
        "SimulationResult",
        "Simulator",
        "SimulatorResult",
        "Solver",
        "SolverResult",
        "StopSimulation",
        "SubSystem",
        "System",
        "WiringError",
        "get_index",
        "make_signals2",
    ),
    "sources": (
        "BandLimitedWhiteNoise",
        "Chirp",
        "Constant",
        "Equation",
        "FromFile",
        "Pulse",
        "Ramp",
        "Random",
        "Repeating",
        "RepeatingStair",
        "Sawtooth",
        "Sine",
        "Square",
        "Step",
        "Triangular",
    ),
    "math": (
        "Abs",
        "Gain",
        "MathFunction",
        "Sign",
        "Sum",
    ),
    "continuous": (
        "Derivative",
        "Integrator",
        "IntegratorLimited",
        "PIDController",
        "SecondOrderIntegrator",
        "SecondOrderIntegratorLimited",
        "StateSpace",
        "TransferFunction",
        "TransportDelay",
        "ZeroPole",
    ),
    "discrete": (
        "Delay",
        "Difference",
        "DiscreteDerivative",
        "DiscreteFIRFilter",
        "DiscreteFilter",
        "DiscretePIDController",
        "DiscreteSpaceState",
        "DiscreteTimeIntegrator",
        "DiscreteTransferFunction",
        "DiscreteZeroPole",
        "TappedDelay",
        "UnitDelay",
        "VariableIntegerDelay",
        "ZeroOrderHolder",
    ),
    "discontinuities": (
        "CoulombAndViscousFriction",
        "CoulombViscousFriction",
        "DeadZone",
        "PWM",
        "Relay",
        "Saturation",
    ),
    "propulsion": (
        "Balance",
        "Burner",
        "Compressor",
        "Duct",
        "EngineLoopSolver",
        "FlightCondition",
        "Inlet",
        "Nozzle",
        "Plenum",
        "PowerOfftake",
        "STATION",
        "STATION_UNITS",
        "Shaft",
        "Splitter",
        "Turbine",
        "compressor_map",
        "seed_algebraic_loops",
        "station_ports",
        "turbine_map",
    ),
    "table": (
        "LookupTable1D",
        "LookupTable2D",
        "MapTable",
    ),
    "thermo": (
        "DRY_AIR",
        "FlowRegime",
        "GasModel",
        "P_REF",
        "PerfectGas",
        "StaticState",
        "T_REF",
        "TotalState",
        "WalshFletcherGas",
        "corrected_flow",
        "corrected_speed",
        "delta_ratio",
        "isentropic_total",
        "static_from_area",
        "static_from_mach",
        "static_from_ps",
        "theta_ratio",
        "total_from_pT",
        "total_from_ph",
        "total_from_static_mach",
    ),
    "fusion": (
        "FusedSystem",
        "FusionError",
        "fuse",
        "symbolic_registry",
    ),
    "fmu": (
        "FMUCoSimulation",
        "FMUModelExchange",
    ),
    "simulator_claude": (
        "ClaudeAlgebraicSolver",
        "ClaudeSolver",
        "SimulatorClaude",
        "brentq",
    ),
    "control": (
        "KalmanFilter",
        "SaturationDynamic",
    ),
    "robotics": (
        "DifferentialDrive",
        "PurePursuit",
    ),
    "aerospace": (
        "RigidBody6DOF",
        "StandardAtmosphere",
    ),
    "astro": (
        "AtmosphericDrag",
        "EARTH_J2",
        "EARTH_MU",
        "EARTH_RADIUS",
        "ExponentialAtmosphere",
        "J2Gravity",
        "ReactionWheel",
        "SpacecraftAttitude",
        "TwoBody",
        "circular_speed",
        "elements_to_state",
        "kepler_equation",
        "orbital_period",
        "state_to_elements",
        "vis_viva",
    ),
    "power": (
        "Exciter",
        "Governor",
        "Grid",
        "Network",
        "PowerFlowError",
        "PowerFlowResult",
        "SynchronousMachine",
        "ZIPLoad",
        "power_flow",
        "to_dq",
        "to_network",
    ),
    "process": (
        "DistillationColumn",
        "Reactor",
        "StreamMixer",
        "StreamSplitter",
        "Tank",
        "Valve",
        "relative_volatility_equilibrium",
    ),
    "structural": (
        "BeamModes",
        "FiniteElementBeam",
        "LumpedChain",
        "ModalBody",
        "rayleigh_damping",
    ),
    "driveline": (
        "Clutch",
        "Differential",
        "EngineMap",
        "FinalDrive",
        "Gear",
        "RotationalInertia",
        "TorqueConverter",
        "TorsionalSpring",
        "reflect_inertia",
    ),
    "thermal": (
        "Advection",
        "Conduction",
        "Convection",
        "HeatExchanger",
        "Material",
        "Radiation",
        "ThermalMass",
        "conductance_of_slab",
        "exchanger_effectiveness",
    ),
    "electrical": (
        "Battery",
        "Circuit",
        "ClarkePark",
        "DCMachine",
        "InductionMachine",
        "InverseClarkePark",
        "Netlist",
        "PMSM",
        "SingularCircuitError",
    ),
    "hydraulics": (
        "Accumulator",
        "Cylinder",
        "DirectionalValve",
        "Fluid",
        "HydraulicMotor",
        "Line",
        "Orifice",
        "Pump",
        "ReliefValve",
        "Volume",
        "cavitation_gate",
        "orifice_flow",
    ),
    "radar": (
        "ChirpGenerator",
        "FreeSpaceLoss",
    ),
    "atmosphere": (
        "GAMMA_AIR",
        "P_SEA_LEVEL",
        "R_AIR",
        "T_SEA_LEVEL",
        "density_slug_ft3",
        "standard_atmosphere",
        "standard_atmosphere_imperial",
    ),
    "avionics": (
        "ARINC429_HIGH_SPEED",
        "ARINC429_LOW_SPEED",
        "Arinc429Label",
        "Arinc429Receiver",
        "Arinc429Transmitter",
        "Arinc429Word",
        "MilStd1553Bus",
        "MilStd1553BusController",
        "MilStd1553Message",
        "MilStd1553RemoteTerminal",
        "decode_arinc429",
        "encode_arinc429_bcd",
        "encode_arinc429_bnr",
        "wire_1553",
        "wire_arinc429",
    ),
    "comm": (
        "MultipathChannel",
        "QAMDemodulator",
        "QAMModulator",
    ),
    "gemini": (
        "GeminiAlgebraicSolver",
        "GeminiSolverResult",
        "SimulatorGemini",
        "fsolve_gemini",
        "integrate_gemini",
        "rk45_step",
    ),
    "analysis": (
        "LinearModel",
        "Margins",
        "SensitivityResult",
        "StepInfo",
        "append",
        "balanced_reduction",
        "bode",
        "controllability_matrix",
        "damp",
        "dcgain",
        "feedback",
        "frequency_response",
        "gramians",
        "hankel_singular_values",
        "is_controllable",
        "is_observable",
        "linearize",
        "loop_gain",
        "lqe",
        "lqr",
        "margins",
        "negate",
        "observability_matrix",
        "parallel",
        "poles",
        "sensitivity",
        "series",
        "static_gain",
        "steady_state",
        "step_info",
        "step_response",
        "trim",
        "zeros",
    ),
    "distributed": (
        "BoundaryInput",
        "CouplingStrategy",
        "DistributedResult",
        "DistributedSimulator",
        "DistributedSystem",
        "GaussSeidelCoupling",
        "JacobiCoupling",
    ),
    "mechanics": ("ConstrainedMechanism",),
    "f16": (
        "F16",
        "atmosphere_imperial",
    ),
    "f16_hifi": ("F16Hifi",),
    "jsbsim": (
        "JSBSimAerodynamics",
        "JSBSimAircraft",
        "JSBSimModel",
        "UnsupportedElement",
        "aero_properties",
        "jsbsim_root",
        "list_aircraft",
        "load_jsbsim",
    ),
    "rotation": (
        "body_to_inertial",
        "euler_from_quaternion",
        "inertia_and_inverse",
        "normalize_quaternion",
        "quaternion_from_euler",
        "quaternion_rate",
    ),
    "manipulator": (
        "GRAVITY_EARTH",
        "Joint",
        "JointTrajectory",
        "Link",
        "Manipulator",
        "RigidBodyTree",
        "load_urdf",
        "rpy_to_matrix",
    ),
    "vehicle": (
        "FialaTire",
        "FourWheelAssembly",
        "LongitudinalDriver",
        "SteeringManeuver",
        "VehicleAssembly",
        "VehicleBody3DOF",
        "VehicleBody4Wheel",
        "Wheel",
        "four_wheel_vehicle",
        "rear_wheel_drive_vehicle",
    ),
}

#: submodules reachable as `blocksim.<name>` after a bare `import blocksim`.
#: The last two are not star-imported into the top-level namespace (their
#: names are deliberately kept behind `blocksim.symbolic` / `blocksim.auxiliar`).
_SUBMODULES = frozenset(_SUBMODULE_EXPORTS) | {"symbolic", "auxiliar", "_logging"}

#: name -> owning submodule, flattened once at import (pure dict work, no
#: imports) so a lookup is O(1) rather than a scan over the libraries.
_MODULE_OF_NAME = {
    name: module for module, names in _SUBMODULE_EXPORTS.items() for name in names
}

_EAGER = [
    "get_logger",
    "enable_logging",
    "disable_logging",
    "set_log_level",
    "SUBSYSTEMS",
    "hello",
]

__all__ = sorted(_MODULE_OF_NAME) + _EAGER


def __getattr__(name):
    """Import the submodule that owns `name`, on first use (PEP 562).

    The resolved object is written into this module's globals, so the
    second and later lookups are ordinary global lookups and never reach
    here again.
    """
    module = _MODULE_OF_NAME.get(name)
    if module is not None:
        value = getattr(importlib.import_module(f".{module}", __name__), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        value = importlib.import_module(f".{name}", __name__)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Everything importable from the package, loaded or not."""
    return sorted(set(__all__) | _SUBMODULES)


if TYPE_CHECKING:  # so type checkers and IDEs still see the real names
    from .aerospace import *
    from .atmosphere import *
    from .analysis import *
    from .avionics import *
    from .comm import *
    from .continuous import *
    from .control import *
    from .core import *
    from .discontinuities import *
    from .discrete import *
    from .distributed import *
    from .astro import *
    from .driveline import *
    from .electrical import *
    from .thermal import *
    from .hydraulics import *
    from .jsbsim import *
    from .rotation import *
    from .process import *
    from .structural import *
    from .f16 import *
    from .f16_hifi import *
    from .fmu import *
    from .fusion import *
    from .gemini import *
    from .manipulator import *
    from .math import *
    from .mechanics import *
    from .radar import *
    from .robotics import *
    from .simulator_claude import *
    from .sources import *
    from .propulsion import *
    from .table import *
    from .thermo import *
    from .vehicle import *


def hello() -> str:
    return "Hello from blocksim!"
