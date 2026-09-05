import pytest
import importlib

MODULES = [
    "khimsim.core",
    "khimsim.sources",
    "khimsim.math",
    "khimsim.continuous",
    "khimsim.discrete",
    "khimsim.discontinuities",
    "khimsim.table",
    "khimsim.propulsion",
    "khimsim.thermo",
    "khimsim.fmu",
    "khimsim.control",
    "khimsim.robotics",
    "khimsim.aerospace",
    "khimsim.chemistry",
    "khimsim.dsp",
    "khimsim.radar",
    "khimsim.avionics",
    "khimsim.manipulator",
    "khimsim.vehicle",
    "khimsim.comm",
    "khimsim.gemini",
    "khimsim.auxiliar",
    "khimsim.analysis",
]


def test_all_modules_define_all():
    for mod_name in MODULES:
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, "__all__"), f"Module {mod_name} does not define __all__"
        assert isinstance(mod.__all__, list), f"__all__ in {mod_name} must be a list"
        assert len(mod.__all__) > 0, f"__all__ in {mod_name} should not be empty"


def test_no_export_collisions():
    exported_names = {}
    for mod_name in MODULES:
        mod = importlib.import_module(mod_name)
        __all__ = getattr(mod, "__all__", [])
        for name in __all__:
            if name in exported_names:
                other_mod = exported_names[name]
                pytest.fail(
                    f"Collision: Name '{name}' is exported by both '{mod_name}' and '{other_mod}'"
                )
            exported_names[name] = mod_name


def test_port_unit_mismatch_warning():
    from khimsim import Block, System

    b1 = Block(num_outputs=1, outputs=[("y", "m/s")])
    b2 = Block(num_inputs=1, inputs=[("u", "rad/s")])

    sys = System()
    sys.add(b1)
    sys.add(b2)

    with pytest.warns(
        UserWarning,
        match=r"Unit mismatch: connecting .* output 0 \('m/s'\) to .* input 0 \('rad/s'\)",
    ):
        sys.connect(b1, 0, b2, 0)
