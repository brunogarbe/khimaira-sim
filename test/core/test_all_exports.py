import importlib
import pathlib

import pytest

import blocksim

# Every public module in the package, found rather than listed. A
# hand-written list is a list that goes stale: this file exists to catch a
# name exported by two modules, and it missed one for exactly as long as
# the module holding that name was not written down here.
_HERE = pathlib.Path(blocksim.__file__).parent
MODULES = sorted(
    f"blocksim.{path.stem}"
    for path in _HERE.glob("*.py")
    if not path.stem.startswith("_")
)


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
    from blocksim import Block, System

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
