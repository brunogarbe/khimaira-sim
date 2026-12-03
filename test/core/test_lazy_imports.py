"""Tests for the lazy package loading in blocksim/__init__.py.

Two jobs. First, prove the laziness is real: the checks that matter run in
a FRESH interpreter, because once pytest has imported half the library
`sys.modules` says nothing about what a user's script would pay for.
Second, keep `_SUBMODULE_EXPORTS` honest -- it is a static map, so it can
drift away from the modules' `__all__` unless something compares them.
"""

import importlib
import subprocess
import sys
import textwrap

import pytest

import blocksim

# libraries that must NOT be dragged in by a bare `import blocksim`
HEAVY = ("numpy", "scipy", "networkx", "matplotlib", "sympy", "fmpy", "jax")


def run_snippet(body):
    """Execute `body` in a clean interpreter, returning its stdout."""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def loaded_after(statements):
    """Which heavy libraries and blocksim submodules `statements` pulls in."""
    out = run_snippet(f"""
        import sys
        {statements}
        heavy = [m for m in {HEAVY!r} if m in sys.modules]
        subs = sorted(
            m.split(".", 1)[1] for m in sys.modules
            if m.startswith("blocksim.")
        )
        print(repr((heavy, subs)))
        """)
    return eval(out)


# ==============================================================================
# the map matches reality
# ==============================================================================
def test_export_map_matches_each_module_all():
    """The static map must be exactly each submodule's `__all__`."""
    for module, names in blocksim._SUBMODULE_EXPORTS.items():
        actual = importlib.import_module(f"blocksim.{module}").__all__
        assert sorted(names) == sorted(actual), (
            f"blocksim.{module}.__all__ has drifted from _SUBMODULE_EXPORTS "
            f"in blocksim/__init__.py; missing "
            f"{sorted(set(actual) - set(names))}, stale "
            f"{sorted(set(names) - set(actual))}"
        )


def test_map_is_stored_sorted_and_without_duplicates():
    seen = {}
    for module, names in blocksim._SUBMODULE_EXPORTS.items():
        assert list(names) == sorted(names), f"{module} entries must be sorted"
        for name in names:
            assert name not in seen, (
                f"{name!r} is exported by both {seen[name]} and {module}"
            )
            seen[name] = module


def test_every_exported_name_resolves_to_its_module_object():
    for module, names in blocksim._SUBMODULE_EXPORTS.items():
        mod = importlib.import_module(f"blocksim.{module}")
        for name in names:
            assert getattr(blocksim, name) is getattr(mod, name), name


def test_all_covers_the_map_and_the_eager_names():
    assert set(blocksim._MODULE_OF_NAME) <= set(blocksim.__all__)
    for name in ("System", "Simulator", "Step", "hello", "get_logger"):
        assert name in blocksim.__all__


# ==============================================================================
# the laziness is real (measured in a fresh interpreter)
# ==============================================================================
def test_bare_import_pulls_in_nothing_heavy():
    heavy, subs = loaded_after("import blocksim")
    assert heavy == [], f"a bare import should cost nothing, but loaded {heavy}"
    assert subs == ["_logging"], f"no block library should load, but got {subs}"


def test_importing_a_name_loads_only_its_module_chain():
    heavy, subs = loaded_after("from blocksim import Integrator")
    assert "scipy" not in heavy, "Integrator does not need scipy"
    assert set(subs) == {"_logging", "core", "continuous"}, subs


def test_unrelated_libraries_stay_unloaded():
    """A plain ODE script must not pay for the F-16, FMU or radar models."""
    _, subs = loaded_after(
        "from blocksim import System, Simulator, Integrator, Step, Gain, Sum"
    )
    for unwanted in ("f16", "f16_hifi", "fmu", "radar", "avionics", "distributed"):
        assert unwanted not in subs, f"{unwanted} should not have been loaded"


def test_scipy_arrives_only_when_a_system_is_actually_run():
    """core defers solve_ivp/networkx to compile() and run()."""
    heavy, _ = loaded_after("from blocksim import System, Simulator, Integrator")
    assert "scipy" not in heavy and "networkx" not in heavy

    heavy, _ = loaded_after("""
        from blocksim import System, Simulator, Integrator, Step
        model = System()
        src, plant = Step(step_time=0.0), Integrator()
        model.add(src)
        model.add(plant)
        model.connect(src, 0, plant, 0)
        Simulator(model).run(0.0, 0.5, dt_max=0.1)
        """)
    assert "scipy" in heavy and "networkx" in heavy


def test_domain_module_loads_only_on_demand():
    _, subs = loaded_after("from blocksim import Arinc429Transmitter")
    assert "avionics" in subs
    assert "f16" not in subs and "mechanics" not in subs


# ==============================================================================
# behaviour is unchanged
# ==============================================================================
def test_submodules_are_reachable_as_attributes():
    import blocksim.core as core_module

    assert blocksim.core is core_module
    # symbolic and auxiliar are deliberately NOT star-imported into the
    # top-level namespace, but must still be reachable
    assert blocksim.symbolic.__name__ == "blocksim.symbolic"
    assert blocksim.auxiliar.__name__ == "blocksim.auxiliar"


def test_symbolic_names_stay_out_of_the_top_level_namespace():
    """`blocksim.symbolic` deliberately keeps its SimuPy-flavoured names."""
    assert "DynamicalSystem" not in blocksim._MODULE_OF_NAME
    assert "BlockDiagram" not in blocksim._MODULE_OF_NAME
    with pytest.raises(AttributeError):
        blocksim.DynamicalSystem


def test_resolved_names_are_cached_in_the_module_globals():
    name = "CoulombViscousFriction"  # unlikely to be touched by other tests
    blocksim.__dict__.pop(name, None)
    first = getattr(blocksim, name)
    assert name in blocksim.__dict__, "a resolved name must be cached"
    assert getattr(blocksim, name) is first


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError, match="has no attribute 'NoSuchBlock'"):
        blocksim.NoSuchBlock


def test_dir_lists_lazy_names_and_submodules():
    listing = dir(blocksim)
    assert listing == sorted(listing), "dir() should come back sorted"
    for name in ("System", "F16", "Arinc429Label", "core", "symbolic"):
        assert name in listing


def test_star_import_still_works():
    out = run_snippet("""
        from blocksim import *
        print(System.__name__, Step.__name__, Integrator.__name__, F16.__name__)
        """)
    assert out == "System Step Integrator F16"


def test_the_documented_quick_start_still_runs():
    out = run_snippet("""
        import numpy as np
        from blocksim import System, Simulator, Step, Gain, Integrator, Sum

        ref = Step(step_time=1.0, initial_value=0.0, step_value=2.0, name="ref")
        error, ctrl, plant = Sum(signs="+-"), Gain(K=4.0), Integrator()
        sys = System()
        for blk in (ref, error, ctrl, plant):
            sys.add(blk)
        sys.connect(ref, 0, error, 0)
        sys.connect(plant, 0, error, 1)
        sys.connect(error, 0, ctrl, 0)
        sys.connect(ctrl, 0, plant, 0)
        sys.compile()
        res = Simulator(sys).run(t_start=0.0, t_final=5.0)
        print(f"{np.asarray(res[plant]).ravel()[-1]:.4f}")
        """)
    assert float(out) == pytest.approx(2.0, abs=1e-3), (
        "the closed loop should track the step"
    )
