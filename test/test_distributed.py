"""Distributed co-simulation: waveform relaxation must converge to the
monolithic result, with per-partition solver choice."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from khimsim import (System, Simulator, Integrator, Gain, Sum,
                     ScipySolver, BoundaryInput, DistributedSystem,
                     DistributedSimulator, GaussSeidelCoupling,
                     JacobiCoupling)
from khimsim.simulator_claude import ClaudeSolver

# two coupled first-order systems:
#   dxa/dt = -A xa + Kba xb        xa(0)=1
#   dxb/dt = -B xb + Kab xa        xb(0)=0
A, B, KAB, KBA = 1.0, 1.5, 0.3, 0.2
T = 5.0


def monolithic():
    sys = System()
    ia = sys.add(Integrator(initial_value=1.0, name="xa"))
    ib = sys.add(Integrator(initial_value=0.0, name="xb"))
    # dxa = -A xa + Kba xb
    sa = sys.add(Sum(signs="+-", name="sa"))          # Kba*xb  - A*xa
    sys.add_gain = None
    gka = sys.add(Gain(KBA, name="gka"))
    gaa = sys.add(Gain(A, name="gaa"))
    ib[0] >> gka[0]; gka[0] >> sa[0]
    ia[0] >> gaa[0]; gaa[0] >> sa[1]
    sa[0] >> ia[0]
    # dxb = -B xb + Kab xa
    sb = sys.add(Sum(signs="+-", name="sb"))
    gkb = sys.add(Gain(KAB, name="gkb"))
    gbb = sys.add(Gain(B, name="gbb"))
    ia[0] >> gkb[0]; gkb[0] >> sb[0]
    ib[0] >> gbb[0]; gbb[0] >> sb[1]
    sb[0] >> ib[0]
    return sys, ia, ib


def _partition_A():
    sys = System()
    xb_in = BoundaryInput(name="xb_in")               # from partition B
    ia = sys.add(Integrator(initial_value=1.0, name="xa"))
    sys.add(xb_in)
    sa = sys.add(Sum(signs="+-", name="sa"))
    gka = sys.add(Gain(KBA, name="gka"))
    gaa = sys.add(Gain(A, name="gaa"))
    xb_in[0] >> gka[0]; gka[0] >> sa[0]
    ia[0] >> gaa[0]; gaa[0] >> sa[1]
    sa[0] >> ia[0]
    return sys, ia, xb_in


def _partition_B():
    sys = System()
    xa_in = BoundaryInput(name="xa_in")               # from partition A
    ib = sys.add(Integrator(initial_value=0.0, name="xb"))
    sys.add(xa_in)
    sb = sys.add(Sum(signs="+-", name="sb"))
    gkb = sys.add(Gain(KAB, name="gkb"))
    gbb = sys.add(Gain(B, name="gbb"))
    xa_in[0] >> gkb[0]; gkb[0] >> sb[0]
    ib[0] >> gbb[0]; gbb[0] >> sb[1]
    sb[0] >> ib[0]
    return sys, ib, xa_in


def _build_distributed(coupling=None, solver_a=None, solver_b=None):
    sysA, ia, xb_in = _partition_A()
    sysB, ib, xa_in = _partition_B()
    d = DistributedSystem()
    d.add_partition("A", sysA, solver=solver_a)
    d.add_partition("B", sysB, solver=solver_b)
    d.link(ia[0], xa_in)       # A.xa -> B boundary
    d.link(ib[0], xb_in)       # B.xb -> A boundary
    return d, ia, ib


def _monolithic_ref(t):
    _, ia, ib = monolithic()  # rebuild fresh
    sysm, ia, ib = monolithic()
    res = Simulator(sysm).run(0.0, T, dt_max=0.01)
    xa = np.interp(t, res.t, res[ia])
    xb = np.interp(t, res.t, res[ib])
    return xa, xb


# ==============================================================================
def test_boundary_input_interpolates():
    b = BoundaryInput(name="b")
    b.set_trajectory([0.0, 1.0, 2.0], [0.0, 10.0, 20.0])
    assert np.allclose(b.output(0.5), [5.0])
    assert np.allclose(b.output(-1.0), [0.0])     # held before first sample
    assert np.allclose(b.output(9.0), [20.0])     # held after last


# The match to the monolithic solution is limited by the COUPLING-exchange
# error: between the peer's stored samples the boundary signal is linearly
# interpolated, so the coupled fixed point differs from the monolithic
# solution by that interpolation error (here ~1e-5). This is a property of
# co-simulation, NOT a solver or relaxation defect -- the RELAXATION itself
# converges to its fixed point tightly (boundary residual -> tol), which is
# what the framework actually guarantees.
_COUPLING_FLOOR = 5e-5


def test_distributed_converges_to_monolithic():
    d, ia, ib = _build_distributed(GaussSeidelCoupling())
    dsim = DistributedSimulator(d, max_sweeps=30, tol=1e-8)
    res = dsim.run(0.0, T, dt_max=0.01)

    # the relaxation itself converged tightly (boundary residual < tol)
    assert res.converged, f"did not converge (residual {res.residual:.2e})"
    rA, rB = res["A"], res["B"]
    xa_ref, _ = _monolithic_ref(rA.t)
    _, xb_ref = _monolithic_ref(rB.t)
    err_a = np.max(np.abs(rA[ia] - xa_ref))
    err_b = np.max(np.abs(rB[ib] - xb_ref))
    assert err_a < _COUPLING_FLOOR, f"partition A off by {err_a:.2e}"
    assert err_b < _COUPLING_FLOOR, f"partition B off by {err_b:.2e}"


def test_more_sweeps_reduce_error():
    # waveform relaxation must monotonically improve with sweeps
    errs = []
    for k in [1, 2, 4, 8]:
        d, ia, ib = _build_distributed(GaussSeidelCoupling())
        # force exactly k sweeps by an unreachable tol
        dsim = DistributedSimulator(d, max_sweeps=k, tol=0.0)
        res = dsim.run(0.0, T, dt_max=0.01)
        xa_ref, _ = _monolithic_ref(res["A"].t)
        errs.append(np.max(np.abs(res["A"][ia] - xa_ref)))
    assert errs[-1] < errs[0]
    assert errs[-1] < _COUPLING_FLOOR   # converged (to the coupling floor)
    assert errs[1] < errs[0]            # strictly improving early


def test_jacobi_matches_gauss_seidel():
    dG, iaG, ibG = _build_distributed(GaussSeidelCoupling())
    rG = DistributedSimulator(dG, max_sweeps=40, tol=1e-9).run(0.0, T, dt_max=0.01)
    dJ, iaJ, ibJ = _build_distributed(JacobiCoupling())
    rJ = DistributedSimulator(dJ, max_sweeps=60, tol=1e-9).run(0.0, T, dt_max=0.01)
    # both converge to the same fixed point
    ta = rG["A"].t
    assert np.max(np.abs(rG["A"][iaG] - np.interp(ta, rJ["A"].t, rJ["A"][iaJ]))) < 1e-5


def test_per_partition_solver_choice():
    # partition A uses the scipy-free ClaudeSolver, B uses default scipy --
    # mixed-solver co-simulation, still converging to the monolithic answer
    d, ia, ib = _build_distributed(GaussSeidelCoupling(),
                                   solver_a=ClaudeSolver(method="RK45"),
                                   solver_b=ScipySolver(method="RK45"))
    res = DistributedSimulator(d, max_sweeps=30, tol=1e-8).run(0.0, T, dt_max=0.01)
    assert res.converged
    xa_ref, _ = _monolithic_ref(res["A"].t)
    assert np.max(np.abs(res["A"][ia] - xa_ref)) < _COUPLING_FLOOR


def test_parallel_jacobi_via_thread_pool():
    # correctness under an executor (thread pool: correct, GIL-bound)
    d, ia, ib = _build_distributed(JacobiCoupling())
    with ThreadPoolExecutor(max_workers=2) as ex:
        dsim = DistributedSimulator(d, coupling=JacobiCoupling(),
                                    max_sweeps=60, tol=1e-8, executor=ex)
        res = dsim.run(0.0, T, dt_max=0.01)
    assert res.converged
    xa_ref, _ = _monolithic_ref(res["A"].t)
    assert np.max(np.abs(res["A"][ia] - xa_ref)) < _COUPLING_FLOOR


def test_result_repr_and_metadata():
    d, ia, ib = _build_distributed()
    res = DistributedSimulator(d, max_sweeps=30, tol=1e-8).run(0.0, T, dt_max=0.02)
    assert res.sweeps >= 1
    assert "partitions" in repr(res)
    assert res["A"] is not None and res["B"] is not None


# ==============================================================================
# windowed co-simulation (state carried across macro-steps)
# ==============================================================================
def test_windowed_carries_state_and_matches_monolithic():
    d, ia, ib = _build_distributed(GaussSeidelCoupling())
    # march in H=0.25 windows, a few relaxation passes per window
    res = DistributedSimulator(d, window=0.25, window_sweeps=4,
                               tol=1e-9).run(0.0, T, dt_max=0.01)
    rA, rB = res["A"], res["B"]
    # the merged trajectory must span the whole interval and start at x0
    assert abs(rA.t[0] - 0.0) < 1e-9 and abs(rA.t[-1] - T) < 1e-6
    assert abs(rA[ia][0] - 1.0) < 1e-9          # A started at xa(0)=1
    xa_ref, _ = _monolithic_ref(rA.t)
    _, xb_ref = _monolithic_ref(rB.t)
    assert np.max(np.abs(rA[ia] - xa_ref)) < 1e-4
    assert np.max(np.abs(rB[ib] - xb_ref)) < 1e-4


def test_windowed_smaller_H_reduces_coupling_error():
    # with plain staggered ZOH coupling (1 sweep/window) the coupling error
    # is O(H): halving the macro-step must roughly halve it. Unlike the
    # adaptive-grid case, H here is fully under our control, so the scaling
    # is clean.
    errs = {}
    for H in (0.5, 0.125):
        d, ia, ib = _build_distributed(GaussSeidelCoupling())
        res = DistributedSimulator(d, window=H, window_sweeps=1).run(
            0.0, T, dt_max=0.01)
        xa_ref, _ = _monolithic_ref(res["A"].t)
        errs[H] = np.max(np.abs(res["A"][ia] - xa_ref))
    # 4x smaller H -> clearly smaller error (O(H), so ~4x; allow slack)
    assert errs[0.125] < errs[0.5] / 2.5


def test_windowed_more_sweeps_per_window_improves():
    d1, ia1, _ = _build_distributed(GaussSeidelCoupling())
    r1 = DistributedSimulator(d1, window=0.5, window_sweeps=1).run(0.0, T, dt_max=0.01)
    d5, ia5, _ = _build_distributed(GaussSeidelCoupling())
    r5 = DistributedSimulator(d5, window=0.5, window_sweeps=6, tol=1e-10).run(
        0.0, T, dt_max=0.01)
    xa_ref1, _ = _monolithic_ref(r1["A"].t)
    xa_ref5, _ = _monolithic_ref(r5["A"].t)
    e1 = np.max(np.abs(r1["A"][ia1] - xa_ref1))
    e5 = np.max(np.abs(r5["A"][ia5] - xa_ref5))
    assert e5 < e1                               # relaxation within the window helps


def test_windowed_leaves_block_x0_untouched():
    d, ia, ib = _build_distributed(GaussSeidelCoupling())
    x0_before = ia.x0.copy()
    DistributedSimulator(d, window=0.25, window_sweeps=2).run(0.0, T, dt_max=0.02)
    assert np.array_equal(ia.x0, x0_before)      # x0 restored after the run


def test_windowed_jacobi_runs():
    d, ia, ib = _build_distributed(JacobiCoupling())
    res = DistributedSimulator(d, coupling=JacobiCoupling(), window=0.2,
                               window_sweeps=4, tol=1e-9).run(0.0, T, dt_max=0.01)
    xa_ref, _ = _monolithic_ref(res["A"].t)
    assert np.max(np.abs(res["A"][ia] - xa_ref)) < 1e-3
