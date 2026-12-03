"""Review probes; no production source is changed. Run with the project Python."""

import cProfile
import inspect
import json
import platform
import pstats
import statistics
import sys
import time
import textwrap
import types
import tracemalloc
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
from blocksim import Block, Constant, Gain, Simulator, Sine, System, TransferFunction
from blocksim.core import FsolveAlgebraicSolver, Solver, SolverResult


def report(label, **values):
    print(json.dumps({"case": label, **values}), flush=True)


def timed(fn, repeats=1, trials=3):
    fn()
    samples = []
    for _ in range(trials):
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        samples.append((time.perf_counter() - start) / repeats)
    return statistics.median(samples)


def lag_chain(n=40):
    s = System()
    prev = s.add(Sine(frequency=0.5, name="source"))
    for i in range(n):
        b = s.add(TransferFunction([1.0], [0.5, 1.0], name=f"lag{i}"))
        s.connect(prev, 0, b, 0)
        prev = b
    return s.compile(), prev


def direct_adapters(s):
    # Keep keyword forwarding, but construct it once instead of two dicts per call.
    for b in s.blocks:
        for method in ("output", "derivative", "update"):
            fn = getattr(b, method)
            names = tuple(inspect.signature(fn).parameters)
            assert set(names) <= {"t", "x", "xd", "u"}
            ns = {"fn": fn}
            exec(
                "def call(t,x,xd,u): return fn("
                + ",".join(f"{p}={p}" for p in names)
                + ")",
                ns,
            )
            ns["call"].param_names = names
            setattr(b, f"_evaluate_{method}_adapt", ns["call"])


def runtime_bench():
    s, last = lag_chain()
    x = np.linspace(0.0, 1.0, s.total_num_states)
    expected = s.derivative(0.37, x)
    plain = timed(lambda: s.derivative(0.37, x), 500)
    pr = cProfile.Profile()
    pr.runcall(lambda: [s.derivative(0.37, x) for _ in range(300)])
    print("RHS PROFILE (40 first-order lags)", flush=True)
    pstats.Stats(pr).strip_dirs().sort_stats("tottime").print_stats(12)
    direct_adapters(s)
    adapted = timed(lambda: s.derivative(0.37, x), 500)
    np.testing.assert_allclose(s.derivative(0.37, x), expected, rtol=0, atol=0)
    report(
        "direct_adapter_prototype",
        baseline_us=plain * 1e6,
        prototype_us=adapted * 1e6,
        speedup=plain / adapted,
    )
    s, last = lag_chain()
    start = time.perf_counter()
    fused = s.fuse()
    fuse_seconds = time.perf_counter() - start
    errors = fused.verify(samples=8)
    fused_rhs = timed(lambda: fused.derivative(0.37, x), 1000)

    def run():
        return Simulator(s, method="RK45").run(0, 2, dt_max=0.02, record=[last])

    integrated = run()
    block_record = timed(run)
    original_output = s.output
    s.output = fused.output
    fast_recorded = run()
    fused_record = timed(run)
    s.output = original_output
    np.testing.assert_allclose(integrated.t, fast_recorded.t, rtol=0, atol=0)
    np.testing.assert_allclose(integrated.y, fast_recorded.y, rtol=1e-12, atol=1e-12)
    s._fused = None
    unfused_run = timed(run)
    report(
        "fusion_and_recording",
        rhs_plain_us=plain * 1e6,
        rhs_fused_us=fused_rhs * 1e6,
        fusion_seconds=fuse_seconds,
        verify_max_errors=errors,
        run_unfused_s=unfused_run,
        run_existing_fusion_s=block_record,
        run_fused_recording_s=fused_record,
        samples=len(integrated.t),
    )


def event_bench():
    s, _ = lag_chain()
    for i, b in enumerate(s.blocks[1:]):
        b.add_event(lambda x: x[0] + 100.0, lambda: None, name=f"guard{i}")
    s.compile()
    x = s.initial()
    events = s.get_events_list()
    counter = [0]
    original = s._compute_outputs

    def counted(t, x):
        counter[0] += 1
        return original(t, x)

    s._compute_outputs = counted

    def batch():
        return [ev(0.0, x) for ev in events]

    expected = batch()
    output_passes = counter[0]
    old = timed(batch, 10)

    def state_only():
        return [
            eh.event(0.0, x[data.state_index], None, None)
            for _, data, eh in s.events_spec
        ]

    new = timed(state_only, 100)
    np.testing.assert_allclose(expected, state_only(), rtol=0, atol=0)
    report(
        "40_state_only_event_callbacks",
        output_passes_per_batch=output_passes,
        baseline_ms=old * 1e3,
        state_only_prototype_ms=new * 1e3,
        speedup=old / new,
    )


def compile_bench():
    for n in (250, 1000, 3000):
        s = System()
        prev = s.add(Constant(1.0))
        for _ in range(n):
            b = s.add(Gain(1.0))
            s.connect(prev, 0, b, 0)
            prev = b
        elapsed = timed(s.compile)
        report("compile_gain_chain", blocks=n + 1, connections=n, seconds=elapsed)
        if n == 3000:
            pr = cProfile.Profile()
            pr.runcall(s.compile)
            print("COMPILE PROFILE (3001 blocks)", flush=True)
            pstats.Stats(pr).strip_dirs().sort_stats("tottime").print_stats(12)

        source = textwrap.dedent(inspect.getsource(System.compile))
        old = """        data_of = {}
        for blk in self.blocks:
            input_idx = [None] * blk.num_inputs
            for conn in self.connections:
                if conn.input_block == blk:
                    input_idx[conn.input_index] = self.blocks_spec[
                        conn.output_block
                    ].output_index[conn.output_index]
"""
        new = """        data_of = {}
        inputs = {blk: [None] * blk.num_inputs for blk in self.blocks}
        for conn in self.connections:
            inputs[conn.input_block][conn.input_index] = self.blocks_spec[
                conn.output_block
            ].output_index[conn.output_index]
        for blk in self.blocks:
            input_idx = inputs[blk]
"""
        # inspect.getsource is dedented; the body has four spaces.
        old, new = textwrap.dedent(old), textwrap.dedent(new)
        old = textwrap.indent(old, "    ")
        new = textwrap.indent(new, "    ")
        assert old in source
        import blocksim.core as core

        namespace = dict(vars(core))
        exec(source.replace(old, new, 1), namespace)
        indices = [d.input_index[:] for d in s.block_order]
        s.compile = types.MethodType(namespace["compile"], s)
        indexed = timed(s.compile)
        assert indices == [d.input_index for d in s.block_order]
        np.testing.assert_allclose(s.output(0.0, s.initial()), 1.0)
        report(
            "compile_indexed_connections_prototype",
            blocks=n + 1,
            baseline_s=elapsed,
            prototype_s=indexed,
            speedup=elapsed / indexed,
        )


def sparse_memory_bench():
    s = System()
    for i in range(2000):
        s.add(TransferFunction([1.0], [0.5, 1.0], name=f"lag{i}"))
    s.compile()
    tracemalloc.start()
    pattern = s.jacobian_sparsity()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    report(
        "sparsity_construction",
        states=2000,
        nonzeros=int(pattern.sum()),
        returned_bytes=pattern.nbytes,
        peak_traced_bytes=peak,
    )


def correctness_probes():
    class SampleState(Block):
        def __init__(self, initial):
            super().__init__(num_states=1, num_outputs=1)
            self.x0 = np.array([initial])
            self.sample = None

        def output(self, x):
            return x

        def derivative(self):
            return [0.0]

        def update(self, x):
            self.sample = x.copy()

    s = System()
    s.add(SampleState(11.0))
    second = s.add(SampleState(22.0))
    s.compile()
    s.update_blocks([second], 0.0, s.initial())
    report("update_local_state", expected=[22.0], actual=second.sample.tolist())

    class DirectedEvents(Block):
        def __init__(self):
            super().__init__(num_states=1, num_outputs=1)
            self.up_done = False
            self.down_count = 0
            self.add_event(self.up_event, self.up_handler, direction=1)
            self.add_event(self.down_event, self.down_handler, direction=-1)

        def output(self, x):
            return x

        def derivative(self):
            return [1.0]

        def up_event(self, x):
            return 1.0 if self.up_done else x[0] - 0.5

        def down_event(self, x):
            return x[0] - 0.5

        def up_handler(self):
            self.up_done = True

        def down_handler(self):
            self.down_count += 1

    s = System()
    b = s.add(DirectedEvents())
    result = Simulator(s, method="RK45").run(0, 1)
    report(
        "event_direction",
        expected_downward_handlers=0,
        actual_downward_handlers=b.down_count,
        events=result.events,
    )

    class Lifecycle(Block):
        def __init__(self):
            super().__init__(num_states=1, num_outputs=1)
            self.finished = self.ready = False
            self.before_init = 0

        def initialize(self):
            self.ready = True

        def derivative(self, x):
            if not self.ready:
                self.before_init += 1
            return -x

        def output(self, x):
            return x

        def finish(self):
            self.finished = True

    class FailingSolver(Solver):
        def integrate(self, fun, t_span, y0, events=None, max_step=np.inf):
            return SolverResult(
                t=np.array([t_span[0]]),
                y=y0[:, None],
                status=-1,
                success=False,
                message="review probe",
            )

    s = System()
    b = s.add(Lifecycle())
    try:
        Simulator(s, solver=FailingSolver()).run(0, 1)
    except RuntimeError:
        pass
    report(
        "cleanup_after_solver_failure", initialized=b.ready, finish_called=b.finished
    )
    s = System()
    b = s.add(Lifecycle())
    Simulator(s).run(0, 0.01)
    report(
        "auto_probe_before_initialize", derivative_calls_before_initialize=b.before_init
    )
    try:
        result = FsolveAlgebraicSolver().solve(lambda y: np.full_like(y, np.nan), [0.0])
        report("fsolve_nonfinite_residual", rejected=False, returned=result.tolist())
    except Exception as exc:
        report("fsolve_nonfinite_residual", rejected=True, error=type(exc).__name__)


def solver_backend_bench():
    from blocksim.core import ScipySolver
    from blocksim.simulator_claude import ClaudeSolver

    s, _ = lag_chain(10)
    results = {}
    for name, backend in (
        ("scipy_RK45", ScipySolver(method="RK45")),
        ("custom_Claude_RK45", ClaudeSolver(method="RK45")),
    ):
        sim = Simulator(s, solver=backend)

        def run():
            return sim.run(0, 2, dt_max=0.02)

        result = run()
        elapsed = timed(run)
        results[name] = result
        report("solver_backend", backend=name, seconds=elapsed, samples=len(result.t))
    a, b = results.values()
    error = float(np.max(np.abs(a.y[:, -1] - b.y[:, -1])))
    np.testing.assert_allclose(a.y[:, -1], b.y[:, -1], rtol=1e-8, atol=1e-10)
    report("solver_backend_agreement", max_final_output_error=error)


if __name__ == "__main__":
    report(
        "environment",
        python=platform.python_version(),
        platform=platform.platform(),
        packages={p: version(p) for p in ("numpy", "scipy", "networkx", "sympy")},
    )
    correctness_probes()
    runtime_bench()
    event_bench()
    compile_bench()
    sparse_memory_bench()
    solver_backend_bench()
