"""
Per-port feedthrough: telling the compiler which output needs which input.

`has_direct_feedthrough` is one bit for a whole block, and one bit
cannot say that a gear's torque out depends on the torque in while its
speed in depends on the speed out. Asked that way the compiler assumes
everything needs everything, and finds algebraic loops through
transformers that close nothing.

The two properties that matter, and both are tested here: a spurious
loop disappears, and a real one does not. The second is the important
one -- a refinement that also dissolved genuine loops would be a
correctness bug wearing an optimisation's clothes.
"""

import numpy as np
import pytest

from blocksim import (
    AlgebraicGroup,
    Block,
    Constant,
    Gain,
    Integrator,
    PartialOutputs,
    Simulator,
    StateSpace,
    Sum,
    System,
)


class Transformer(Block):
    """The shape that used to defeat the compiler: two crossed paths
    through one block, sharing nothing."""

    def __init__(self, ratio=2.0, declare=True, name=None):
        self.ratio = float(ratio)
        self.declare = bool(declare)
        super().__init__(num_inputs=2, num_outputs=2, name=name)

    def output(self, t, u):
        return np.array([self.ratio * u[0], u[1] / self.ratio])

    def output_pattern(self):
        if not self.declare:
            return None
        return np.zeros((2, 0), dtype=bool), np.eye(2, dtype=bool)

    def symbolic_output(self, t, x, u):
        # so the fusion test below has something it can write down
        return [self.ratio * u[0], u[1] / self.ratio]


def crossed_pair(declare):
    """Two transformers wired so each feeds the other -- through paths
    that never meet inside either block."""
    system = System()
    source = system.add(Constant([1.0, 2.0], name="src"))
    first = system.add(Transformer(2.0, declare=declare, name="A"))
    second = system.add(Transformer(3.0, declare=declare, name="B"))

    system.connect(source, 0, first, 0)
    system.connect(first, 0, second, 0)  # A out0 -> B in0
    system.connect(second, 1, first, 1)  # B out1 -> A in1
    system.connect(source, 1, second, 1)
    return system.compile(), first, second


def loops_of(system):
    return [step for step in system.eval_plan if isinstance(step, AlgebraicGroup)]


# ==============================================================================
# the pattern itself
# ==============================================================================
def test_a_block_without_feedthrough_needs_nothing():
    assert not Integrator().feedthrough_pattern().any()


def test_a_block_that_says_nothing_is_assumed_to_need_everything():
    """The conservative answer, and the one every block gave before."""
    pattern = Transformer(declare=False).feedthrough_pattern()
    assert pattern.shape == (2, 2)
    assert pattern.all()


def test_the_pattern_comes_from_the_output_hook():
    """`output_pattern()` already carried this; per-port feedthrough
    reads it rather than asking for it twice."""
    assert np.array_equal(
        Transformer(declare=True).feedthrough_pattern(), np.eye(2, dtype=bool)
    )


def test_a_state_space_reports_its_d_matrix():
    model = StateSpace(
        [[-1.0, 0.0], [0.0, -2.0]],
        [[1.0, 0.0], [0.0, 1.0]],
        np.eye(2),
        D=[[1.0, 0.0], [0.0, 0.0]],
    )
    assert np.array_equal(
        model.feedthrough_pattern(), np.array([[True, False], [False, False]])
    )


# ==============================================================================
# a loop that was never there
# ==============================================================================
def test_the_spurious_loop_is_found_without_the_pattern():
    """Which is what the refinement is for. Told only that both blocks
    have feedthrough, the compiler has to assume the worst."""
    system, _, _ = crossed_pair(declare=False)
    assert len(loops_of(system)) == 1


def test_and_disappears_with_it():
    system, _, _ = crossed_pair(declare=True)
    assert loops_of(system) == []


def test_a_block_split_across_two_steps_appears_twice_in_the_plan():
    """Breaking the loop means computing one output early and the other
    later, so the block is evaluated twice -- which the plan says out
    loud rather than hiding."""
    system, first, second = crossed_pair(declare=True)
    partial = [step for step in system.eval_plan if isinstance(step, PartialOutputs)]
    assert partial, "expected at least one partial step"
    assert all(len(step.ports) < step.data.model.num_outputs for step in partial)


def test_the_answer_is_the_same_either_way():
    """The refinement changes the plan, not the model. Solving the
    spurious loop by Newton and evaluating it in order must agree."""
    solved, first_a, _ = crossed_pair(declare=False)
    planned, first_b, _ = crossed_pair(declare=True)

    x = np.zeros(0)
    from_loop = solved.output(0.0, x)
    from_plan = planned.output(0.0, x)
    assert np.allclose(from_loop, from_plan)

    # and against the arithmetic, which is small enough to do by hand:
    # A out0 = 2 * 1 = 2, B out0 = 3 * 2 = 6, B out1 = 2 / 3, A out1 = (2/3)/2
    index = planned.blocks_spec[first_b].output_index
    assert from_plan[index[0]] == pytest.approx(2.0)
    assert from_plan[index[1]] == pytest.approx(2.0 / 3.0 / 2.0)


def test_a_partial_step_never_reads_an_input_that_is_not_ready():
    """The safety property the whole design rests on.

    A split block is called with the inputs available at that moment,
    and `_local_input` hands it zero for the rest. That is only sound if
    the ports written in that step do not depend on the missing ones --
    so walk the plan, track which global outputs are filled, and check
    it at every step.
    """
    system, _, _ = crossed_pair(declare=True)
    filled = set()
    checked = 0

    for step in system.eval_plan:
        data = step.data if isinstance(step, PartialOutputs) else step
        pattern = data.model.feedthrough_pattern()
        ports = (
            step.ports
            if isinstance(step, PartialOutputs)
            else range(data.model.num_outputs)
        )
        for out_port in ports:
            for in_port, source in enumerate(data.input_index):
                if source is None or not pattern[out_port, in_port]:
                    continue
                assert source in filled, (
                    f"{data.model.name} output {out_port} needs input "
                    f"{in_port}, which nothing has computed yet"
                )
                checked += 1
        filled.update(data.output_index[port] for port in ports)

    assert checked, "the diagram exercised no real dependency"


# ==============================================================================
# a loop that really is there
# ==============================================================================
def test_the_textbook_loop_survives():
    """`y = G(c - y)`: a genuine simultaneous relation, and it had
    better stay one."""
    system = System()
    source = system.add(Constant(1.0, name="c"))
    error = system.add(Sum(signs="+-", name="e"))
    gain = system.add(Gain(K=2.0, name="G"))
    system.connect(source, 0, error, 0)
    system.connect(gain, 0, error, 1)
    system.connect(error, 0, gain, 0)
    system.compile()

    assert len(loops_of(system)) == 1
    result = Simulator(system).run(0.0, 1.0)
    assert np.allclose(result.y[system.blocks_spec[gain].output_index[0], :], 2.0 / 3.0)


def test_a_self_feeding_block_is_still_a_loop():
    """A `Balance`-style independent wired to its own input: the port
    graph has a cycle of length one, and finds it."""

    class SelfWired(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=2, num_outputs=1, name=name)
            self[0] >> self[0]

        def output(self, t, u):
            return np.array([u[0] + 0.2 * u[1]])

    system = System()
    target = system.add(Constant(3.0, name="target"))
    unknown = system.add(SelfWired(name="z"))
    system.connect(target, 0, unknown, 1)
    system.compile()

    assert len(loops_of(system)) == 1


def test_an_engine_loop_is_untouched():
    """The propulsion loop is real and eighteen outputs wide. The
    refinement must not shrink or dissolve it -- if a change to the
    compiler could quietly do that, the JT9D would stop being a
    validation."""
    from blocksim.propulsion import Balance

    system = System()
    guess = system.add(Balance(guess=1.0, name="w"))
    law = system.add(Gain(K=-0.5, name="law"))
    system.connect(guess, 0, law, 0)
    system.connect(law, 0, guess, 1)
    system.compile()

    groups = loops_of(system)
    assert len(groups) == 1
    assert {data.model.name for data in groups[0].blocks} == {"w", "law"}


def test_a_partially_declared_loop_that_is_real_stays_real():
    """Declaring a pattern is not a way to wish a loop away: this one
    has crossed paths that DO meet, and the port graph says so."""

    class Crossing(Block):
        def __init__(self, name=None):
            super().__init__(num_inputs=1, num_outputs=2, name=name)

        def output(self, t, u):
            return np.array([0.5 * u[0], 0.5 * u[0]])

        def output_pattern(self):
            return np.zeros((2, 1), dtype=bool), np.ones((2, 1), dtype=bool)

    system = System()
    source = system.add(Constant(1.0, name="c"))
    block = system.add(Crossing(name="x"))
    total = system.add(Sum(signs="++", name="s"))
    system.connect(source, 0, total, 0)
    system.connect(total, 0, block, 0)
    system.connect(block, 0, total, 1)
    system.compile()

    assert len(loops_of(system)) == 1


# ==============================================================================
# the rest of the engine keeps up
# ==============================================================================
def test_the_sparsity_pattern_survives_a_split_block():
    """`jacobian_sparsity` walks the same plan, so it has to fill each
    half where it appears."""
    system = System()
    source = system.add(Constant([1.0, 2.0], name="src"))
    first = system.add(Transformer(2.0, name="A"))
    second = system.add(Transformer(3.0, name="B"))
    plant = system.add(Integrator(name="x"))
    system.connect(source, 0, first, 0)
    system.connect(first, 0, second, 0)
    system.connect(second, 1, first, 1)
    system.connect(source, 1, second, 1)
    system.connect(first, 1, plant, 0)
    system.compile()

    assert any(isinstance(s, PartialOutputs) for s in system.eval_plan)
    pattern = system.jacobian_sparsity()
    assert pattern.shape == (1, 1)
    # the integrator is driven by constants through the transformers, so
    # nothing in this diagram depends on the state
    assert not pattern.any()


def test_every_block_still_appears_once_in_the_derivative_order():
    """A block split across two output steps must not integrate twice."""
    system, first, second = crossed_pair(declare=True)
    models = [data.model for data in system.block_order]
    assert len(models) == len(set(models))


def test_symbolic_fusion_handles_a_split_block():
    """`fusion` walks the same plan and substitutes along it, so it has
    to contribute each half of a split block where that half appears."""
    pytest.importorskip("sympy")
    system, first, _ = crossed_pair(declare=True)
    assert any(isinstance(s, PartialOutputs) for s in system.eval_plan)

    fused = system.fuse()
    _, output_error = fused.verify(samples=5)
    assert output_error < 1e-12
