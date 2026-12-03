import pytest
import numpy as np
from blocksim import System, Simulator, Constant, Sum


def test_sum_basic():
    # 2 inputs, default width=1
    blk_sum = Sum(signs="+-")
    assert blk_sum.num_inputs == 2
    assert blk_sum.num_outputs == 1

    u = np.array([5.5, 3.2])
    y = blk_sum.output(0.0, u)
    assert np.allclose(y, [2.3])


def test_sum_vector_width():
    # 3 inputs of width 2
    blk_sum = Sum(signs="+-+", width=2)
    assert blk_sum.num_inputs == 6
    assert blk_sum.num_outputs == 2

    u = np.array(
        [
            1.0,
            2.0,  # input 1 (+)
            3.0,
            5.0,  # input 2 (-)
            10.0,
            -1.0,  # input 3 (+)
        ]
    )
    y = blk_sum.output(0.0, u)
    # Expected: [1.0 - 3.0 + 10.0, 2.0 - 5.0 + (-1.0)] = [8.0, -4.0]
    assert np.allclose(y, [8.0, -4.0])


def test_sum_invalid_sign():
    blk_sum = Sum(signs="+x")
    u = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="Invalid sign: x"):
        blk_sum.output(0.0, u)


def test_sum_simulation():
    sys = System()

    c1 = Constant(value=[1.0, 2.0])
    c2 = Constant(value=[0.5, -1.0])

    blk_sum = Sum(signs="+-", width=2)

    sys.add(c1)
    sys.add(c2)
    sys.add(blk_sum)

    # Connect outputs of c1 to first input port of sum
    sys.connect(c1, 0, blk_sum, 0)
    sys.connect(c1, 1, blk_sum, 1)
    # Connect outputs of c2 to second input port of sum
    sys.connect(c2, 0, blk_sum, 2)
    sys.connect(c2, 1, blk_sum, 3)

    sys.compile()

    sim = Simulator(sys)
    t, y = sim.run(0.0, 1.0, dt_max=0.1)

    sum_out_idx = sys.blocks_spec[blk_sum].output_index

    # Expected: c1 - c2 = [1.0 - 0.5, 2.0 - (-1.0)] = [0.5, 3.0]
    assert np.allclose(y[sum_out_idx[0], :], 0.5)
    assert np.allclose(y[sum_out_idx[1], :], 3.0)
