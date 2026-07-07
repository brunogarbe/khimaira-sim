import pytest
import numpy as np
from khimsim import System, Simulator, Constant, Gain

def test_gain_scalar():
    gain = Gain(K=3.5)
    assert gain.num_inputs == 1
    assert gain.num_outputs == 1
    
    u = np.array([2.0])
    y = gain.output(0.0, u)
    assert np.allclose(y, [7.0])

def test_gain_vector():
    gain = Gain(K=[1.5, -2.0, 3.0])
    assert gain.num_inputs == 3
    assert gain.num_outputs == 3
    
    u = np.array([2.0, 4.0, -1.0])
    y = gain.output(0.0, u)
    assert np.allclose(y, [3.0, -8.0, -3.0])

def test_gain_matrix():
    K = [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0]
    ]
    gain = Gain(K=K)
    assert gain.num_inputs == 2
    assert gain.num_outputs == 3
    
    u = np.array([10.0, 20.0])
    y = gain.output(0.0, u)
    # Expected: [10*1 + 20*2, 10*3 + 20*4, 10*5 + 20*6] = [50, 110, 170]
    assert np.allclose(y, [50.0, 110.0, 170.0])

def test_gain_invalid_dim():
    K_3d = np.ones((2, 2, 2))
    with pytest.raises(ValueError, match="Gain K must be 0D"):
        Gain(K=K_3d)

def test_gain_simulation():
    sys = System()
    
    c = Constant(value=[2.0, -3.0])
    # K matrix of shape (1, 2)
    gain = Gain(K=[[2.0, 3.0]])
    
    sys.add(c)
    sys.add(gain)
    sys.connect(c, 0, gain, 0)
    sys.connect(c, 1, gain, 1)
    
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 1.0, dt_max=0.1)
    
    gain_out_idx = sys.blocks_spec[gain].output_index[0]
    
    # Expected: 2.0 * 2.0 + (-3.0) * 3.0 = 4.0 - 9.0 = -5.0
    assert np.allclose(y[gain_out_idx, :], -5.0)
