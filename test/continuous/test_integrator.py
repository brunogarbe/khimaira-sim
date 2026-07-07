import pytest
import numpy as np
from khimsim import System, Simulator, Step, Constant, Integrator, IntegratorLimited

def test_integrator_scalar():
    sys = System()
    # Constant input of 2.0
    c = Constant(value=2.0)
    # Integrator with initial value 1.5
    intg = Integrator(initial_value=1.5)
    
    sys.add(c)
    sys.add(intg)
    sys.connect(c, 0, intg, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 4.0, dt_max=0.05)
    
    out_idx = sys.blocks_spec[intg].output_index[0]
    y_out = y[out_idx, :]
    
    # Expected output: 1.5 + 2.0 * t
    y_expected = 1.5 + 2.0 * t
    assert np.allclose(y_out, y_expected, atol=1e-4)

def test_integrator_vector():
    sys = System()
    # Vector input of [1.0, -0.5]
    c = Constant(value=[1.0, -0.5])
    # Vector integrator with initial values [2.0, 10.0]
    intg = Integrator(initial_value=[2.0, 10.0])
    
    sys.add(c)
    sys.add(intg)
    sys.connect(c, 0, intg, 0)
    sys.connect(c, 1, intg, 1)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 3.0, dt_max=0.05)
    
    out_indices = sys.blocks_spec[intg].output_index
    y0_out = y[out_indices[0], :]
    y1_out = y[out_indices[1], :]
    
    assert np.allclose(y0_out, 2.0 + 1.0 * t, atol=1e-4)
    assert np.allclose(y1_out, 10.0 - 0.5 * t, atol=1e-4)

def test_integrator_limited_clamping():
    sys = System()
    # Step input starting at t=0, amplitude 3.0
    step = Step(step_time=0.0, initial_value=3.0, final_value=3.0)
    # Integrator limited between -2.0 and 4.0, initial value 0.0
    intg_lim = IntegratorLimited(initial_value=0.0, limit_min=-2.0, limit_max=4.0)
    
    sys.add(step)
    sys.add(intg_lim)
    sys.connect(step, 0, intg_lim, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 3.0, dt_max=0.05)
    
    out_idx = sys.blocks_spec[intg_lim].output_index[0]
    y_out = y[out_idx, :]
    
    # Check clamping to limit_max
    assert np.all(y_out <= 4.0001)
    assert np.isclose(y_out[-1], 4.0, atol=1e-4)

def test_integrator_limited_anti_windup():
    # Test anti-windup:
    # 1. Drive to limit_max (x = 2.0) with positive input
    # 2. Switch input to negative
    # 3. Output should immediately begin decreasing without windup delay
    
    sys = System()
    # Input starts at 5.0, then steps to -5.0 at t=1.0
    step = Step(step_time=1.0, initial_value=5.0, final_value=-5.0)
    intg_lim = IntegratorLimited(initial_value=0.0, limit_min=-2.0, limit_max=2.0)
    
    sys.add(step)
    sys.add(intg_lim)
    sys.connect(step, 0, intg_lim, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 2.0, dt_max=0.01)
    
    out_idx = sys.blocks_spec[intg_lim].output_index[0]
    y_out = y[out_idx, :]
    
    # Locate indices for specific time points
    idx_limit_hit = np.searchsorted(t, 0.5) # Should be fully clamped by t=0.5 (dx = 5, limit=2)
    idx_step = np.searchsorted(t, 1.0)
    idx_after = np.searchsorted(t, 1.1)
    
    # Verify it hit the limit before t=1.0
    val_at_05 = np.interp(0.5, t, y_out)
    val_at_10 = np.interp(1.0, t, y_out)
    assert np.isclose(val_at_05, 2.0, atol=1e-3)
    assert np.isclose(val_at_10, 2.0, atol=1e-3)
    
    # Verify that it immediately went below 2.0 at t=1.1 (no windup delay)
    # At t=1.1, expected value is: 2.0 - 5.0 * (1.1 - 1.0) = 1.5
    val_at_11 = np.interp(1.1, t, y_out)
    assert np.isclose(val_at_11, 1.5, atol=1e-3)

