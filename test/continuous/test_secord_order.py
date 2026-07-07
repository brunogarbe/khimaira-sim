import pytest
import numpy as np
from khimsim import System, Simulator, Constant, Step, SecondOrderIntegrator, SecondOrderIntegratorLimited

def test_second_order_integrator_free():
    sys = System()
    # Constant acceleration u = 2.0
    c = Constant(value=2.0)
    # Initial position = 1.0, initial velocity = -1.0
    so_int = SecondOrderIntegrator(initial_position=1.0, initial_velocity=-1.0)
    
    sys.add(c)
    sys.add(so_int)
    sys.connect(c, 0, so_int, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 4.0, dt_max=0.05)
    
    out_indices = sys.blocks_spec[so_int].output_index
    pos_out = y[out_indices[0], :]
    vel_out = y[out_indices[1], :]
    
    # Analytical: pos(t) = 1.0 - t + t^2; vel(t) = -1.0 + 2.0 * t
    pos_expected = 1.0 - t + t**2
    vel_expected = -1.0 + 2.0 * t
    
    assert np.allclose(pos_out, pos_expected, atol=1e-3)
    assert np.allclose(vel_out, vel_expected, atol=1e-3)

def test_second_order_integrator_limited():
    sys = System()
    # Acceleration u = 0.0
    c = Constant(value=0.0)
    # Limit min = 0.0, max = 5.0
    # Initial position = 0.0, initial velocity = 2.0
    so_int_lim = SecondOrderIntegratorLimited(
        initial_position=0.0,
        initial_velocity=2.0,
        limit_min=0.0,
        limit_max=5.0
    )
    
    sys.add(c)
    sys.add(so_int_lim)
    sys.connect(c, 0, so_int_lim, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 4.0, dt_max=0.05)
    
    out_indices = sys.blocks_spec[so_int_lim].output_index
    pos_out = y[out_indices[0], :]
    vel_out = y[out_indices[1], :]
    
    # Hits max limit (5.0) at t = 2.5
    for ti, pos, vel in zip(t, pos_out, vel_out):
        if ti < 2.5:
            # Position should increase linearly, velocity should be constant 2.0
            assert np.isclose(pos, 2.0 * ti, atol=1e-2)
            assert np.isclose(vel, 2.0, atol=1e-2)
        else:
            # Clamped to limit
            assert np.isclose(pos, 5.0, atol=1e-2)
            assert np.isclose(vel, 0.0, atol=1e-2)

def test_second_order_integrator_limited_recovery():
    sys = System()
    # Step input (acceleration) starts at 0.0 and steps to -3.0 at t=2.0
    step = Step(step_time=2.0, initial_value=0.0, final_value=-3.0)
    # Limit min = 0.0, max = 5.0
    # Initial position = 4.0, initial velocity = 1.0
    so_int_lim = SecondOrderIntegratorLimited(
        initial_position=4.0,
        initial_velocity=1.0,
        limit_min=0.0,
        limit_max=5.0
    )
    
    sys.add(step)
    sys.add(so_int_lim)
    sys.connect(step, 0, so_int_lim, 0)
    sys.compile()
    
    sim = Simulator(sys)
    t, y = sim.run(0.0, 4.0, dt_max=0.01)
    
    out_indices = sys.blocks_spec[so_int_lim].output_index
    pos_out = y[out_indices[0], :]
    vel_out = y[out_indices[1], :]
    
    # Chronology:
    # 1. t in [0.0, 1.0): Position goes from 4.0 to 5.0 (hits limit at t=1.0), vel = 1.0.
    # 2. t in [1.0, 2.0): Clamped at position 5.0, vel = 0.0. Acceleration is still 0.0.
    # 3. t in [2.0, 4.0): Acceleration steps to -3.0. Output should immediately move off the limit.
    #    Velocity starts integrating -3.0, position integrates velocity.
    
    # Clamp phase check at t = 1.5
    pos_at_15 = np.interp(1.5, t, pos_out)
    vel_at_15 = np.interp(1.5, t, vel_out)
    assert np.isclose(pos_at_15, 5.0, atol=1e-3)
    assert np.isclose(vel_at_15, 0.0, atol=1e-3)
    
    # Recovery phase check at t = 2.5:
    # Since velocity state was not reset, at t = 2.0, x[1] = 1.0.
    # For t >= 2.0, dx[1] = -3.0.
    # Therefore, x[1](t) = 1.0 - 3.0 * (t - 2.0).
    # Since x[1] becomes negative only when t > 2.3333, velocity output is:
    #   vel(t) = 0.0 for t in [2.0, 2.3333]
    #   vel(t) = 1.0 - 3.0 * (t - 2.0) for t > 2.3333.
    # At t = 2.5: vel(2.5) = 1.0 - 3.0 * 0.5 = -0.5.
    # Position:
    #   pos(t) = 5.0 for t in [2.0, 2.3333]
    #   pos(t) = 5.0 + \int_{2.3333}^{t} (1.0 - 3.0*(s-2.0)) ds
    #          = 5.0 - 1.5 * (t - 2.3333)^2
    # At t = 2.5: pos(2.5) = 5.0 - 1.5 * (0.16667)^2 = 5.0 - 0.04167 = 4.95833.
    
    vel_at_25 = np.interp(2.5, t, vel_out)
    pos_at_25 = np.interp(2.5, t, pos_out)
    
    assert np.isclose(vel_at_25, -0.5, atol=1e-2)
    assert np.isclose(pos_at_25, 4.95833, atol=1e-2)
