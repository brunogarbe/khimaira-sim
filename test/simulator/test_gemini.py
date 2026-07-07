import pytest
import numpy as np
from khimsim import (
    System, Simulator, SimulatorGemini,
    Sine, Integrator, Step, ZeroOrderHolder, PeriodicClock, Sum, Gain
)

def test_gemini_continuous_simulation():
    # Model: Sine -> Integrator
    sys = System()
    u = Sine(amplitude=2.0, frequency=1.0)
    intg = Integrator(initial_value=0.0)
    sys.add(u)
    sys.add(intg)
    u[0] >> intg[0]
    sys.compile()
    
    # Run Scipy-based simulator
    sim_scipy = Simulator(sys)
    res_scipy = sim_scipy.run(0.0, 5.0, dt_max=0.05)
    
    # Run Gemini-based simulator
    sim_gemini = SimulatorGemini(sys)
    res_gemini = sim_gemini.run(0.0, 5.0, dt_max=0.05)
    
    # Assert time grids and outputs are similar
    # (Since adaptive step sizes might slightly differ, we interpolate)
    t_common = np.linspace(0.0, 5.0, 100)
    y_scipy = np.interp(t_common, res_scipy.t, res_scipy.y[0])
    y_gemini = np.interp(t_common, res_gemini.t, res_gemini.y[0])
    
    assert np.allclose(y_scipy, y_gemini, rtol=1e-3, atol=1e-3)


def test_gemini_discrete_simulation():
    # Model: Step -> ZeroOrderHolder
    sys = System()
    clock = PeriodicClock(period=0.5)
    u = Step(step_time=1.2, initial_value=0.0, final_value=3.0)
    zoh = ZeroOrderHolder(clock=clock)
    sys.add(u)
    sys.add(zoh)
    u[0] >> zoh[0]
    sys.compile()
    
    sim_scipy = Simulator(sys)
    res_scipy = sim_scipy.run(0.0, 3.0, dt_max=0.1)
    
    sim_gemini = SimulatorGemini(sys)
    res_gemini = sim_gemini.run(0.0, 3.0, dt_max=0.1)
    
    t_common = np.linspace(0.0, 3.0, 60)
    y_scipy = np.interp(t_common, res_scipy.t, res_scipy.y[0])
    y_gemini = np.interp(t_common, res_gemini.t, res_gemini.y[0])
    
    assert np.allclose(y_scipy, y_gemini, rtol=1e-3, atol=1e-3)


def test_gemini_algebraic_loop():
    # Create an algebraic loop: y = 2 * (u - y) => 3y = 2u => y = 2/3 u
    sys = System()
    u = Sine(amplitude=3.0, frequency=1.0)
    sum_blk = Sum(signs="+-")
    gain = Gain(K=2.0)
    sys.add(u)
    sys.add(sum_blk)
    sys.add(gain)
    
    u[0] >> sum_blk[0]
    gain[0] >> sum_blk[1]      # feedback loop: gain -> sum negative port
    sum_blk[0] >> gain[0]      # sum -> gain
    sys.compile()
    
    sim_scipy = Simulator(sys)
    res_scipy = sim_scipy.run(0.0, 2.0, dt_max=0.1)
    
    sim_gemini = SimulatorGemini(sys)
    res_gemini = sim_gemini.run(0.0, 2.0, dt_max=0.1)
    
    t_common = np.linspace(0.0, 2.0, 50)
    y_scipy = np.interp(t_common, res_scipy.t, res_scipy.y[0])
    y_gemini = np.interp(t_common, res_gemini.t, res_gemini.y[0])
    
    assert np.allclose(y_scipy, y_gemini, rtol=1e-4, atol=1e-4)
