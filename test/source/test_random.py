import numpy as np
import pytest
from khimsim import System, Simulator, Random
from khimsim.auxiliar import check_signal_similarity

def test_random_default_params():
        t_final = 0.5
        t_sample = 0.01

        # Verify constructor defaults
        rng_ref = np.random.default_rng(42)
        rand = Random(seed=42)

        # Assert the class variables
        assert np.allclose(rand.mean, [0.0])
        assert np.allclose(rand.std, [1.0])
        assert rand.num_outputs == 1
        assert rand.num_discrete == 1

        # Direct values check (based on seed=42)
        expected_init = rng_ref.normal(0.0, 1.0)
        assert np.allclose(rand.output(0.0), expected_init)

        sys = System()
        sys.add(rand)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        # Build reference signal using same seed and clock ticks (period=0.1)
        rng_ref2 = np.random.default_rng(42)
        # Emulate __init__ first call
        _ = rng_ref2.normal(0.0, 1.0)
        # Pre-generate 10 tick values to cover all possible ticks up to t_final
        tick_vals = [rng_ref2.normal(0.0, 1.0) for _ in range(10)]

        # Clean duplicates (keeping only post-update)
        mask_keep = np.ones(len(res.t), dtype=bool)
        for i in range(len(res.t) - 1):
                if abs(res.t[i] - res.t[i+1]) < 1e-9:
                        mask_keep[i] = False
        t_clean = res.t[mask_keep]
        y_clean = res[rand[0]][mask_keep]

        # Generate y_ref_clean on t_clean
        y_ref_clean = np.zeros_like(t_clean)
        for i, ti in enumerate(t_clean):
                tick_idx = int(ti / 0.1 + 1e-9)
                y_ref_clean[i] = tick_vals[tick_idx]

        # Assert the simulation
        assert check_signal_similarity(t_clean, y_clean, t_clean, y_ref_clean, rtol=1e-5, atol=1e-8)

# =====================================================================================================================
def test_random_scalar():
        t_final = 0.3
        t_sample = 0.01

        # Verify scalar configuration with custom mean, std, period, seed
        rand = Random(mean=5.0, std=2.0, period=0.05, seed=123)

        # Assert the class variables
        assert np.allclose(rand.mean, [5.0])
        assert np.allclose(rand.std, [2.0])
        assert rand.num_outputs == 1

        sys = System()
        sys.add(rand)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        # Build reference signal using same seed and clock ticks (period=0.05)
        rng_ref = np.random.default_rng(123)
        _ = rng_ref.normal(5.0, 2.0)
        tick_vals = [rng_ref.normal(5.0, 2.0) for _ in range(10)]

        # Clean duplicates (keeping only post-update)
        mask_keep = np.ones(len(res.t), dtype=bool)
        for i in range(len(res.t) - 1):
                if abs(res.t[i] - res.t[i+1]) < 1e-9:
                        mask_keep[i] = False
        t_clean = res.t[mask_keep]
        y_clean = res[rand[0]][mask_keep]

        # Generate y_ref_clean on t_clean
        y_ref_clean = np.zeros_like(t_clean)
        for i, ti in enumerate(t_clean):
                tick_idx = int(ti / 0.05 + 1e-9)
                y_ref_clean[i] = tick_vals[tick_idx]

        # Assert the simulation
        assert check_signal_similarity(t_clean, y_clean, t_clean, y_ref_clean, rtol=1e-5, atol=1e-8)

def test_random_vector():
        t_final = 0.2
        t_sample = 0.01

        # Verify vector configuration
        rand = Random(mean=[0.0, 10.0], std=[1.0, 5.0], period=0.1, seed=456)

        # Assert the class variables
        assert np.allclose(rand.mean, [0.0, 10.0])
        assert np.allclose(rand.std, [1.0, 5.0])
        assert rand.num_outputs == 2
        assert rand.num_discrete == 2

        sys = System()
        sys.add(rand)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        # Build reference signals using same seed (period=0.1)
        rng_ref = np.random.default_rng(456)
        _ = rng_ref.normal(rand.mean, rand.std)
        tick_vals = [rng_ref.normal(rand.mean, rand.std) for _ in range(10)]

        # Clean duplicates (keeping only post-update)
        mask_keep = np.ones(len(res.t), dtype=bool)
        for i in range(len(res.t) - 1):
                if abs(res.t[i] - res.t[i+1]) < 1e-9:
                        mask_keep[i] = False
        t_clean = res.t[mask_keep]
        y_clean0 = res[rand[0]][mask_keep]
        y_clean1 = res[rand[1]][mask_keep]

        # Generate y_ref_clean on t_clean
        y_ref_clean0 = np.zeros_like(t_clean)
        y_ref_clean1 = np.zeros_like(t_clean)
        for i, ti in enumerate(t_clean):
                tick_idx = int(ti / 0.1 + 1e-9)
                y_ref_clean0[i] = tick_vals[tick_idx][0]
                y_ref_clean1[i] = tick_vals[tick_idx][1]

        # Assert the simulation
        assert check_signal_similarity(t_clean, y_clean0, t_clean, y_ref_clean0)
        assert check_signal_similarity(t_clean, y_clean1, t_clean, y_ref_clean1)

def test_random_invalid_inputs():
        # Length mismatch between mean and std
        with pytest.raises(ValueError):
                Random(mean=[0.0, 1.0], std=[1.0])

        # Wrong types
        with pytest.raises(TypeError):
                Random(mean="invalid")

def test_random_outputs_validation():
        # Valid outputs list matching num_outputs
        rand = Random(mean=[0.0, 10.0], outputs=[("outA", None), ("outB", None)])

        # Assert the class variables
        assert rand.num_outputs == 2
        assert rand.outputs[0].name == "outA"
        assert rand.outputs[1].name == "outB"

        # Invalid outputs length mismatch
        with pytest.raises(ValueError):
                Random(mean=[0.0, 10.0], outputs=[("outA", None)])
