import numpy as np
import pytest
from khimsim import System, Simulator, BandLimitedWhiteNoise
from khimsim.auxiliar import check_signal_similarity

def test_white_noise_default_params():
        t_final = 0.5
        t_sample = 0.01

        # Verify constructor defaults
        rng_ref = np.random.default_rng(42)
        noise = BandLimitedWhiteNoise(seed=42)

        # Assert class variables
        assert np.allclose(noise.psd, [0.1])
        assert noise.sample_time == 0.1
        assert noise.num_outputs == 1
        assert noise.num_discrete == 1

        # Direct value check (variance = psd/sample_time = 0.1/0.1 = 1.0 -> std = 1.0)
        expected_init = rng_ref.normal(0.0, 1.0)
        assert np.allclose(noise.output(0.0), expected_init)

        sys = System()
        sys.add(noise)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        # Build reference signal
        rng_ref2 = np.random.default_rng(42)
        _ = rng_ref2.normal(0.0, 1.0)
        tick_vals = [rng_ref2.normal(0.0, 1.0) for _ in range(10)]

        # Clean duplicates (keeping only post-update)
        mask_keep = np.ones(len(res.t), dtype=bool)
        for i in range(len(res.t) - 1):
                if abs(res.t[i] - res.t[i+1]) < 1e-9:
                        mask_keep[i] = False
        t_clean = res.t[mask_keep]
        y_clean = res[noise[0]][mask_keep]

        # Generate y_ref_clean on t_clean
        y_ref_clean = np.zeros_like(t_clean)
        for i, ti in enumerate(t_clean):
                tick_idx = int(ti / 0.1 + 1e-9)
                y_ref_clean[i] = tick_vals[tick_idx]

        assert check_signal_similarity(t_clean, y_clean, t_clean, y_ref_clean, rtol=1e-5, atol=1e-8)

def test_white_noise_scalar():
        t_final = 0.3
        t_sample = 0.01

        # Custom PSD and sample time (variance = 0.2 / 0.05 = 4.0 -> std = 2.0)
        noise = BandLimitedWhiteNoise(psd=0.2, sample_time=0.05, seed=123)

        assert np.allclose(noise.psd, [0.2])
        assert noise.sample_time == 0.05

        sys = System()
        sys.add(noise)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        rng_ref = np.random.default_rng(123)
        _ = rng_ref.normal(0.0, 2.0)
        tick_vals = [rng_ref.normal(0.0, 2.0) for _ in range(10)]

        # Clean duplicates
        mask_keep = np.ones(len(res.t), dtype=bool)
        for i in range(len(res.t) - 1):
                if abs(res.t[i] - res.t[i+1]) < 1e-9:
                        mask_keep[i] = False
        t_clean = res.t[mask_keep]
        y_clean = res[noise[0]][mask_keep]

        y_ref_clean = np.zeros_like(t_clean)
        for i, ti in enumerate(t_clean):
                tick_idx = int(ti / 0.05 + 1e-9)
                y_ref_clean[i] = tick_vals[tick_idx]

        assert check_signal_similarity(t_clean, y_clean, t_clean, y_ref_clean, rtol=1e-5, atol=1e-8)

def test_white_noise_vector():
        t_final = 0.2
        t_sample = 0.01

        # Vector PSD configuration (variance0 = 0.1/0.1=1.0->std0=1.0; variance1 = 0.4/0.1=4.0->std1=2.0)
        noise = BandLimitedWhiteNoise(psd=[0.1, 0.4], sample_time=0.1, seed=456)

        assert np.allclose(noise.psd, [0.1, 0.4])
        assert noise.num_outputs == 2

        sys = System()
        sys.add(noise)
        sys.compile()

        sim = Simulator(sys)
        res = sim.run(0.0, t_final, dt_max=t_sample)

        rng_ref = np.random.default_rng(456)
        std_devs = np.sqrt(np.array([0.1, 0.4]) / 0.1)
        _ = rng_ref.normal([0.0, 0.0], std_devs)
        tick_vals = [rng_ref.normal([0.0, 0.0], std_devs) for _ in range(10)]

        # Clean duplicates
        mask_keep = np.ones(len(res.t), dtype=bool)
        for i in range(len(res.t) - 1):
                if abs(res.t[i] - res.t[i+1]) < 1e-9:
                        mask_keep[i] = False
        t_clean = res.t[mask_keep]
        y_clean0 = res[noise[0]][mask_keep]
        y_clean1 = res[noise[1]][mask_keep]

        y_ref_clean0 = np.zeros_like(t_clean)
        y_ref_clean1 = np.zeros_like(t_clean)
        for i, ti in enumerate(t_clean):
                tick_idx = int(ti / 0.1 + 1e-9)
                y_ref_clean0[i] = tick_vals[tick_idx][0]
                y_ref_clean1[i] = tick_vals[tick_idx][1]

        assert check_signal_similarity(t_clean, y_clean0, t_clean, y_ref_clean0)
        assert check_signal_similarity(t_clean, y_clean1, t_clean, y_ref_clean1)

def test_white_noise_invalid_inputs():
        # Type error in PSD
        with pytest.raises(TypeError):
                BandLimitedWhiteNoise(psd="bad")

        # Outputs length mismatch
        with pytest.raises(ValueError):
                BandLimitedWhiteNoise(psd=[0.1, 0.2], outputs=[("outA", None)])
