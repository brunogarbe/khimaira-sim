import runpy
import time
import json
import numpy as np

e = runpy.run_path("examples/robotics/ex01_manipulator.py")
tree = e["load_urdf"](e["URDF"])
ctrl = e["ComputedTorque"](tree)
rng = np.random.default_rng(0)
samples = [rng.normal(scale=0.2, size=15) for _ in range(12)]


def direct(u):
    n = tree.num_joints
    qr, vr, ar, q, v = (u[i * n : (i + 1) * n] for i in range(5))
    return tree.inverse_dynamics(q, v, ar + ctrl.Kd * (vr - v) + ctrl.Kp * (qr - q))


error = max(float(np.max(np.abs(ctrl.torque(u) - direct(u)))) for u in samples)


def timed(fn):
    trials = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(50):
            fn(samples[0])
        trials.append((time.perf_counter() - start) / 50)
    return min(trials)


old = timed(ctrl.torque)
new = timed(direct)
print(
    json.dumps(
        {
            "case": "computed_torque_equivalent_form",
            "samples": len(samples),
            "max_absolute_difference": error,
            "baseline_us": old * 1e6,
            "direct_inverse_dynamics_us": new * 1e6,
            "speedup": old / new,
        }
    )
)
