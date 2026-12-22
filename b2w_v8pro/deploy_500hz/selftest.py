"""Standalone offline readiness & <20 ms latency verifier for SuperMimic B2-W v8PRO."""
import hashlib
import time
import unittest
from pathlib import Path
import numpy as np
from runtime import Session

DIR = Path(__file__).resolve().parent
V8_ROOT = DIR.parent
EXPECTED_V8PRO_SHA256 = "ed8471b815ca1e5b1285aca69c3dfd9618e6d5b3c837cf45befed1b91f89baf6"


def resolve_assets():
    model = DIR / "v8pro.onnx" if (DIR / "v8pro.onnx").exists() else V8_ROOT / "v8pro.onnx"
    vecs = DIR / "vectors.npz" if (DIR / "vectors.npz").exists() else V8_ROOT / "vectors.npz"
    return model, vecs


class TestV8ProSelfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path, cls.vec_path = resolve_assets()
        sha = hashlib.sha256(cls.model_path.read_bytes()).hexdigest()
        assert sha == EXPECTED_V8PRO_SHA256, f"SHA mismatch: {sha}"
        cls.net = Session(cls.model_path)
        cls.x = np.load(cls.vec_path, allow_pickle=False)

    def test_01_io_contract_and_vector_parity(self):
        x = self.x
        for i in range(len(x["history"])):
            self.net.delay_ms = float(x["delay_ms"][i, 0])
            self.net.memory = x["memory"][i : i + 1].copy()
            y = self.net.run(None, {k: x[k][i : i + 1] for k in ("history", "context")})[0]
            np.testing.assert_allclose(y[0], x["action"][i], rtol=0, atol=2e-5)
            np.testing.assert_allclose(self.net.memory[0], x["next_memory"][i], rtol=0, atol=2e-6)

    def test_02_quiet_stand_gyro_bias_and_v_int_reset(self):
        self.net.reset()
        self.net.delay_ms = 8.0
        h = np.zeros((1, 20, 57), dtype=np.float32)
        h[:, :, 33] = -1.0
        h[:, :, 36] = 9.81
        h[:, :, 30] = 0.006  # +0.006 rad/s yaw gyro drift
        h[:, :, 56] = 0.55
        c = np.zeros((1, 95), dtype=np.float32)
        c[0, 1] = 1.0
        for _ in range(70):
            self.net.run(None, {"history": h, "context": c})
        self.assertGreater(self.net.memory[0, 23], 0.89)
        self.assertGreater(self.net.memory[0, 24], 0.001)
        self.assertAlmostEqual(float(self.net.memory[0, 4]), 0.0, places=7)

    def test_03_cpu_realtime_latency_under_20ms(self):
        self.net.reset()
        self.net.delay_ms = 8.0
        inputs = {k: self.x[k][:1] for k in ("history", "context")}
        ms = []
        for _ in range(1001):
            t0 = time.perf_counter_ns()
            self.net.run(None, inputs)
            ms.append((time.perf_counter_ns() - t0) / 1e6)
        p50, p99, mx = np.percentile(ms[1:], [50, 99, 100])
        print(f"v8PRO ORT CPU ms: cold={ms[0]:.3f} p50={p50:.3f} p99={p99:.3f} max={mx:.3f}")
        self.assertLess(mx, 20.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
