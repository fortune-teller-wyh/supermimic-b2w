"""Comprehensive offline unit & end-to-end tests for SuperMimic B2-W v8PRO 500 Hz deployment stack."""
import csv
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

DIR = Path(__file__).resolve().parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

import adapter as ad
import check_captured_stand as ccs
from transfer import Transfer, is_stationary
import v8pro_sender_500hz as snd

try:
    import zmq as _zmq
except ImportError:
    _zmq = None


def _resolve_model() -> tuple[Path, str]:
    for cand in (DIR / "v8pro.onnx", DIR.parent / "v8pro.onnx", DIR.parent.parent / "v5/field/rc6.onnx"):
        if cand.exists():
            return cand, hashlib.sha256(cand.read_bytes()).hexdigest()
    raise FileNotFoundError("No ONNX model found for test_v8pro_deploy")


class TestV8ProDeploy500Hz(unittest.TestCase):
    def setUp(self):
        self.stand = np.zeros((5, 16))
        self.stand[0, :12] = np.tile([0.0, 0.67, -1.30], 4)
        self.stand[2, :12] = 1000.0
        self.stand[3, :12] = 10.0
        self.stand[3, 12:] = 10.0
        self.goal = np.zeros((5, 16))
        self.goal[0, :12] = np.tile([0.0, 0.88, -1.66], 4)
        self.goal[1, 12:] = 3.0
        self.goal[2, :12] = np.tile([180.0, 115.0, 115.0], 4)
        self.goal[3, :12] = np.tile([4.5, 3.0, 3.0], 4)
        self.goal[3, 12:] = 10.0

    def test_zero_pickle_action_to_fields_matches_roundtrip(self):
        a = np.linspace(-0.4, 0.4, 16)
        f1 = ad.action_to_fields(a, wheel_kd=10.0)
        f2 = ad.offline_roundtrip(a, wheel_kd=10.0)
        np.testing.assert_allclose(f1, f2, atol=1e-6)
        self.assertTrue(np.allclose(f1[3, 12:], 10.0))

    def test_stationary_allows_in_place_pivot(self):
        self.assertTrue(is_stationary(0.0, 0.0, 0.0))
        self.assertFalse(is_stationary(0.0, 0.0, 0.3))
        self.assertFalse(is_stationary(0.1, 0.0, 0.0))

    def test_bidirectional_wheel_ramp_fade_in_and_fade_out(self):
        tr = Transfer(self.stand, np.zeros(12), steps=10, wheel_ramp_steps=5, wheel_ramp_down_steps=4)
        for _ in range(10):
            out = tr.step(self.goal, False)
            self.assertFalse(out[1, 12:].any())
        # Fade in: 0.2, 0.4, 0.6, 0.8, 1.0
        for k in range(1, 6):
            out = tr.step(self.goal, False)
            np.testing.assert_allclose(out[1, 12:], self.goal[1, 12:] * (k / 5.0), atol=1e-9)
        # Fade out smoothly on stop (neutral=True): 0.75, 0.50, 0.25, 0.00 (no single-tick snap!)
        for k in (0.75, 0.50, 0.25, 0.00):
            out = tr.step(self.goal, True)
            np.testing.assert_allclose(out[1, 12:], self.goal[1, 12:] * k, atol=1e-9)

    def test_pivot_scheduler_stationary_gated_entry_and_exit(self):
        ps = snd.PivotScheduler(enabled=True, enter_wz=0.08, exit_wz=0.02, max_lin=0.02)
        # During handover -> never enters pivot
        _, _, _, piv, _ = ps.update_50hz(0.0, 0.0, 0.35, handover_done=False)
        self.assertFalse(piv)
        # Moving turn (vx=0.20, wz=0.35) -> stays rolling (pivot=False)
        _, _, _, piv, _ = ps.update_50hz(0.20, 0.0, 0.35, handover_done=True)
        self.assertFalse(piv)
        # Standstill + Q (vx=0.0, wz=0.35) -> enters pivot=True with locked vx=0
        vx, vy, wz, piv, step_i = ps.update_50hz(0.0, 0.0, 0.35, handover_done=True)
        self.assertTrue(piv)
        self.assertEqual((vx, vy, wz, step_i), (0.0, 0.0, 0.35, 0))
        # Even if vx nudges slightly while in_pivot, vx remains locked at 0.0 until wz returns near 0
        vx, _, _, piv, step_i = ps.update_50hz(0.05, 0.0, 0.35, handover_done=True)
        self.assertTrue(piv)
        self.assertEqual((vx, step_i), (0.0, 1))
        # Release Q (wz -> 0.01 < 0.02) -> exits pivot cleanly
        _, _, _, piv, _ = ps.update_50hz(0.0, 0.0, 0.01, handover_done=True)
        self.assertFalse(piv)

    def test_teleop_default_vy_zero_locks_lateral_keys(self):
        kb = snd.TeleopKeyboard(vmax=(0.25, 0.0, 0.35))
        kb.apply_key("a", now_s=1.0)
        kb.apply_key("d", now_s=1.2)
        np.testing.assert_allclose(kb.target(), [0.0, 0.0, 0.0])
        kb.apply_key("w", now_s=2.0)
        np.testing.assert_allclose(kb.target(), [0.25, 0.0, 0.0])

    def test_adapter_variable_gain_and_guards(self):
        wire = ad.encode_fields(self.stand)
        self.assertTrue(wire.startswith(ad.PREFIX))
        bad = self.stand.copy()
        bad[2, 0] = 2000.0
        with self.assertRaises(ValueError):
            ad.checked_fields(bad)
        jump = self.stand.copy()
        jump[0, 1] += 0.75
        with self.assertRaises(ValueError):
            ad.checked_fields(jump, prev_fields=self.stand)

    def test_safe_return_smooth_high_speed_wheel_ramp_down(self):
        fast = self.goal.copy()
        fast[1, 12:] = 20.0
        prev = fast.copy()
        for r_i in range(1, snd.RETURN_STEPS + 1):
            out_f = snd.blend_fields_affine(fast, self.stand, r_i / float(snd.RETURN_STEPS))
            ad.encode_fields(out_f, prev_fields=prev)
            prev = out_f
        np.testing.assert_allclose(prev[1, 12:], 0.0, atol=1e-9)
        np.testing.assert_allclose(prev[0, :12], self.stand[0, :12], atol=1e-9)

    def test_capture_analyzer_nominal(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cap"
            q_meas = np.array(
                [-0.016, 0.666, -1.351, 0.017, 0.664, -1.350,
                 0.014, 0.663, -1.356, -0.009, 0.665, -1.354, 0, 0, 0, 0],
                dtype=float,
            )
            tau_est = self.stand[2] * (self.stand[0] - q_meas)
            with (Path(str(p) + "_lowcmd.csv")).open("w", newline="") as fc:
                wr = csv.writer(fc)
                wr.writerow(["host_ns"] + [f"m{i}_{k}" for i in range(16) for k in ("mode", "q", "dq", "kp", "kd", "tau")])
                for n in range(150):
                    row = [1_000_000_000 + n * 2_000_000]
                    for i in range(16):
                        row.extend([1, self.stand[0, i], self.stand[1, i], self.stand[2, i], self.stand[3, i], self.stand[4, i]])
                    wr.writerow(row)
            with (Path(str(p) + "_lowstate.csv")).open("w", newline="") as fs:
                wr = csv.writer(fs)
                wr.writerow(["host_ns", "tick", "roll", "pitch", "yaw", "gx", "gy", "gz", "ax", "ay", "az"]
                            + [f"m{i}_{k}" for i in range(16) for k in ("q", "dq", "tau_est", "lost")])
                for n in range(150):
                    row = [1_000_500_000 + n * 2_000_000, 5000 + n * 2, 0, 0, 0, 0, 0, 0, 0, 0, 9.81]
                    for i in range(16):
                        row.extend([q_meas[i], 0.0, tau_est[i], 0])
                    wr.writerow(row)
            rep = ccs.analyze(Path(str(p) + "_lowcmd.csv"), Path(str(p) + "_lowstate.csv"), Path(td) / "snap.json")
            self.assertTrue(rep["ready_for_handover"])
            self.assertTrue(rep["transfer_validated"])

    @unittest.skipIf(_zmq is None, "pyzmq not installed in this Python env")
    def test_sender_dryrun_nominal_fault_and_return_tilt_abort(self):
        mpath, msha = _resolve_model()
        with tempfile.TemporaryDirectory() as td:
            out_ok = Path(td) / "ok"
            subprocess.run(
                [sys.executable, str(DIR / "v8pro_sender_500hz.py"),
                 "--mode", "dry-run", "--model", str(mpath), "--expected-sha256", msha,
                 "--duration-s", "3.5", "--wheel-ramp", "--out", str(out_ok)],
                capture_output=True, text=True, check=True,
            )
            meta = json.loads((out_ok / "run_meta.json").read_text())
            self.assertFalse(meta["fault_latched"])
            self.assertTrue(meta["safe_return_completed"])
            self.assertEqual(meta["wheel_kd"], 10.0)

            # Inject excessive tilt *during* return-to-stand (100 warmup + 1750 run + 50 return = cycle 1900)
            out_tilt = Path(td) / "ret_tilt"
            res_t = subprocess.run(
                [sys.executable, str(DIR / "v8pro_sender_500hz.py"),
                 "--mode", "dry-run", "--model", str(mpath), "--expected-sha256", msha,
                 "--duration-s", "3.5", "--inject-tilt-cycle", "1900", "--out", str(out_tilt)],
                capture_output=True, text=True,
            )
            self.assertEqual(res_t.returncode, 2)
            meta_t = json.loads((out_tilt / "run_meta.json").read_text())
            self.assertTrue(meta_t["fault_latched"])
            self.assertFalse(meta_t["safe_return_completed"])
            self.assertIn("excessive_tilt_during_return", meta_t["fault_reason"])

    @unittest.skipIf(_zmq is None, "pyzmq not installed in this Python env")
    def test_teleop_auto_pivot_and_safe_return(self):
        mpath, msha = _resolve_model()

        class PivotKB(snd.TeleopKeyboard):
            def __init__(self):
                super().__init__(vmax=(0.25, 0.0, 0.35))
                self.calls = 0
                self.apply_key("q")  # Pure in-place yaw -> must trigger auto-pivot after handover!

            def target(self):
                self.calls += 1
                if self.calls >= 1750:
                    self.quit = True
                return super().target()

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "teleop_piv"
            args = SimpleNamespace(
                mode="teleop",
                model=str(mpath),
                expected_sha256=msha,
                standing_snapshot=None,
                iface="enp10s0",
                domain_id=0,
                state_backend="read-state",
                read_state_bin="/nonexistent",
                max_same_tick_cycles=5,
                endpoint="tcp://127.0.0.1:5555",
                handshake_timeout_s=1.0,
                duration_s=0.0,
                delay_ms=8.0,
                profile="zero",
                allow_motion=True,
                teleop_vx=0.25,
                teleop_vy=0.0,
                teleop_wz=0.35,
                teleop_accel_xy=0.50,
                teleop_accel_wz=1.00,
                teleop_idle_zero=30.0,
                teleop_dryrun=True,
                wheel_ramp=True,
                wheel_kd=10.0,
                phase_mode="run",
                pivot_mode="auto",
                no_safe_return=False,
                no_offset=False,
                allow_static_lost=False,
                max_init_q_gap_rad=0.15,
                max_init_tau_gap_nm=8.0,
                max_tilt_deg=25.0,
                realtime=False,
                no_trace=False,
                inject_fault_cycle=None,
                inject_tilt_cycle=None,
                out=str(out_dir),
            )
            meta = snd.run_sender(args, teleop_kb=PivotKB())
            self.assertFalse(meta["fault_latched"])
            self.assertTrue(meta["safe_return_completed"])
            self.assertGreater(meta["pivot_frames"], 15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
