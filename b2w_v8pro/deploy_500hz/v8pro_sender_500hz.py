"""Field-ready 500 Hz v8PRO handover & sender for Unitree B2-W (ZERO changes to onboard motor.py).

Upgrades in v8PRO over RC6 sender:
  1. Defaults aligned to real B2-W physics: --model v8pro.onnx, --wheel-kd 10.0 (zero handover Kd step),
     --teleop-vy 0.0 (prevents accidental out-of-distribution lateral roller commands), --delay-ms 8.0.
  2. Automatic stationary-gated in-place pivot scheduling (--pivot-mode auto): smoothly switches context
     into true 1.6 Hz in-place pivot gait when turning from standstill (Q/E or pivot_left35/pivot_right35)
     and locks linear velocity until yaw command returns to zero.
  3. Bidirectional smooth wheel ramp (0.30 s fade-in + 0.15 s fade-out) eliminating stop-snap pitch jerk.
  4. Live non-blocking tilt/health monitoring *during* the 1.0 s return-to-stand (aborts & closes ZMQ on tip).
  5. Unified time.monotonic_ns() clock domain across read-state, DDS, and dry-run backends + zero-pickle loop.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import gc
import gzip
import hashlib
import itertools
import json
import math
import os
import select
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

try:
    import termios
except ImportError:
    termios = None

import numpy as np

DIR = Path(__file__).resolve().parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))
ROOT_V8PRO = DIR.parent
if str(ROOT_V8PRO) not in sys.path:
    sys.path.insert(0, str(ROOT_V8PRO))

for _extra in (
    Path("/home/yuhan/b2w-rc6/runs/stand-RTx6W63D/bench/lib"),
    ROOT_V8PRO / "runs/stand-RTx6W63D/bench/lib",
):
    if _extra.exists() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

try:
    import zmq
except ImportError:
    zmq = None

import adapter as ad
from transfer import Transfer, checked, estimate_offset, is_stationary

KNOWN_MODEL_SHAS = {
    "ed8471b815ca1e5b1285aca69c3dfd9618e6d5b3c837cf45befed1b91f89baf6": "v8pro.onnx",
    "177b679c006c80dbec2d14c4837a164dea5cef060845e6ef7934bcf90f269876": "rc7.onnx",
    "32615a8f403bdf167b1c88d1e9a077b6e1a7486b0cc411880ccbde1c612ed1e3": "rc6.onnx",
}
ROLL_HZ = 3.5639604024177527   # From b2w_v44/mixed.json x[0]
PIVOT_HZ = 1.6000000000000000  # From b2w_v4/policy.json frequency
HZ = 500
DT = 1.0 / HZ
SUBSTEPS = 10          # 500 Hz / 50 Hz
HANDOVER_STEPS = 1500  # 3.0 s @ 500 Hz
RETURN_STEPS = 500     # 1.0 s @ 500 Hz smooth return-to-stand before exit
WHEEL_RAMP_STEPS = 150       # 0.30 s smooth wheel fade-in
WHEEL_RAMP_DOWN_STEPS = 75   # 0.15 s smooth wheel fade-out on stop
TARGET_HEIGHT = 0.55

LEG_NAMES = [f"{leg}_{j}" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
JOINT_NAMES = LEG_NAMES + [f"{leg}_wheel" for leg in ("FR", "FL", "RR", "RL")]


def gravity_from_rpy(roll: float, pitch: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array([sp, -cp * sr, -cp * cr], dtype=np.float32)


def tilt_deg_from_g(g_b: np.ndarray) -> float:
    cos_t = float(np.clip(-g_b[2], -1.0, 1.0))
    return float(math.degrees(math.acos(cos_t)))


def blend_fields_affine(start_fields: np.ndarray, end_fields: np.ndarray, frac: float) -> np.ndarray:
    t = float(np.clip(frac, 0.0, 1.0))
    if t <= 0.0:
        return start_fields.copy()
    if t >= 1.0:
        out = end_fields.copy()
        out[1, 12:] = 0.0
        return out
    w = t ** 3 * (10.0 + t * (6.0 * t - 15.0))
    out = (1.0 - w) * start_fields + w * end_fields
    out[:2, :12] = (
        (1.0 - w) * start_fields[:2, :12] * start_fields[2:4, :12]
        + w * end_fields[:2, :12] * end_fields[2:4, :12]
    ) / out[2:4, :12]
    out[1, 12:] = (1.0 - w) * start_fields[1, 12:]
    return out


def smooth_step(x: float) -> float:
    u = float(np.clip(x, 0.0, 1.0))
    return u * u * u * (10.0 + u * (6.0 * u - 15.0))


def command_profile(profile: str, t_s: float) -> tuple[float, float, float]:
    """Built-in test profiles (m/s, m/s, rad/s) starting after 5.0 s settle."""
    if profile == "zero":
        return 0.0, 0.0, 0.0
    if profile == "fwd10":
        v = 0.10 * smooth_step((t_s - 5.0) / 0.4) * smooth_step((7.5 - t_s) / 0.4)
        return v, 0.0, 0.0
    if profile == "fwd20":
        v = 0.20 * smooth_step((t_s - 5.0) / 0.5) * smooth_step((8.0 - t_s) / 0.5)
        return v, 0.0, 0.0
    if profile == "rev15":
        v = -0.15 * smooth_step((t_s - 5.0) / 0.5) * smooth_step((8.0 - t_s) / 0.5)
        return v, 0.0, 0.0
    if profile == "left35":
        v = 0.35 * smooth_step((t_s - 5.0) / 0.6) * smooth_step((8.5 - t_s) / 0.6)
        return v, 0.0, 0.5 * v
    if profile == "right35":
        v = 0.35 * smooth_step((t_s - 5.0) / 0.6) * smooth_step((8.5 - t_s) / 0.6)
        return v, 0.0, -0.5 * v
    if profile == "pivot_left35":
        w = 0.35 * smooth_step((t_s - 5.0) / 0.5) * smooth_step((8.5 - t_s) / 0.5)
        return 0.0, 0.0, w
    if profile == "pivot_right35":
        w = -0.35 * smooth_step((t_s - 5.0) / 0.5) * smooth_step((8.5 - t_s) / 0.5)
        return 0.0, 0.0, w
    raise ValueError(f"Unknown motion profile: {profile}")


class PivotScheduler:
    """Stationary-gated mode scheduler switching cleanly between rolling (pivot=0) and in-place pivot (pivot=1)."""

    def __init__(self, enabled: bool = True, enter_wz: float = 0.08, exit_wz: float = 0.02, max_lin: float = 0.02):
        self.enabled = bool(enabled)
        self.enter_wz = float(enter_wz)
        self.exit_wz = float(exit_wz)
        self.max_lin = float(max_lin)
        self.in_pivot = False
        self.pivot_steps = 0

    def update_50hz(self, vx: float, vy: float, wz: float, handover_done: bool) -> tuple[float, float, float, bool, int]:
        if not self.enabled or not handover_done:
            self.in_pivot = False
            self.pivot_steps = 0
            return vx, vy, wz, False, 0

        lin = abs(vx) + abs(vy)
        if not self.in_pivot:
            if lin < self.max_lin and abs(wz) >= self.enter_wz:
                self.in_pivot = True
                self.pivot_steps = 0
        else:
            if abs(wz) < self.exit_wz:
                self.in_pivot = False
                self.pivot_steps = 0

        if self.in_pivot:
            step_idx = self.pivot_steps
            self.pivot_steps += 1
            return 0.0, 0.0, wz, True, step_idx
        return vx, vy, wz, False, 0


TELEOP_HELP = """
==================== B2-W v8PRO 500Hz 键盘遥操 ====================
 W / S : +x / -x 前进 / 后退（切换式：再按同键该轴归零）
 Q / E : +wz / -wz 逆时针左转 / 顺时针右转（静止单按自动进入原地转向步态）
 A / D : +y / -y 侧向（默认锁定 0.0 防越界，需显式传 --teleop-vy > 0 启用）
 1 / 2 / 3 : 速度档位 0.50x / 0.75x / 1.00x
 空格  : 三轴平滑归零
 X     : 1.0 s 平滑回原厂站姿并正常退出
 Ctrl+C: 第1次=1.0 s 平滑回站；回站中再按第2次=立即硬断
 说明  : 前 3.0 s 平滑接管期间强制零速（按键仅预设目标）
===================================================================
""".strip("\n")


class TeleopKeyboard:
    """Press-to-toggle interactive keyboard reader (POSIX ssh -t) with auto-repeat debounce."""

    REPEAT_S = 0.9

    def __init__(self, vmax=(0.25, 0.0, 0.35), repeat_s: float = 0.9):
        self.vmax = np.asarray(vmax, dtype=float)
        self.repeat_s = float(repeat_s)
        self.dir = np.zeros(3, dtype=float)
        self.scale = 1.0
        self.quit = False
        self.last_key = time.monotonic()
        self.fd = sys.stdin.fileno() if hasattr(sys.stdin, "isatty") and sys.stdin.isatty() else None
        self.saved = None
        self.lock = threading.Lock()
        self._stop_reader = False
        self._thread = None

    def target(self) -> np.ndarray:
        with self.lock:
            return (self.dir * self.scale * self.vmax).copy()

    def state_tuple(self) -> tuple[tuple[float, float, float], float]:
        with self.lock:
            return (float(self.dir[0]), float(self.dir[1]), float(self.dir[2])), float(self.scale)

    def zero_if_idle(self, now_s: float, idle_zero_s: float) -> bool:
        if idle_zero_s <= 0.0:
            return False
        with self.lock:
            if (now_s - self.last_key) > idle_zero_s and np.any(self.dir != 0.0):
                self.dir[:] = 0.0
                return True
        return False

    def apply_key(self, ch: str, now_s: float | None = None) -> bool:
        c = ch.lower()
        t_now = time.monotonic() if now_s is None else float(now_s)
        with self.lock:
            if c == "w":
                self.dir[0] = 0.0 if self.dir[0] > 0 else 1.0
            elif c == "s":
                self.dir[0] = 0.0 if self.dir[0] < 0 else -1.0
            elif c == "a":
                if self.vmax[1] > 0.0:
                    self.dir[1] = 0.0 if self.dir[1] > 0 else 1.0
            elif c == "d":
                if self.vmax[1] > 0.0:
                    self.dir[1] = 0.0 if self.dir[1] < 0 else -1.0
            elif c == "q":
                self.dir[2] = 0.0 if self.dir[2] > 0 else 1.0
            elif c == "e":
                self.dir[2] = 0.0 if self.dir[2] < 0 else -1.0
            elif c == " ":
                self.dir[:] = 0.0
            elif c == "1":
                self.scale = 0.50
            elif c == "2":
                self.scale = 0.75
            elif c == "3":
                self.scale = 1.00
            elif c == "x":
                self.quit = True
            else:
                return False
            self.last_key = t_now
            return True

    def enter(self) -> bool:
        if termios is None or self.fd is None:
            return False
        self.saved = termios.tcgetattr(self.fd)
        new = termios.tcgetattr(self.fd)
        new[0] &= ~termios.IXON
        new[3] &= ~(termios.ICANON | termios.ECHO)
        new[6][termios.VMIN] = 1
        new[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, new)
        self._stop_reader = False
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        return True

    def leave(self) -> None:
        self._stop_reader = True
        if termios is not None and self.fd is not None and self.saved is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
            except Exception:
                pass
            self.saved = None

    def _read_loop(self) -> None:
        last_ch = None
        last_t = 0.0
        skip = 0
        while not self.quit and not self._stop_reader:
            try:
                r, _, _ = select.select([self.fd], [], [], 0.05)
                if not r:
                    continue
                b = os.read(self.fd, 1)
                if not b:
                    break
                now = time.monotonic()
                if b[0] == 27:
                    skip = 2
                    continue
                if skip:
                    skip -= 1
                    continue
                c = chr(b[0]).lower()
                is_rep = (c == last_ch) and ((now - last_t) < self.repeat_s)
                last_ch, last_t = c, now
                if not is_rep:
                    self.apply_key(chr(b[0]), now_s=now)
                else:
                    with self.lock:
                        self.last_key = now
            except Exception:
                break


class TeleopSlew:
    """Per-cycle slew-rate limiter + safety envelope clip for interactive velocity commands."""

    def __init__(self, accel=(0.50, 0.50, 1.00), dt: float = DT, limits=(0.60, 0.20, 0.60)):
        self.step_lim = np.asarray(accel, dtype=float) * float(dt)
        self.limits = np.asarray(limits, dtype=float)
        self.cmd = np.zeros(3, dtype=float)

    def step(self, target: np.ndarray, active: bool = True, lock_xy: bool = False) -> tuple[float, float, float]:
        tgt = np.clip(np.asarray(target, dtype=float), -self.limits, self.limits) if active else np.zeros(3)
        if lock_xy:
            tgt = np.array([0.0, 0.0, tgt[2]], dtype=float)
        delta = np.clip(tgt - self.cmd, -self.step_lim, self.step_lim)
        self.cmd = np.clip(self.cmd + delta, -self.limits, self.limits)
        return float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2])


def load_standing_snapshot(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    snap_dict = raw.get("standing_snapshot", raw)
    fields = np.array(
        [snap_dict[k] for k in ("motor_pos", "motor_vel", "motor_kp", "motor_kd", "motor_tau")],
        dtype=float,
    )
    checked(fields)
    if np.any(fields[1] != 0.0):
        raise ValueError("Standing snapshot must have zero target velocities")
    offset = snap_dict.get("estimated_offset_nm")
    offset_arr = np.asarray(offset, dtype=float) if offset is not None else None
    return fields, offset_arr


def make_synthetic_state_source(
    standing_fields: np.ndarray,
    fault_at_cycle: int | None = None,
    tilt_at_cycle: int | None = None,
):
    """Deterministic stationary synthetic LowState generator for --mode dry-run."""
    q_meas = np.array(
        [-0.01616, 0.66571, -1.35122, 0.01683, 0.66381, -1.35036,
         0.01429, 0.66284, -1.35650, -0.00913, 0.66525, -1.35447,
         0.0, 0.0, 0.0, 0.0],
        dtype=float,
    )
    dq_meas = np.zeros(16, dtype=float)
    tau_est = standing_fields[2] * (standing_fields[0] - q_meas) + standing_fields[4]
    cycle = {"n": 0}

    def read():
        n = cycle["n"]
        cycle["n"] += 1
        lost = np.zeros(16, dtype=int)
        tick = 100000 + n * 2
        if fault_at_cycle is not None and n >= fault_at_cycle:
            lost[2] = 5
        roll = 0.60 if (tilt_at_cycle is not None and n >= tilt_at_cycle) else 0.0
        return SimpleNamespace(
            host_ns=time.monotonic_ns(),
            tick=tick,
            rpy=(roll, 0.0, 0.0),
            gyro=np.zeros(3, dtype=float),
            accel=np.array([0.0, 0.0, 9.81], dtype=float),
            q=q_meas.copy(),
            dq=dq_meas.copy(),
            tau_est=tau_est.copy(),
            lost=lost,
            power_v=52.0,
            power_a=2.0,
            temp_max=30.0,
        )

    return read


def make_readstate_pipe_source(read_state_bin: Path, duration_s: float):
    """Live read-only rt/lowstate reader via native C++ read-state binary (monotonic_ns clock)."""
    import subprocess

    if not read_state_bin.exists():
        raise FileNotFoundError(f"read-state binary not found: {read_state_bin}")
    secs = 600 if duration_s <= 0 else max(2, min(600, int(math.ceil(duration_s)) + 15))
    proc = subprocess.Popen([str(read_state_bin), str(secs)], stdout=subprocess.PIPE)
    fd = proc.stdout.fileno()
    if not select.select([fd], [], [], 7.0)[0]:
        proc.terminate()
        proc.wait(timeout=3)
        raise RuntimeError("Timed out waiting for first frame from read-state")
    os.set_blocking(fd, False)
    buf = {"raw": b"", "latest": None}

    def parse_line(line: bytes):
        parts = line.decode("ascii").split(",")
        if len(parts) != 99:
            raise ValueError(f"Unexpected read-state field count: {len(parts)}")
        steady_ns = int(parts[1])
        tick = int(parts[2])
        power_v = float(parts[3])
        power_a = float(parts[4])
        rpy = (float(parts[10]), float(parts[11]), float(parts[12]))
        gyro = np.array([float(parts[13]), float(parts[14]), float(parts[15])], dtype=float)
        accel = np.array([float(parts[16]), float(parts[17]), float(parts[18])], dtype=float)
        q = np.empty(16, dtype=float)
        dq = np.empty(16, dtype=float)
        tau_est = np.empty(16, dtype=float)
        lost = np.empty(16, dtype=int)
        temp_max = -999.0
        base = 19
        for i in range(16):
            off = base + 5 * i
            q[i] = float(parts[off])
            dq[i] = float(parts[off + 1])
            tau_est[i] = float(parts[off + 2])
            t_c = float(parts[off + 3])
            if t_c > temp_max:
                temp_max = t_c
            lost[i] = int(parts[off + 4])
        return SimpleNamespace(
            host_ns=steady_ns,
            tick=tick,
            rpy=rpy,
            gyro=gyro,
            accel=accel,
            q=q,
            dq=dq,
            tau_est=tau_est,
            lost=lost,
            power_v=power_v,
            power_a=power_a,
            temp_max=temp_max,
        )

    def read():
        while True:
            try:
                chunk = os.read(fd, 65536)
                if not chunk:
                    if buf["latest"] is None:
                        return None
                    break
                buf["raw"] += chunk
                if b"\n" in buf["raw"]:
                    *lines, rest = buf["raw"].split(b"\n")
                    buf["raw"] = rest
                    if lines:
                        buf["latest"] = parse_line(lines[-1])
            except BlockingIOError:
                break
        st = buf["latest"]
        if st is None:
            return None
        if (time.monotonic_ns() - st.host_ns) > 30_000_000:
            return None
        return st

    def close():
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except Exception:
                proc.kill()

    return read, close


def make_dds_state_source(iface: str, domain_id: int = 0):
    """Live read-only rt/lowstate subscriber via unitree_sdk2py (monotonic_ns clock)."""
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

    ChannelFactoryInitialize(domain_id, iface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init()

    def read():
        msg = sub.Read(timeout=0.05)
        if msg is None:
            return None
        ts = time.monotonic_ns()
        imu = msg.imu_state
        ms = msg.motor_state[:16]
        return SimpleNamespace(
            host_ns=ts,
            tick=int(msg.tick),
            rpy=(float(imu.rpy[0]), float(imu.rpy[1]), float(imu.rpy[2])),
            gyro=np.array([float(imu.gyroscope[i]) for i in range(3)], dtype=float),
            accel=np.array([float(imu.accelerometer[i]) for i in range(3)], dtype=float),
            q=np.array([float(m.q) for m in ms], dtype=float),
            dq=np.array([float(m.dq) for m in ms], dtype=float),
            tau_est=np.array([float(m.tau_est) for m in ms], dtype=float),
            lost=np.array([int(m.lost) for m in ms], dtype=int),
            power_v=float(getattr(msg, "power_v", 0.0)),
            power_a=float(getattr(msg, "power_a", 0.0)),
            temp_max=float(max(float(getattr(m, "temperature", 0.0)) for m in ms)),
        )

    return read, sub.Close


def _discover_trusted_shas(model_path: Path) -> dict[str, str]:
    trusted = dict(KNOWN_MODEL_SHAS)
    for sha_file in (model_path.parent / "SHA256SUMS", ROOT_V8PRO / "SHA256SUMS", DIR / "SHA256SUMS"):
        if sha_file.exists():
            for line in sha_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and len(parts[0]) == 64:
                    trusted[parts[0].lower()] = parts[-1]
    return trusted


def load_policy_session(model_path: Path, delay_ms: float, expected_sha256: str | None = None):
    actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest().lower()
    if expected_sha256:
        if actual_sha != expected_sha256.lower():
            raise RuntimeError(f"ONNX SHA-256 mismatch: got {actual_sha}, expected {expected_sha256.lower()}")
    else:
        trusted = _discover_trusted_shas(model_path)
        if actual_sha not in trusted:
            raise RuntimeError(
                f"Unverified ONNX SHA-256 {actual_sha} for {model_path}; "
                f"register in SHA256SUMS or pass --expected-sha256 <sha>"
            )
    from runtime import Session

    sess = Session(model_path)
    sess.delay_ms = float(delay_ms)
    sess.run(None, {"history": np.zeros((1, 20, 57), dtype=np.float32), "context": np.zeros((1, 95), dtype=np.float32)})
    sess.reset()
    return sess, actual_sha


def run_sender(args, teleop_kb: TeleopKeyboard | None = None) -> dict:
    model_path = Path(args.model)
    sess, model_sha = load_policy_session(model_path, args.delay_ms, getattr(args, "expected_sha256", None))
    is_live_pub = args.mode in ("stand-only", "move", "teleop")
    is_teleop = args.mode == "teleop"
    is_teleop_dry = is_teleop and bool(getattr(args, "teleop_dryrun", False))

    if is_live_pub and not is_teleop_dry:
        if not args.standing_snapshot:
            raise ValueError(f"--mode {args.mode} requires --standing-snapshot <json>")
        standing_fields, snap_offset = load_standing_snapshot(Path(args.standing_snapshot))
    elif args.standing_snapshot:
        standing_fields, snap_offset = load_standing_snapshot(Path(args.standing_snapshot))
    else:
        standing_fields = np.zeros((5, 16), dtype=float)
        standing_fields[0, :12] = np.tile([0.0, 0.67, -1.30], 4)
        standing_fields[2, :12] = 1000.0
        standing_fields[3, :12] = 10.0
        standing_fields[3, 12:] = 10.0
        snap_offset = None

    if args.mode in ("move", "teleop") and not args.allow_motion:
        raise ValueError(f"--mode {args.mode} requires explicit --allow-motion flag")

    close_hooks = []
    pub = None
    ctx = None
    dry_bus = None
    kb = None
    slew = None

    if is_teleop:
        vmax = (float(args.teleop_vx), float(args.teleop_vy), float(args.teleop_wz))
        kb = teleop_kb if teleop_kb is not None else TeleopKeyboard(vmax=vmax)
        slew = TeleopSlew(
            accel=(float(args.teleop_accel_xy), float(args.teleop_accel_xy), float(args.teleop_accel_wz)),
            dt=DT,
            limits=(0.60, 0.20, 0.60),
        )
        if teleop_kb is None:
            print(TELEOP_HELP, flush=True)
            if not kb.enter():
                raise RuntimeError("Interactive TTY required for --mode teleop (connect with `ssh -t`).")
            close_hooks.append(kb.leave)

    effective_duration_s = float(args.duration_s)
    if is_teleop and effective_duration_s <= 0.0 and args.state_backend == "read-state" and not is_teleop_dry:
        effective_duration_s = 580.0

    if args.mode == "dry-run" or is_teleop_dry:
        read_state = make_synthetic_state_source(
            standing_fields,
            fault_at_cycle=args.inject_fault_cycle,
            tilt_at_cycle=getattr(args, "inject_tilt_cycle", None),
        )
        from bus import Bus

        dry_bus = Bus(0.1, wheel_kd=[10.0] * 4)
        close_hooks.append(dry_bus.close)
    elif args.state_backend == "read-state":
        read_state, close_pipe = make_readstate_pipe_source(Path(args.read_state_bin), effective_duration_s)
        close_hooks.append(close_pipe)
    else:
        read_state, close_dds = make_dds_state_source(args.iface, args.domain_id)
        close_hooks.append(close_dds)

    try:
        warmup_tau, warmup_q, warmup_dq = [], [], []
        prev_tick = None
        warm_stalled = 0
        baseline_lost = None
        for _ in range(100):
            st = read_state()
            if st is None:
                raise RuntimeError("No rt/lowstate received during pre-handover warmup")
            if baseline_lost is None:
                baseline_lost = st.lost.copy()
            if args.allow_static_lost:
                if np.any(st.lost != baseline_lost):
                    raise RuntimeError(f"Motor lost changed during warmup: {baseline_lost.tolist()} -> {st.lost.tolist()}")
            elif np.any(st.lost != 0):
                raise RuntimeError(f"Non-zero lost during warmup: {st.lost.tolist()}")
            if prev_tick is not None and st.tick < prev_tick:
                raise RuntimeError(f"Tick regressed during warmup: {prev_tick} -> {st.tick}")
            if prev_tick is not None and st.tick == prev_tick:
                warm_stalled += 1
                if warm_stalled > args.max_same_tick_cycles:
                    raise RuntimeError(f"Tick stalled during warmup at {st.tick}")
            else:
                warm_stalled = 0
            prev_tick = st.tick
            warmup_tau.append(st.tau_est[:12])
            warmup_q.append(st.q[:12])
            warmup_dq.append(st.dq[:12])
            if args.mode != "dry-run" and not is_teleop_dry:
                time.sleep(DT)

        med_q = np.median(warmup_q, axis=0)
        med_dq = np.median(warmup_dq, axis=0)
        med_tau = np.median(warmup_tau, axis=0)
        snap_q_gap = float(np.max(np.abs(standing_fields[0, :12] - med_q)))
        snap_tau_pred = (
            standing_fields[2, :12] * (standing_fields[0, :12] - med_q)
            + standing_fields[3, :12] * (standing_fields[1, :12] - med_dq)
            + standing_fields[4, :12]
        )
        snap_tau_gap = float(np.max(np.abs(snap_tau_pred - med_tau)))
        use_zmq_pub = is_live_pub and not is_teleop_dry
        if use_zmq_pub:
            if snap_q_gap > args.max_init_q_gap_rad:
                raise RuntimeError(
                    f"REFUSED TAKEOVER: live leg pose differs from standing snapshot by {snap_q_gap:.4f} rad "
                    f"(limit {args.max_init_q_gap_rad:.3f} rad) - is the robot actually standing?"
                )
            if snap_tau_gap > args.max_init_tau_gap_nm:
                raise RuntimeError(
                    f"REFUSED TAKEOVER: snapshot PD torque differs from live tau_est by {snap_tau_gap:.2f} N.m "
                    f"(limit {args.max_init_tau_gap_nm:.1f} N.m)"
                )
            if zmq is None:
                raise RuntimeError("pyzmq is required for live ZMQ publishing modes")
            ctx = zmq.Context()
            pub = ctx.socket(zmq.XPUB)
            pub.setsockopt(zmq.LINGER, 0)
            pub.bind(args.endpoint)
            close_hooks.append(lambda: pub.close(linger=0))
            close_hooks.append(lambda: ctx.destroy(linger=0))
            deadline = time.monotonic() + args.handshake_timeout_s
            subscribed = False
            while time.monotonic() < deadline:
                rem_ms = max(1, int((deadline - time.monotonic()) * 1000))
                if pub.poll(rem_ms):
                    if pub.recv() == b"\x01motor_cmd":
                        subscribed = True
                        break
            if not subscribed:
                raise RuntimeError(f"Timed out waiting for motor_cmd subscriber on {args.endpoint}")
    except Exception:
        for fn in close_hooks:
            try:
                fn()
            except Exception:
                pass
        raise

    offset_nm = np.zeros(12) if args.no_offset else (
        snap_offset if snap_offset is not None else estimate_offset(warmup_tau, window=100)
    )
    bridge = Transfer(
        standing_fields,
        offset_nm,
        steps=HANDOVER_STEPS,
        wheel_ramp_steps=WHEEL_RAMP_STEPS if args.wheel_ramp else 0,
        wheel_ramp_down_steps=WHEEL_RAMP_DOWN_STEPS if args.wheel_ramp else 0,
    )
    piv_sched = PivotScheduler(enabled=(getattr(args, "pivot_mode", "auto") == "auto"))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "trace.csv.gz"
    imu_path = out_dir / "imu.csv.gz"

    if not (ad.MIN_WHEEL_KD <= args.wheel_kd <= ad.MAX_WHEEL_KD):
        raise ValueError(f"--wheel-kd {args.wheel_kd} outside [{ad.MIN_WHEEL_KD}, {ad.MAX_WHEEL_KD}]")

    total_cycles = int(round(effective_duration_s * HZ)) if effective_duration_s > 0.0 else 0
    hist = np.zeros((1, 20, 57), dtype=np.float32)
    ctx_vec = np.zeros((1, 95), dtype=np.float32)
    histprev = np.zeros(16, dtype=np.float32)
    prev_fields = standing_fields.copy()
    pol_fields = None
    phase_acc = 0.0
    in_pivot = False

    ort_ms, loop_ms = [], []
    overruns = 0
    clipped_frames = 0
    pivot_frames = 0
    max_tilt_seen = 0.0
    power_v_min = None
    max_motor_temp_c = None
    fault_reason = None
    teleop_exit_reason = None
    safe_return_done = False
    stalled_cycles = 0
    last_state_ns = time.monotonic_ns()
    t_start = time.perf_counter()
    last_key_state = None
    last_status_t = 0.0
    if is_teleop:
        with kb.lock:
            kb.last_key = time.monotonic()

    trace_buf = []
    imu_buf = []
    gc.collect()
    gc.disable()

    def run_safe_return(start_cyc: int, from_fields: np.ndarray) -> bool:
        """Smoothly blend back to symmetric standing_fields over 1.0 s while monitoring live tilt safety."""
        nonlocal prev_fields, overruns, max_tilt_seen, fault_reason
        if args.no_safe_return:
            return False
        cur_prev = from_fields.copy()
        for r_i in range(1, RETURN_STEPS + 1):
            t_r = time.perf_counter()
            st_r = read_state()
            if st_r is not None:
                if not (np.isfinite(st_r.rpy).all() and np.isfinite(st_r.q).all()):
                    fault_reason = "nonfinite_sensor_during_return"
                    return False
                g_r = gravity_from_rpy(st_r.rpy[0], st_r.rpy[1])
                tilt_r = tilt_deg_from_g(g_r)
                if tilt_r > max_tilt_seen:
                    max_tilt_seen = tilt_r
                if tilt_r > args.max_tilt_deg:
                    fault_reason = f"excessive_tilt_during_return: {tilt_r:.2f} deg > {args.max_tilt_deg:.2f} deg"
                    return False
            out_f = blend_fields_affine(from_fields, standing_fields, r_i / float(RETURN_STEPS))
            wire_r = ad.encode_fields(out_f, prev_fields=cur_prev)
            cur_prev = out_f.copy()
            prev_fields = out_f.copy()
            if dry_bus is not None:
                dec = dry_bus.tick((start_cyc + r_i) * DT, wire_r)
                np.testing.assert_allclose(dec, out_f, atol=1e-4)
            elif pub is not None:
                pub.send(wire_r)
            if args.realtime:
                target_t = t_start + (start_cyc + r_i) * DT
                rem = target_t - time.perf_counter()
                if rem > 0.0004:
                    time.sleep(rem - 0.0002)
                while time.perf_counter() < target_t:
                    pass
            if (time.perf_counter() - t_r) * 1000.0 > DT * 1000.0:
                overruns += 1
        return True

    last_cyc = 0
    prev_sigterm = None
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _on_sigterm(_signum, _frame):
            raise KeyboardInterrupt("SIGTERM")
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    cycle_iter = range(total_cycles) if total_cycles > 0 else itertools.count()
    try:
        if is_teleop and teleop_kb is None:
            print(
                f"[teleop] handover 3.0s -> ready (vmax=({args.teleop_vx:.2f}, {args.teleop_vy:.2f}, {args.teleop_wz:.2f}), "
                f"wheel_kd={args.wheel_kd:.1f}, pivot={args.pivot_mode}, limit={effective_duration_s:.0f}s)",
                flush=True,
            )
        for cyc in cycle_iter:
            last_cyc = cyc
            t_cyc = time.perf_counter()
            now_s = cyc * DT
            if is_teleop and kb.quit:
                teleop_exit_reason = "operator_x_stop"
                if teleop_kb is None:
                    print("\n[teleop] X pressed -> 1.0 s smooth return to standing ...", flush=True)
                safe_return_done = run_safe_return(cyc, prev_fields)
                break
            st = read_state()

            if st is None:
                age_ms = (time.monotonic_ns() - last_state_ns) / 1e6
                fault_reason = f"missing_lowstate (age={age_ms:.2f} ms)"
                break
            last_state_ns = st.host_ns
            pv = getattr(st, "power_v", None)
            if pv is not None and pv > 0.0:
                power_v_min = pv if power_v_min is None else min(power_v_min, pv)
            tm = getattr(st, "temp_max", None)
            if tm is not None and tm > -100.0:
                max_motor_temp_c = tm if max_motor_temp_c is None else max(max_motor_temp_c, tm)
            if args.allow_static_lost:
                if np.any(st.lost != baseline_lost):
                    fault_reason = f"motor_lost_changed: {baseline_lost.tolist()} -> {st.lost.tolist()}"
                    break
            elif np.any(st.lost != 0):
                fault_reason = f"motor_lost_nonzero: {st.lost.tolist()}"
                break
            if prev_tick is not None and st.tick < prev_tick:
                fault_reason = f"tick_regressed: {prev_tick} -> {st.tick}"
                break
            if prev_tick is not None and st.tick == prev_tick:
                stalled_cycles += 1
                if stalled_cycles > args.max_same_tick_cycles:
                    fault_reason = f"tick_stalled ({stalled_cycles} cycles at tick={st.tick})"
                    break
            else:
                stalled_cycles = 0
            prev_tick = st.tick
            if not (np.isfinite(st.q).all() and np.isfinite(st.dq).all() and np.isfinite(st.gyro).all() and np.isfinite(st.accel).all()):
                fault_reason = "nonfinite_sensor_reading"
                break
            g_b = gravity_from_rpy(st.rpy[0], st.rpy[1])
            tilt_deg = tilt_deg_from_g(g_b)
            if tilt_deg > max_tilt_seen:
                max_tilt_seen = tilt_deg
            if tilt_deg > args.max_tilt_deg:
                fault_reason = f"excessive_tilt: {tilt_deg:.2f} deg > {args.max_tilt_deg:.2f} deg"
                break

            if args.mode == "move":
                vx, vy, wz = command_profile(args.profile, now_s)
                vx = float(np.clip(vx, -0.50, 0.50))
                vy = float(np.clip(vy, -0.10, 0.10))
                wz = float(np.clip(wz, -0.55, 0.55))
            elif is_teleop:
                mono_now = time.monotonic()
                if kb.zero_if_idle(mono_now, args.teleop_idle_zero) and teleop_kb is None:
                    print("[teleop] idle timeout -> zero command", flush=True)
                ks = kb.state_tuple()
                tgt = kb.target()
                if ks != last_key_state:
                    last_key_state = ks
                    if teleop_kb is None:
                        print(f"  [keys] target=({tgt[0]:+.2f},{tgt[1]:+.2f},{tgt[2]:+.2f}) gear={ks[1]:.2f}", flush=True)
                vx, vy, wz = slew.step(tgt, active=(cyc >= HANDOVER_STEPS), lock_xy=piv_sched.in_pivot)
            else:
                vx, vy, wz = 0.0, 0.0, 0.0

            model_frame = cyc // SUBSTEPS
            if cyc % SUBSTEPS == 0:
                vx_eff, vy_eff, wz_eff, in_pivot, piv_step = piv_sched.update_50hz(
                    vx, vy, wz, handover_done=(cyc >= HANDOVER_STEPS)
                )
                vx, vy, wz = vx_eff, vy_eff, wz_eff
                if in_pivot:
                    pivot_frames += 1

                prop = ad.proprioception(st.q, st.dq, st.lost, allow_static_lost=args.allow_static_lost)
                x = np.concatenate(
                    [prop, st.gyro, g_b, st.accel, histprev, [vx, vy, wz, TARGET_HEIGHT]]
                ).astype(np.float32)
                if model_frame == 0:
                    hist[:] = x
                hist[0, :-1] = hist[0, 1:]
                hist[0, -1] = x

                ctx_vec[0, 2] = 1.0 if in_pivot else 0.0
                ctx_vec[0, 3] = 0.0
                if in_pivot:
                    ph = piv_step * 0.02 * 2.0 * math.pi * PIVOT_HZ
                    ctx_vec[0, :2] = [math.sin(ph), math.cos(ph)]
                elif args.phase_mode == "turn-gate":
                    g = float(np.clip(abs(wz) / 0.08, 0.0, 1.0))
                    if g > 0.0:
                        phase_acc += 0.02 * 2.0 * math.pi * ROLL_HZ
                    ctx_vec[0, :2] = [g * math.sin(phase_acc), g * math.cos(phase_acc)]
                else:
                    ph = model_frame * 0.02 * 2.0 * math.pi * ROLL_HZ
                    ctx_vec[0, :2] = [math.sin(ph), math.cos(ph)]

                t0 = time.perf_counter_ns()
                y = sess.run(None, {"history": hist, "context": ctx_vec})[0][0]
                ort_ms.append((time.perf_counter_ns() - t0) / 1e6)
                if float(np.max(np.abs(y))) >= 2.999:
                    clipped_frames += 1
                histprev = y.astype(np.float32)
                pol_fields = ad.action_to_fields(y, wheel_kd=float(args.wheel_kd))

            idle = is_stationary(vx, vy, wz)
            fields = bridge.step(pol_fields, idle)
            wire = ad.encode_fields(fields, prev_fields=prev_fields)
            prev_fields = fields.copy()

            if dry_bus is not None:
                decoded = dry_bus.tick(now_s, wire)
                np.testing.assert_allclose(decoded, fields, atol=1e-4)
            elif pub is not None:
                pub.send(wire)

            if not args.no_trace:
                trace_buf.append((cyc, model_frame, st.tick, fields.copy(), st.q.copy(), st.dq.copy(), st.tau_est.copy(), st.lost.copy()))
                imu_buf.append((
                    cyc, model_frame, st.tick,
                    st.rpy[0], st.rpy[1], st.rpy[2],
                    float(st.gyro[0]), float(st.gyro[1]), float(st.gyro[2]),
                    float(st.accel[0]), float(st.accel[1]), float(st.accel[2]),
                    vx, vy, wz, tilt_deg, int(in_pivot),
                ))

            if is_teleop and teleop_kb is None:
                now_m = time.monotonic()
                if now_m - last_status_t >= 1.0:
                    last_status_t = now_m
                    phase_tag = "HANDOVER" if cyc < HANDOVER_STEPS else ("PIVOT" if in_pivot else "LIVE")
                    print(
                        f"[{now_s:5.1f}s {phase_tag}] cmd=({vx:+.2f},{vy:+.2f},{wz:+.2f}) "
                        f"tilt={tilt_deg:4.1f}deg kd_w={args.wheel_kd:.1f}",
                        flush=True,
                    )

            dt_ms = (time.perf_counter() - t_cyc) * 1000.0
            loop_ms.append(dt_ms)
            if dt_ms > DT * 1000.0:
                overruns += 1
            if args.realtime:
                target_t = t_start + (cyc + 1) * DT
                rem = target_t - time.perf_counter()
                if rem > 0.0004:
                    time.sleep(rem - 0.0002)
                while time.perf_counter() < target_t:
                    pass
        else:
            if is_teleop:
                teleop_exit_reason = "duration_complete"
            safe_return_done = run_safe_return(total_cycles, prev_fields)
    except KeyboardInterrupt:
        fault_reason = "operator_keyboard_interrupt"
        if is_teleop:
            teleop_exit_reason = "operator_keyboard_interrupt"
        try:
            safe_return_done = run_safe_return(last_cyc + 1, prev_fields)
        except BaseException:
            fault_reason = "operator_hard_abort"
            if is_teleop:
                teleop_exit_reason = "operator_hard_abort"
    except Exception as exc:
        fault_reason = f"exception: {exc}"
        if max_tilt_seen < args.max_tilt_deg:
            try:
                safe_return_done = run_safe_return(last_cyc + 1, prev_fields)
            except BaseException:
                pass
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        gc.enable()
        for fn in close_hooks:
            try:
                fn()
            except Exception:
                pass
        if not args.no_trace and trace_buf:
            with gzip.open(trace_path, "wt", encoding="utf-8", newline="") as gz:
                wr = csv.writer(gz)
                wr.writerow(
                    ["cycle", "model_frame", "tick", "id", "joint", "q", "dq", "kp", "kd", "tau",
                     "q_meas", "dq_meas", "tau_est", "lost"]
                )
                for cyc, mf, tk, fld, qm, dqm, te, lst in trace_buf:
                    for i in range(16):
                        wr.writerow([
                            cyc, mf, tk, i, JOINT_NAMES[i],
                            f"{fld[0, i]:.6f}", f"{fld[1, i]:.6f}",
                            f"{fld[2, i]:.3f}", f"{fld[3, i]:.3f}", f"{fld[4, i]:.4f}",
                            f"{qm[i]:.6f}", f"{dqm[i]:.6f}", f"{te[i]:.4f}", int(lst[i]),
                        ])
        if not args.no_trace and imu_buf:
            with gzip.open(imu_path, "wt", encoding="utf-8", newline="") as gz:
                wr = csv.writer(gz)
                wr.writerow(
                    ["cycle", "model_frame", "tick", "roll", "pitch", "yaw",
                     "gx", "gy", "gz", "ax", "ay", "az", "vx_cmd", "vy_cmd", "wz_cmd", "tilt_deg", "pivot_active"]
                )
                for row in imu_buf:
                    wr.writerow([
                        row[0], row[1], row[2],
                        *(f"{v:.6f}" for v in row[3:16]),
                        row[16],
                    ])

    meta = {
        "version": "v8PRO",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": args.mode,
        "profile": args.profile if args.mode == "move" else ("teleop" if is_teleop else "zero"),
        "hz": HZ,
        "handover_steps": HANDOVER_STEPS,
        "return_steps": RETURN_STEPS,
        "wheel_ramp_steps": WHEEL_RAMP_STEPS if args.wheel_ramp else 0,
        "wheel_ramp_down_steps": WHEEL_RAMP_DOWN_STEPS if args.wheel_ramp else 0,
        "wheel_kd": float(args.wheel_kd),
        "phase_mode": args.phase_mode,
        "pivot_mode": getattr(args, "pivot_mode", "auto"),
        "pivot_frames": pivot_frames,
        "teleop_vmax": [float(args.teleop_vx), float(args.teleop_vy), float(args.teleop_wz)] if is_teleop else None,
        "teleop_exit_reason": teleop_exit_reason,
        "model_path": str(model_path),
        "model_sha256": model_sha,
        "delay_ms": float(args.delay_ms),
        "real_command_captured": bool(args.standing_snapshot),
        "standing_snapshot_path": str(args.standing_snapshot) if args.standing_snapshot else None,
        "init_snapshot_q_gap_rad": round(snap_q_gap, 5),
        "init_snapshot_tau_gap_nm": round(snap_tau_gap, 3),
        "offset_nm": np.round(offset_nm, 4).tolist(),
        "allow_static_lost": bool(args.allow_static_lost),
        "baseline_lost": baseline_lost.tolist() if baseline_lost is not None else None,
        "cycles_completed": len(loop_ms),
        "cycles_planned": total_cycles,
        "model_frames": len(ort_ms),
        "clipped_frames": clipped_frames,
        "overruns_gt_2ms": overruns,
        "max_tilt_deg_seen": round(max_tilt_seen, 3),
        "power_v_min": round(power_v_min, 3) if power_v_min is not None else None,
        "max_motor_temp_c": round(max_motor_temp_c, 1) if max_motor_temp_c is not None else None,
        "safe_return_completed": safe_return_done,
        "ort_ms_p50_p99_max": [round(float(x), 4) for x in np.percentile(ort_ms, [50, 99, 100])] if ort_ms else [],
        "loop_ms_p50_p99_max": [round(float(x), 4) for x in np.percentile(loop_ms, [50, 99, 100])] if loop_ms else [],
        "fault_latched": fault_reason is not None,
        "fault_reason": fault_reason,
        "trace_path": str(trace_path),
        "imu_path": str(imu_path),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return meta


def main():
    ap = argparse.ArgumentParser(description="500 Hz v8PRO handover & sender for Unitree B2-W (unmodified onboard motor.py).")
    ap.add_argument("--mode", choices=["dry-run", "shadow", "stand-only", "move", "teleop"], default="dry-run")
    default_model = DIR / "v8pro.onnx" if (DIR / "v8pro.onnx").exists() else ROOT_V8PRO / "v8pro.onnx"
    ap.add_argument("--model", default=str(default_model))
    ap.add_argument("--expected-sha256", default=None, help="Explicit expected SHA-256 of ONNX policy")
    ap.add_argument("--standing-snapshot", default=None, help="Verified JSON from check_captured_stand.py")
    ap.add_argument("--iface", default="enp10s0")
    ap.add_argument("--domain-id", type=int, default=0)
    ap.add_argument("--state-backend", choices=["read-state", "dds"], default="read-state")
    ap.add_argument("--read-state-bin", default="/home/yuhan/b2w-rc6/read-state")
    ap.add_argument("--max-same-tick-cycles", type=int, default=5)
    ap.add_argument("--endpoint", default="tcp://192.168.123.222:5555")
    ap.add_argument("--handshake-timeout-s", type=float, default=10.0)
    ap.add_argument("--duration-s", type=float, default=None)
    ap.add_argument("--delay-ms", type=float, default=8.0, help="Calibrated loop delay in ms (measured 8.0 ms on real B2-W)")
    ap.add_argument(
        "--profile",
        choices=["zero", "fwd10", "fwd20", "rev15", "left35", "right35", "pivot_left35", "pivot_right35"],
        default="zero",
    )
    ap.add_argument("--allow-motion", action="store_true")
    ap.add_argument("--teleop-vx", type=float, default=0.25, help="Teleop 1.0x max |vx| m/s (default 0.25)")
    ap.add_argument("--teleop-vy", type=float, default=0.00, help="Teleop 1.0x max |vy| m/s (default 0.00 locked for non-steered rollers)")
    ap.add_argument("--teleop-wz", type=float, default=0.35, help="Teleop 1.0x max |wz| rad/s (default 0.35)")
    ap.add_argument("--teleop-accel-xy", type=float, default=0.50)
    ap.add_argument("--teleop-accel-wz", type=float, default=1.00)
    ap.add_argument("--teleop-idle-zero", type=float, default=30.0)
    ap.add_argument("--teleop-dryrun", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--wheel-ramp", action="store_true", help="Enable smooth bidirectional wheel fade-in (0.3s) & fade-out (0.15s)")
    ap.add_argument("--wheel-kd", type=float, default=10.0, help="Wheel velocity Kd (default 10.0 matching factory stand Kd=10.0)")
    ap.add_argument("--phase-mode", choices=["run", "turn-gate"], default="run")
    ap.add_argument("--pivot-mode", choices=["auto", "off"], default="auto", help="Stationary-gated in-place pivot gait scheduler")
    ap.add_argument("--no-safe-return", action="store_true")
    ap.add_argument("--no-offset", action="store_true")
    ap.add_argument("--allow-static-lost", action="store_true")
    ap.add_argument("--max-init-q-gap-rad", type=float, default=0.15)
    ap.add_argument("--max-init-tau-gap-nm", type=float, default=8.0)
    ap.add_argument("--max-tilt-deg", type=float, default=25.0)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--inject-fault-cycle", type=int, default=None)
    ap.add_argument("--inject-tilt-cycle", type=int, default=None)
    ap.add_argument("--out", default=str(DIR / "dryrun_out"))
    args = ap.parse_args()
    if args.duration_s is None:
        args.duration_s = 0.0 if args.mode == "teleop" else 6.0
    if args.mode != "dry-run" and not (args.mode == "teleop" and args.teleop_dryrun):
        args.realtime = True
    meta = run_sender(args)
    if meta["fault_latched"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
