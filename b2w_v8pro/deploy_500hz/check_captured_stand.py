"""Analyze synchronized observe_sync captures (rt/lowcmd + rt/lowstate) and export a verified standing snapshot.

Usage:
  python check_captured_stand.py --prefix sync_capture [--out standing_snapshot.json]
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from transfer import Transfer, checked, estimate_offset

LEG_NAMES = [f"{leg}_{j}" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
WHEEL_NAMES = [f"{leg}_wheel" for leg in ("FR", "FL", "RR", "RL")]
JOINT_NAMES = LEG_NAMES + WHEEL_NAMES


def load_lowstate(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        raise ValueError(f"Empty lowstate file: {path}")
    ts = np.array([int(r["host_ns"]) for r in rows], dtype=np.int64)
    ticks = np.array([int(r["tick"]) for r in rows], dtype=np.int64)
    rpy = np.array([[float(r[k]) for k in ("roll", "pitch", "yaw")] for r in rows], dtype=float)
    gyro = np.array([[float(r[k]) for k in ("gx", "gy", "gz")] for r in rows], dtype=float)
    accel = np.array([[float(r[k]) for k in ("ax", "ay", "az")] for r in rows], dtype=float)
    q = np.array([[float(r[f"m{i}_q"]) for i in range(16)] for r in rows], dtype=float)
    dq = np.array([[float(r[f"m{i}_dq"]) for i in range(16)] for r in rows], dtype=float)
    tau = np.array([[float(r[f"m{i}_tau_est"]) for i in range(16)] for r in rows], dtype=float)
    lost = np.array([[int(r[f"m{i}_lost"]) for i in range(16)] for r in rows], dtype=np.int64)
    return dict(ts=ts, ticks=ticks, rpy=rpy, gyro=gyro, accel=accel, q=q, dq=dq, tau_est=tau, lost=lost)


def load_lowcmd(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        return None
    ts = np.array([int(r["host_ns"]) for r in rows], dtype=np.int64)
    modes = np.array([[int(r[f"m{i}_mode"]) for i in range(16)] for r in rows], dtype=np.int64)
    fields = np.zeros((len(rows), 5, 16), dtype=float)
    for fi, k in enumerate(("q", "dq", "kp", "kd", "tau")):
        fields[:, fi, :] = [[float(r[f"m{i}_{k}"]) for i in range(16)] for r in rows]
    return dict(ts=ts, modes=modes, fields=fields)


def pd_torque(cmd_5x16, q, dq):
    pos, vel, kp, kd, ff = cmd_5x16
    return kp * (pos - q) + kd * (vel - dq) + ff


def analyze(cmd_path: Path, state_path: Path, out_path: Path | None):
    st = load_lowstate(state_path)
    cmd = load_lowcmd(cmd_path) if cmd_path.exists() else None

    dur_s = max(1e-6, (st["ts"][-1] - st["ts"][0]) / 1e9)
    st_hz = (len(st["ts"]) - 1) / dur_s if len(st["ts"]) > 1 else 0.0
    dt_tick = np.diff(st["ticks"])
    tick_nonpos = int(np.sum(dt_tick <= 0))
    tick_step_median = float(np.median(dt_tick)) if len(dt_tick) else 0.0
    lost_max = st["lost"].max(axis=0).tolist()
    leg_span = float(np.ptp(st["q"][:, :12], axis=0).max())
    max_dq_leg = float(np.abs(st["dq"][:, :12]).max())
    max_dq_wheel = float(np.abs(st["dq"][:, 12:]).max())

    report = {
        "real_command_captured": bool(cmd is not None),
        "lowstate": {
            "frames": int(len(st["ts"])),
            "duration_s": round(dur_s, 4),
            "rate_hz": round(st_hz, 2),
            "tick_step_median": tick_step_median,
            "tick_nonpositive_count": tick_nonpos,
            "lost_max": lost_max,
            "lost_all_zero": all(v == 0 for v in lost_max),
            "leg_q_mean": np.round(st["q"][:, :12].mean(axis=0), 6).tolist(),
            "leg_q_max_span_rad": round(leg_span, 6),
            "max_abs_leg_dq_rad_s": round(max_dq_leg, 6),
            "max_abs_wheel_dq_rad_s": round(max_dq_wheel, 6),
            "leg_tau_est_median": np.round(np.median(st["tau_est"][:, :12], axis=0), 4).tolist(),
            "mean_rpy_deg": np.round(np.degrees(st["rpy"].mean(axis=0)), 3).tolist(),
        },
        "ready_for_handover": False,
        "blockers": [],
    }

    if not report["lowstate"]["lost_all_zero"]:
        report["blockers"].append(f"Non-zero motor lost flags detected: {lost_max}")
    if tick_nonpos > 0:
        report["blockers"].append(f"Non-increasing tick count: {tick_nonpos}")
    if leg_span > 0.02:
        report["blockers"].append(f"Robot not stationary during capture (leg span {leg_span:.4f} rad > 0.02)")

    if cmd is None:
        report["blockers"].append("No rt/lowcmd captured; cannot build verified standing snapshot.")
        print(json.dumps(report, indent=2))
        if out_path:
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    cmd_dur_s = max(1e-6, (cmd["ts"][-1] - cmd["ts"][0]) / 1e9)
    cmd_hz = (len(cmd["ts"]) - 1) / cmd_dur_s if len(cmd["ts"]) > 1 else 0.0
    cmd_span = np.ptp(cmd["fields"], axis=0)  # (5, 16)
    modes_unique = sorted({int(x) for x in np.unique(cmd["modes"])})
    snap = np.median(cmd["fields"][-min(100, len(cmd["fields"])):], axis=0)

    # Pair each lowstate frame to nearest preceding lowcmd frame by host_ns
    idx = np.searchsorted(cmd["ts"], st["ts"], side="right") - 1
    valid = idx >= 0
    if np.any(valid):
        paired_cmd = cmd["fields"][idx[valid]]
        paired_q = st["q"][valid]
        paired_dq = st["dq"][valid]
        paired_tau_est = st["tau_est"][valid]
        pred_tau = np.array([pd_torque(c, q, dq) for c, q, dq in zip(paired_cmd, paired_q, paired_dq)])
        leg_err = np.abs(pred_tau[:, :12] - paired_tau_est[:, :12])
        max_fit_err = float(leg_err.max())
        per_joint_err = np.round(leg_err.max(axis=0), 4).tolist()
        age_ms = (st["ts"][valid] - cmd["ts"][idx[valid]]) / 1e6
        cmd_age_p99_ms = float(np.percentile(age_ms, 99))
    else:
        max_fit_err = float("nan")
        per_joint_err = []
        cmd_age_p99_ms = float("nan")

    # Validate snapshot against Transfer contract
    try:
        checked(snap)
        if np.any(snap[1] != 0.0):
            raise ValueError("Captured standing target has non-zero velocity dq")
        offset_nm = (
            estimate_offset(st["tau_est"][:, :12], window=min(100, len(st["tau_est"])))
            if len(st["tau_est"]) >= 100
            else None
        )
        # Verify Transfer first frame equals snapshot exactly
        tr = Transfer(snap, np.zeros(12) if offset_nm is None else offset_nm, steps=1500)
        dummy_rc6 = np.zeros((5, 16))
        dummy_rc6[0, :12] = np.tile([0.0, 0.88, -1.66], 4)
        dummy_rc6[2, :12] = np.tile([180.0, 115.0, 115.0], 4)
        dummy_rc6[3, :12] = np.tile([4.5, 3.0, 3.0], 4)
        dummy_rc6[3, 12:] = 1.0
        first_out = tr.step(dummy_rc6, True)
        np.testing.assert_array_equal(first_out, snap)
        transfer_ok = True
    except Exception as exc:
        transfer_ok = False
        offset_nm = None
        report["blockers"].append(f"Snapshot failed Transfer validation: {exc}")

    if modes_unique != [1]:
        report["blockers"].append(f"Unexpected motor modes in rt/lowcmd (expected [1]): {modes_unique}")
    if float(cmd_span.max()) > 1e-4:
        report["blockers"].append(f"rt/lowcmd was not constant during standing capture (max span {float(cmd_span.max()):.5g})")
    if np.isfinite(max_fit_err) and max_fit_err > 5.0:
        report["blockers"].append(f"Large PD vs tau_est mismatch ({max_fit_err:.2f} N.m > 5.0 N.m); verify signs/order/calib")

    report["lowcmd"] = {
        "frames": int(len(cmd["ts"])),
        "duration_s": round(cmd_dur_s, 4),
        "rate_hz": round(cmd_hz, 2),
        "modes_seen": modes_unique,
        "max_field_span": np.round(cmd_span.max(axis=1), 6).tolist(),
        "cmd_age_p99_ms": round(cmd_age_p99_ms, 3) if np.isfinite(cmd_age_p99_ms) else None,
        "max_abs_pd_vs_tau_est_nm": round(max_fit_err, 4) if np.isfinite(max_fit_err) else None,
        "per_leg_max_abs_err_nm": per_joint_err,
    }
    report["standing_snapshot"] = {
        "order": "SDK (FR, FL, RR, RL legs 0..11, wheels 12..15)",
        "motor_pos": np.round(snap[0], 6).tolist(),
        "motor_vel": np.round(snap[1], 6).tolist(),
        "motor_kp": np.round(snap[2], 6).tolist(),
        "motor_kd": np.round(snap[3], 6).tolist(),
        "motor_tau": np.round(snap[4], 6).tolist(),
        "estimated_offset_nm": np.round(offset_nm, 4).tolist() if offset_nm is not None else None,
    }
    report["transfer_validated"] = transfer_ok
    report["ready_for_handover"] = len(report["blockers"]) == 0

    print(json.dumps(report, indent=2))
    if out_path:
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description="Verify synchronized B2-W lowcmd/lowstate capture and export standing snapshot.")
    ap.add_argument("--prefix", type=str, required=True, help="Prefix passed to observe_sync (reads <prefix>_lowcmd.csv & _lowstate.csv)")
    ap.add_argument("--out", type=str, default=None, help="Output JSON snapshot/report path (default: <prefix>_standing_snapshot.json)")
    args = ap.parse_args()
    p = Path(args.prefix)
    cmd_path = Path(str(p) + "_lowcmd.csv")
    state_path = Path(str(p) + "_lowstate.csv")
    out_path = Path(args.out) if args.out else Path(str(p) + "_standing_snapshot.json")
    analyze(cmd_path, state_path, out_path)


if __name__ == "__main__":
    main()
