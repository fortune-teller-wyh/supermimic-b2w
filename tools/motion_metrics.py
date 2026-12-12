# SPDX-License-Identifier: MIT
"""Shared 50 Hz evaluation metrics. Wheel order is FL, FR, RL, RR."""

import numpy as np

if __package__:
    from .pivot_control import PIVOTS
else:
    from pivot_control import PIVOTS


def wheel_alignment(body_x):
    """Fore-aft mismatch in the body frame. Use absolute errors so opposite signs cannot cancel."""
    x = np.asarray(body_x)
    delta = np.abs(x[:, 0::2] - x[:, 1::2])
    return {name: {"mean_abs_m": float(dx.mean()), "max_abs_m": float(dx.max()),
                   "within_2cm_frac": float(np.mean(dx <= 0.02))}
            for name, dx in zip(("front", "rear"), delta.T)}


def motion_metrics(name, dt, poses, wz_cmd, az, wheelbases, wheel_xyz, clearance_cm, joint_margin, contacts):
    """Poses include the reset pose. All other measurements are post-step."""
    poses = np.asarray(poses)
    wheels = np.asarray(wheel_xyz)
    wb = np.asarray(wheelbases)
    margins = np.asarray(joint_margin)
    start = min(round(0.5 / dt), len(az))
    result = {
        "startup_az_peak": float(np.max(np.abs(az[:start]))),
        "steady_az_peak": float(np.max(np.abs(az[start:]))) if len(az) > start else None,
    }
    for i, side in enumerate(("left", "right")):
        j = int(wb[:, i].argmin())
        result[side] = {
            "below_054_s": float(np.count_nonzero(wb[:, i] < 0.54) * dt),
            "min_wheelbase_m": float(wb[j, i]),
            "base_x_at_min_m": float(poses[j + 1, 0]),
            "time_at_min_s": (j + 1) * dt,
            "joint_margin_at_min_rad": float(margins[j, i]),
        }
    # Last plateau center + half top width + bevel. Require the full tire past the edge.
    edge = {"low_threshold": 6.76, "high_threshold": 5.175}.get(name)
    if edge is not None:
        result["final_wheel_x_m"] = wheels[-1, :, 0].tolist()
        result["all_wheels_past_last_edge"] = bool(np.all(wheels[-1, :, 0] - 0.1129 > edge))
    if name in PIVOTS:
        yaw = np.unwrap(poses[:, 2])
        actual = float(np.degrees(yaw[-1] - yaw[0]))
        target = float(np.degrees(np.sum(wz_cmd, dtype=np.float64) * dt))
        result.update(
            heading_deg=actual,
            command_deg=target,
            heading_error_deg=abs(target - actual),
            max_drift_m=float(np.linalg.norm(poses[:, :2] - poses[0, :2], axis=1).max()),
        )
        # A zero final error alone can hide a missed out-and-back maneuver.
        rates = np.asarray(wz_cmd[:len(az)])
        moving = np.flatnonzero(np.abs(rates) > 1e-6)
        if moving.size and moving[-1] + 1 < len(rates):
            tail = yaw[max(moving[-1] + 1, len(yaw) - 1 - round(1.0 / dt)):]
            result["last_second_yaw_range_deg"] = float(np.degrees(np.ptp(tail)))
        if name == "pivot_switch" and np.any(rates < 0):
            split = int(np.flatnonzero(rates < 0)[0])
            result["before_reverse_deg"] = float(np.degrees(yaw[split] - yaw[0]))
            result["before_reverse_error_deg"] = abs(result["before_reverse_deg"] - float(np.degrees(rates[:split].sum() * dt)))
        active = np.abs(rates) >= 0.25
        if np.any(active):
            result["active_lift_max_cm"] = np.asarray(clearance_cm)[active].max(axis=0).tolist()
            on = np.asarray(contacts)[active]
            result["active_contact_frac"] = on.mean(axis=0).tolist()
            diagonal = (on[:, 0] == on[:, 3]) & (on[:, 1] == on[:, 2]) & (on[:, 0] != on[:, 1])
            result["diagonal_support_frac"] = float(diagonal.mean())
    return result
