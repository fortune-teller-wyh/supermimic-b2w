# Reviewed pure functions from posture.py
import numpy as np

def motor_targets(robot, legs, wheels):
    """Build twelve leg position and four wheel velocity targets in SDK order."""
    return {
        "motor_pos": list(legs) + [0.0] * 4,
        "motor_kp": robot.motor_kp,
        "motor_kd": robot.motor_kd,
        "motor_vel": [0.0] * 12 + list(wheels),
        "motor_tau": [0.0] * 16,
    }

def decode_motor_targets(command):
    """Validate all 16 SDK targets before applying any joint or refreshing the watchdog."""
    keys = ("motor_pos", "motor_vel", "motor_kp", "motor_kd", "motor_tau")
    targets = np.array([command[key][:16] for key in keys], dtype=float)
    if targets.shape != (5, 16) or not np.isfinite(targets).all():
        raise ValueError("Each motor command field must contain 16 finite joint targets")
    return targets
