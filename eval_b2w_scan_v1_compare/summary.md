# SuperMimic B2-W Multi-Run Comparison

## 1. Overall Mean Metrics

| Run | Suite | `vx_rmse` (m/s) | `wz_rmse` (rad/s) | `height_rmse` (cm) | `tilt_rms` (deg) | **`a_mount_z_rms`** (m/s²) | **`a_mount_p95`** (m/s²) | `a_mount_err` (m/s²) | `hip_rms` / `max` (deg) | `leg_sym` (deg) | Survival |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Isaac_Realistic | `eval` | `0.032` | `0.041` | `1.82` | `1.21°` | **`0.248`** | **`0.92`** | `0.381` | `1.17° / 9.5°` | `6.05°` | `100%` |
| MuJoCo | `eval` | `0.034` | `0.044` | `2.04` | `1.18°` | **`0.250`** | **`0.94`** | `0.391` | `1.31° / 7.1°` | `6.48°` | `100%` |

## 2. Vertical Mount Acceleration 3-Band PSD (`a_mount_z`, m/s²)

| Run | `<2 Hz` (terrain contour) | `2–8 Hz` (suspension band) | `8–25 Hz` (contact chatter) | Total RMS | ONNX CPU (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Isaac_Realistic | `0.167` | `0.140` | `0.108` | `0.248` | — |
| MuJoCo | `0.162` | `0.152` | `0.107` | `0.250` | `0.32` |

## 3. Per-Scenario Breakdown (`az` m/s² / `tilt` deg / `vx` m/s)

| Scenario | Isaac_Realistic | MuJoCo |
| :--- | :---: | :---: |
| `flat_cruise` | `az=0.16 / tilt=0.6° / vx=0.04` | `az=0.17 / tilt=1.3° / vx=0.03` |
| `thresholds_5_10cm` | `az=0.35 / tilt=1.6° / vx=0.03` | `az=0.34 / tilt=1.2° / vx=0.04` |
| `oblique_thresholds` | `az=0.27 / tilt=0.8° / vx=0.03` | `az=0.31 / tilt=0.9° / vx=0.04` |
| `gravel_rough` | `az=0.15 / tilt=1.1° / vx=0.02` | `az=0.17 / tilt=1.1° / vx=0.02` |
| `speed_bumps` | `az=0.27 / tilt=1.3° / vx=0.04` | `az=0.27 / tilt=1.2° / vx=0.04` |
| `asym_moguls` | `az=0.17 / tilt=1.2° / vx=0.02` | `az=0.18 / tilt=1.3° / vx=0.02` |
| `turn_and_threshold` | `az=0.36 / tilt=1.9° / vx=0.04` | `az=0.32 / tilt=1.3° / vx=0.04` |

## 4. Sim2Real / Cross-Engine Stress Suite (`surv` / `az` / `tilt` / `vx`)

| Condition | Isaac_Realistic | MuJoCo |
| :--- | :---: | :---: |
| `nominal` | `100% / az=0.24 / tilt=1.2° / vx=0.03` | `100% / az=0.24 / tilt=1.2° / vx=0.03` |
| `const_goal` | `100% / az=0.23 / tilt=1.2° / vx=0.06` | `100% / az=0.24 / tilt=1.2° / vx=0.06` |
| `delay_20ms` | `100% / az=0.44 / tilt=1.2° / vx=0.03` | `100% / az=0.44 / tilt=1.2° / vx=0.03` |
| `low_friction` | `100% / az=0.27 / tilt=4.3° / vx=0.15` | `100% / az=0.27 / tilt=5.3° / vx=0.18` |
| `high_restitution` | `100% / az=0.24 / tilt=1.2° / vx=0.03` | — |
| `payload_10kg` | `100% / az=0.26 / tilt=1.6° / vx=0.03` | `100% / az=0.26 / tilt=1.7° / vx=0.04` |
| `sensor_bias` | `100% / az=0.23 / tilt=2.0° / vx=0.04` | `100% / az=0.25 / tilt=3.1° / vx=0.05` |
| `push_disturb` | `100% / az=0.24 / tilt=2.4° / vx=0.08` | `100% / az=0.25 / tilt=2.4° / vx=0.10` |
| `scan_drift_noise` | `100% / az=0.26 / tilt=1.3° / vx=0.03` | — |
| `scan_delay_80ms` | `100% / az=0.24 / tilt=1.2° / vx=0.04` | — |
| `scan_dropout_20pct` | `100% / az=0.25 / tilt=1.3° / vx=0.04` | — |
| `combined_real` | `100% / az=0.29 / tilt=3.5° / vx=0.09` | `100% / az=0.34 / tilt=5.9° / vx=0.11` |
| `realistic_lidar` | — | `100% / az=0.25 / tilt=1.2° / vx=0.03` |
| `delay_10ms` | — | `100% / az=0.25 / tilt=1.2° / vx=0.03` |
| `soft_contact_gravel` | — | `100% / az=0.27 / tilt=2.8° / vx=0.06` |
| `bouncy_hard_contact` | — | `100% / az=0.47 / tilt=2.2° / vx=0.04` |
| `lidar_severe_dropout` | — | `100% / az=0.25 / tilt=1.2° / vx=0.04` |
| `raw_stiction` | — | `100% / az=0.25 / tilt=1.2° / vx=0.06` |
