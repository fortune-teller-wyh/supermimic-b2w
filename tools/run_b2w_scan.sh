#!/usr/bin/env bash
# End-to-end Unitree B2-W LiDAR-Scan SuperMimic pipeline for remote Linux GPU servers.
# Runs:
#   1. Fetch/symlink official B2-W visual meshes (automatic primitive fallback if offline)
#   2. Pure-CPU self-test (URDF/MJCF audit, FK, terrain parity, BPTT & ONNX smoke)
#   3. Isaac Sim B2-W calibration (joint layout, 82.4 kg mass, passive hip sag, traction & scan grid)
#   4. 77-pt LiDAR-Scan + 10-dim DR SuperMimic training on `mixed_b2w` (7000 iters, 1024 envs)
#   5. Isaac Lab evaluation (`eval_b2w` realistic & clean + `flat` + `playground_diversity` + MP4/keyframes)
#   6. 12-condition Isaac Sim2Real + LiDAR stress & WorldModel parity diagnostic
#   7. Standalone ONNX + deployment JSON export
#   8. Zero-PyTorch MuJoCo + ONNX Runtime 14-condition Sim2Sim full benchmark (+ MP4/keyframes)
#   9. Cross-engine Isaac Lab vs MuJoCo comparison report & plots
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

# ---------------------------------------------------------------------------
# Auto-detect split Isaac Lab & MuJoCo virtual environments (override via env)
# ---------------------------------------------------------------------------
if [[ -z "${ISAAC_PYTHON:-}" ]]; then
  if [[ -x "/home/intern/Yuhan-Wang/env_isaaclab/bin/python" ]]; then
    ISAAC_PYTHON="/home/intern/Yuhan-Wang/env_isaaclab/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    ISAAC_PYTHON="$(command -v python3)"
  else
    ISAAC_PYTHON="$(command -v python)"
  fi
fi

if [[ -z "${MUJOCO_PYTHON:-}" ]]; then
  if [[ -x "/home/intern/Yuhan-Wang/venv_mujoco/bin/python" ]]; then
    MUJOCO_PYTHON="/home/intern/Yuhan-Wang/venv_mujoco/bin/python"
  else
    MUJOCO_PYTHON="${ISAAC_PYTHON}"
  fi
fi

# Isaac Lab runtime environment (RTX 5090 + Driver 595+ Vulkan clamp & EULA)
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -d "/home/intern/Yuhan-Wang/isaac-vkclamp/conf" ]]; then
  export XDG_CONFIG_DIRS="/home/intern/Yuhan-Wang/isaac-vkclamp/conf:${XDG_CONFIG_DIRS:-/etc/xdg}"
fi
if [[ -d "/home/intern/Yuhan-Wang/.cache" ]]; then
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/home/intern/Yuhan-Wang/.cache}"
fi
if [[ -d "/home/intern/Yuhan-Wang/.data" ]]; then
  export XDG_DATA_HOME="${XDG_DATA_HOME:-/home/intern/Yuhan-Wang/.data}"
fi

ISAAC_LIBGOMP=""
ISAAC_VENV_ROOT="$(dirname "$(dirname "${ISAAC_PYTHON}")")"
if [[ -f "${ISAAC_VENV_ROOT}/lib/python3.11/site-packages/torch/lib/libgomp.so.1" ]]; then
  ISAAC_LIBGOMP="${ISAAC_VENV_ROOT}/lib/python3.11/site-packages/torch/lib/libgomp.so.1"
fi

run_isaac() {
  if [[ -n "${ISAAC_LIBGOMP}" ]]; then
    LD_PRELOAD="${ISAAC_LIBGOMP}${LD_PRELOAD:+:${LD_PRELOAD}}" "${ISAAC_PYTHON}" "$@"
  else
    "${ISAAC_PYTHON}" "$@"
  fi
}

run_mujoco() {
  env -u LD_PRELOAD MUJOCO_GL="${MUJOCO_GL:-egl}" "${MUJOCO_PYTHON}" "$@"
}

# Configurable run parameters
NUM_ENVS="${NUM_ENVS:-1024}"
ITERATIONS="${ITERATIONS:-7000}"
SEED="${SEED:-0}"
LOG_DIR="${LOG_DIR:-logs/b2w_scan_v1}"
EVAL_PREFIX="${EVAL_PREFIX:-eval_b2w_scan_v1}"
SKIP_FETCH="${SKIP_FETCH:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
COMPILE="${COMPILE:-1}"
CKPT_NAME="$(printf 'ckpt_%06d.pt' "${ITERATIONS}")"
CKPT="${CKPT:-${LOG_DIR}/${CKPT_NAME}}"
ONNX="${CKPT%.pt}.onnx"

echo "=== [B2-W Scan Pipeline] Configuration ==="
echo "  REPO_DIR      : ${REPO_DIR}"
echo "  ISAAC_PYTHON  : ${ISAAC_PYTHON}"
echo "  MUJOCO_PYTHON : ${MUJOCO_PYTHON}"
echo "  LOG_DIR       : ${LOG_DIR} (envs=${NUM_ENVS}, iters=${ITERATIONS}, seed=${SEED})"
echo "  CKPT          : ${CKPT}"

if [[ "${SKIP_FETCH}" -eq 0 ]]; then
  echo "=== [Step 1/9] Fetch / symlink official B2-W visual meshes ==="
  if ! "${ISAAC_PYTHON}" assets/fetch_official_meshes.py --symlink; then
    echo "[warn] Mesh fetch skipped or incomplete; Isaac Lab & MuJoCo will use primitive visuals automatically."
  fi
fi

echo "=== [Step 2/9] Pure-CPU self-test ==="
run_isaac tools/selftest_cpu.py

echo "=== [Step 3/9] Isaac Sim B2-W calibration (mass, hip sag, traction & 11x7 scan) ==="
run_isaac tools/calibrate.py --headless --num_envs 16

if [[ "${SKIP_TRAIN}" -eq 0 ]]; then
  echo "=== [Step 4/9] Train B2-W LiDAR-Scan Policy (${ITERATIONS} iters, ${NUM_ENVS} envs) ==="
  run_isaac supermimic_b2w/train.py \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --iterations "${ITERATIONS}" \
    --buffer_steps 800 \
    --utd 0.5 \
    --horizon 16 \
    --wm_batches 3 \
    --wm_only_iters 300 \
    --actor_ramp_iters 250 \
    --lr_decay_iters "${ITERATIONS}" \
    --env_spacing 2.2 \
    --terrain mixed_b2w \
    --terrain_scale 1.0 \
    --terrain_sigma_smooth 0.95 \
    --policy_scan 1 \
    --scan_dr 1 \
    --dr 1 \
    --friction_range 0.35 1.15 \
    --restitution_range 0.0 0.15 \
    --mass_range -8.0 12.0 \
    --com_random 0.06 0.05 0.04 \
    --delay_substeps_max 4 \
    --kp_range 0.85 1.15 \
    --kd_range 0.80 1.20 \
    --joint_fric_range 0.5 2.0 \
    --push_prob 0.004 \
    --push_vel 0.40 \
    --q_bias_max 0.025 \
    --g_bias_max 0.020 \
    --w_bias_max 0.04 \
    --const_goal_frac 0.30 \
    --z_stand 0.55 \
    --z_reset 0.595 \
    --lin_vel_x -1.0 1.2 \
    --ang_vel_z -1.2 1.2 \
    --hip_action_scale 0.12 \
    --kp_hip 180.0 --kd_hip 4.5 \
    --kp_thigh 115.0 --kd_thigh 3.0 \
    --kp_calf 115.0 --kd_calf 3.0 \
    --use_armature 1 \
    --use_prev_action 1 \
    --amp bf16 \
    --compile "${COMPILE}" \
    --seed "${SEED}" \
    --log_dir "${LOG_DIR}"
fi

echo "=== [Step 5/9] Isaac Lab Evaluation (eval_b2w realistic & clean, flat, playground_diversity) ==="
run_isaac tools/eval_video.py --headless --enable_cameras \
  --terrain eval_b2w --scan_mode realistic --video 1 \
  --label "B2-W Scan V1 (Realistic LiDAR)" \
  --ckpt "${CKPT}" --out_dir "${EVAL_PREFIX}"

run_isaac tools/eval_video.py --headless \
  --terrain eval_b2w --scan_mode clean --video 0 \
  --label "B2-W Scan V1 (Clean Scan)" \
  --ckpt "${CKPT}" --out_dir "${EVAL_PREFIX}_clean"

run_isaac tools/eval_video.py --headless \
  --terrain flat --scan_mode clean --video 0 \
  --label "B2-W Scan V1 (Flat)" \
  --ckpt "${CKPT}" --out_dir "${EVAL_PREFIX}_flat"

run_isaac tools/eval_video.py --headless \
  --terrain playground_diversity --scan_mode realistic --video 0 \
  --label "B2-W Scan V1 (Playground Diversity)" \
  --ckpt "${CKPT}" --out_dir "${EVAL_PREFIX}_playground"

echo "=== [Step 6/9] 12-Condition Isaac Sim2Real & LiDAR Stress Diagnostic ==="
run_isaac tools/diag_sim2real.py --headless \
  --terrain eval_b2w --terrain_scale 1.0 \
  --ckpt "${CKPT}" --out_json "${EVAL_PREFIX}/diag_sim2real.json"

echo "=== [Step 7/9] Export Standalone ONNX + Deployment Metadata JSON ==="
run_isaac tools/export_onnx.py --ckpt "${CKPT}"

echo "=== [Step 8/9] MuJoCo + ONNX Runtime 14-Condition Sim2Sim Full Benchmark ==="
run_mujoco tools/sim2sim_mujoco.py \
  --onnx "${ONNX}" \
  --mode full_bench \
  --video 1 \
  --label "B2-W Scan V1" \
  --out_dir "${EVAL_PREFIX}_mujoco"

echo "=== [Step 9/9] Cross-Engine Isaac Lab vs MuJoCo Comparison Report ==="
run_mujoco tools/compare_runs.py \
  --runs "Isaac_Realistic=${EVAL_PREFIX}" "Isaac_Clean=${EVAL_PREFIX}_clean" "MuJoCo=${EVAL_PREFIX}_mujoco" \
  --out_dir "${EVAL_PREFIX}_compare"

echo "=== B2W_SCAN_PIPELINE_ALL_DONE ==="
