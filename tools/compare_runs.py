# SPDX-License-Identifier: MIT
"""Multi-run comparison utility across Isaac Lab and MuJoCo Sim2Sim summaries for SuperMimic B2-W.

Supports any mix of:
  - Isaac Lab `eval_video.py` output folders (`eval_metrics.json` + optional `eval_video.mp4`)
  - Isaac Lab `diag_sim2real.py` JSON files or folders (`diag_sim2real.json`)
  - MuJoCo `sim2sim_mujoco.py --mode single` folders (`eval_metrics.json`)
  - MuJoCo `sim2sim_mujoco.py --mode full_bench` folders or JSONs (`sim2sim_summary.json`)

Generates Markdown tables (`summary.md`), normalized JSON (`summary.json`), grouped bar charts
(`comparison.png`, optional `comparison_psd.png`, optional `comparison_stress.png`), and optional
tiled comparison video (`comparison_grid.mp4`) without requiring PyTorch, Isaac Sim, or OpenCV.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _get_metric(d: dict[str, Any], *keys: str, default: float | None = None) -> float | None:
    """Return the first present numeric value from candidate metric keys."""
    for k in keys:
        if k in d and d[k] is not None:
            return float(d[k])
    return default


def _fmt(val: float | None, fmt: str = ".3f", suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"`{val:{fmt}}{suffix}`"


def _extract_suite_block(data: dict[str, Any], suite: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    """Extract `(overall, scenarios, resolved_suite_name)` from an arbitrary metrics JSON payload."""
    # Case 1: full_bench sim2sim_summary.json
    candidate_suites = (
        [suite]
        if suite != "auto"
        else [
            "eval_b2w_s10",
            "eval_b2w",
            "eval_stage2_s10",
            "playground_diversity",
            "flat",
            "eval_b2w_s15",
            "eval_stage2_s15",
        ]
    )
    for sk in candidate_suites:
        if sk in data and isinstance(data[sk], dict):
            blk = data[sk]
            if "_overall" in blk:
                raw_sc = blk.get("per_clip") if isinstance(blk.get("per_clip"), dict) else blk
                sc = {k: v for k, v in raw_sc.items() if not k.startswith("_") and isinstance(v, dict)}
                return blk["_overall"], sc, sk

    # Case 2: single eval_metrics.json (either flat {sc: {...}, _overall: {...}} or {per_clip: {...}, _overall: {...}})
    if "_overall" in data and isinstance(data["_overall"], dict):
        raw_sc = data["per_clip"] if isinstance(data.get("per_clip"), dict) else data
        sc = {k: v for k, v in raw_sc.items() if not k.startswith("_") and isinstance(v, dict)}
        return data["_overall"], sc, suite if suite != "auto" else "eval"

    # Case 3: diag_sim2real.json {"conditions": {"nominal": {...}, ...}}
    if isinstance(data.get("conditions"), dict) and data["conditions"]:
        conds = data["conditions"]
        nom = conds.get("nominal") or next(iter(conds.values()))
        overall = nom["_overall"] if isinstance(nom, dict) and "_overall" in nom else nom
        sc = nom.get("per_clip", {}) if isinstance(nom, dict) and isinstance(nom.get("per_clip"), dict) else {}
        return overall, sc, "nominal"

    raise ValueError(f"Unrecognized metrics JSON schema (top-level keys: {list(data.keys())[:10]})")


def _extract_stress_block(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract stress condition dictionary `{cond_name: overall_metrics}` if present."""
    raw = None
    if isinstance(data.get("stress_suite"), dict):
        raw = data["stress_suite"]
    elif isinstance(data.get("conditions"), dict):
        raw = data["conditions"]
    if not raw:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for cname, val in raw.items():
        if not isinstance(val, dict):
            continue
        out[cname] = val["_overall"] if "_overall" in val and isinstance(val["_overall"], dict) else val
    return out


def load_run(name: str, path_str: str, suite: str = "auto") -> dict[str, Any]:
    """Load an Isaac Lab or MuJoCo evaluation directory or JSON file."""
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Run path for '{name}' does not exist: {p}")

    json_path: Path | None = None
    folder: Path
    if p.is_file():
        json_path = p
        folder = p.parent
    else:
        folder = p
        # Prefer eval_metrics.json when suite is auto unless sim2sim_summary.json is explicitly targeted
        candidates = (
            [p / "sim2sim_summary.json", p / "eval_metrics.json", p / "diag_sim2real.json"]
            if suite in ("eval_b2w_s10", "eval_b2w_s15", "playground_diversity", "flat", "stress_suite")
            else [p / "eval_metrics.json", p / "sim2sim_summary.json", p / "diag_sim2real.json"]
        )
        for cand in candidates:
            if cand.exists():
                json_path = cand
                break
        if json_path is None:
            raise FileNotFoundError(
                f"No eval_metrics.json, sim2sim_summary.json, or diag_sim2real.json found for '{name}' in {p}"
            )

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    overall, scenarios, resolved_suite = _extract_suite_block(raw, suite)
    stress = _extract_stress_block(raw)

    # Also pick up sibling stress JSON if main file was eval_metrics.json
    if not stress and folder.is_dir():
        for extra in (folder / "sim2sim_summary.json", folder / "diag_sim2real.json"):
            if extra.exists() and extra != json_path:
                try:
                    stress = _extract_stress_block(json.loads(extra.read_text(encoding="utf-8")))
                    if stress:
                        break
                except Exception:
                    pass

    vid_candidates = [folder / "eval_video.mp4", folder / f"eval_video_{resolved_suite}.mp4"]
    video_path = next((str(v) for v in vid_candidates if v.exists()), None)

    return {
        "name": name,
        "source": str(json_path),
        "dir": str(folder),
        "suite": resolved_suite,
        "overall": overall,
        "scenarios": scenarios,
        "stress": stress,
        "video": video_path,
        "meta": {
            k: raw[k]
            for k in ("label", "onnx", "ckpt", "mujoco_version", "scan_dim", "terrain", "terrain_scale")
            if k in raw
        },
    }


def _collect_scenarios(runs: list[dict[str, Any]]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for r in runs:
        for sc in r["scenarios"].keys():
            if sc not in seen:
                seen.add(sc)
                ordered.append(sc)
    return ordered


def _collect_stress_conditions(runs: list[dict[str, Any]]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for r in runs:
        for cond in r["stress"].keys():
            if cond not in seen:
                seen.add(cond)
                ordered.append(cond)
    return ordered


def build_summary_markdown(runs: list[dict[str, Any]]) -> str:
    lines = [
        "# SuperMimic B2-W Multi-Run Comparison",
        "",
        "## 1. Overall Mean Metrics",
        "",
        "| Run | Suite | `vx_rmse` (m/s) | `wz_rmse` (rad/s) | `height_rmse` (cm) | `tilt_rms` (deg) | **`a_mount_z_rms`** (m/s²) | **`a_mount_p95`** (m/s²) | `a_mount_err` (m/s²) | `hip_rms` / `max` (deg) | `leg_sym` (deg) | Survival |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        o = r["overall"]
        vx = _get_metric(o, "vx_rmse")
        wz = _get_metric(o, "wz_rmse")
        h_m = _get_metric(o, "z_mount_smooth_rmse", "height_rmse")
        h_cm = h_m * 100.0 if h_m is not None else None
        tilt = _get_metric(o, "tilt_rms_deg")
        az = _get_metric(o, "a_mount_z_rms", "a_back_z_rms")
        p95 = _get_metric(o, "a_mount_p95", "a_back_p95")
        aerr = _get_metric(o, "a_mount_err_rms", "a_back_err_rms")
        hip_r = _get_metric(o, "hip_dev_rms_deg")
        hip_m = _get_metric(o, "hip_dev_max_deg")
        leg_s = _get_metric(o, "leg_sym_rms_deg")
        surv = _get_metric(o, "survival_rate")
        surv_pct = surv * 100.0 if surv is not None else None
        if hip_r is not None and hip_m is not None:
            hip_str = f"`{hip_r:.2f}° / {hip_m:.1f}°`"
        elif hip_r is not None:
            hip_str = f"`{hip_r:.2f}°`"
        else:
            hip_str = "—"
        az_str = f"**`{az:.3f}`**" if az is not None else "—"
        p95_str = f"**`{p95:.2f}`**" if p95 is not None else "—"
        lines.append(
            f"| {r['name']} | `{r['suite']}` | {_fmt(vx, '.3f')} | {_fmt(wz, '.3f')} | {_fmt(h_cm, '.2f')} | "
            f"{_fmt(tilt, '.2f', '°')} | {az_str} | {p95_str} | {_fmt(aerr, '.3f')} | {hip_str} | "
            f"{_fmt(leg_s, '.2f', '°')} | {_fmt(surv_pct, '.0f', '%')} |"
        )

    # 3-band PSD table if available
    psd_runs = [r for r in runs if isinstance(r["overall"].get("az_psd"), dict)]
    if psd_runs:
        lines += [
            "",
            "## 2. Vertical Mount Acceleration 3-Band PSD (`a_mount_z`, m/s²)",
            "",
            "| Run | `<2 Hz` (terrain contour) | `2–8 Hz` (suspension band) | `8–25 Hz` (contact chatter) | Total RMS | ONNX CPU (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in psd_runs:
            o = r["overall"]
            psd = o["az_psd"]
            ort_ms = _get_metric(o, "onnx_infer_ms_mean")
            lines.append(
                f"| {r['name']} | {_fmt(_get_metric(psd, 'lt2Hz'), '.3f')} | "
                f"{_fmt(_get_metric(psd, '2_8Hz'), '.3f')} | {_fmt(_get_metric(psd, '8_25Hz'), '.3f')} | "
                f"{_fmt(_get_metric(psd, 'total_rms'), '.3f')} | {_fmt(ort_ms, '.2f')} |"
            )

    # Per-scenario table
    scenarios = _collect_scenarios(runs)
    if scenarios:
        lines += ["", "## 3. Per-Scenario Breakdown (`az` m/s² / `tilt` deg / `vx` m/s)", ""]
        lines.append("| Scenario | " + " | ".join(r["name"] for r in runs) + " |")
        lines.append("| :--- | " + " | ".join(":---:" for _ in runs) + " |")
        for sc in scenarios:
            cells = []
            for r in runs:
                m = r["scenarios"].get(sc)
                if not m:
                    cells.append("—")
                    continue
                az = _get_metric(m, "a_mount_z_rms", "a_back_z_rms")
                tilt = _get_metric(m, "tilt_rms_deg")
                vx = _get_metric(m, "vx_rmse")
                ok = m.get("survived", True)
                flag = "" if ok else " **[FAIL]**"
                az_s = f"{az:.2f}" if az is not None else "—"
                t_s = f"{tilt:.1f}°" if tilt is not None else "—"
                v_s = f"{vx:.2f}" if vx is not None else "—"
                cells.append(f"`az={az_s} / tilt={t_s} / vx={v_s}`{flag}")
            lines.append(f"| `{sc}` | " + " | ".join(cells) + " |")

    # Stress-suite table
    conds = _collect_stress_conditions(runs)
    if conds:
        lines += ["", "## 4. Sim2Real / Cross-Engine Stress Suite (`surv` / `az` / `tilt` / `vx`)", ""]
        lines.append("| Condition | " + " | ".join(r["name"] for r in runs) + " |")
        lines.append("| :--- | " + " | ".join(":---:" for _ in runs) + " |")
        for cond in conds:
            cells = []
            for r in runs:
                m = r["stress"].get(cond)
                if not m:
                    cells.append("—")
                    continue
                surv = _get_metric(m, "survival_rate")
                az = _get_metric(m, "a_mount_z_rms", "a_back_z_rms")
                tilt = _get_metric(m, "tilt_rms_deg")
                vx = _get_metric(m, "vx_rmse")
                s_str = f"{surv * 100:.0f}%" if surv is not None else "—"
                az_s = f"{az:.2f}" if az is not None else "—"
                t_s = f"{tilt:.1f}°" if tilt is not None else "—"
                v_s = f"{vx:.2f}" if vx is not None else "—"
                cells.append(f"`{s_str} / az={az_s} / tilt={t_s} / vx={v_s}`")
            lines.append(f"| `{cond}` | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def build_comparison_plot(runs: list[dict[str, Any]], out_path: Path) -> None:
    scenarios = _collect_scenarios(runs)
    labels = scenarios + ["OVERALL"]
    x = np.arange(len(labels), dtype=np.float64)
    n_runs = max(len(runs), 1)
    width = min(0.80 / n_runs, 0.34)
    colors = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2", "#475569"]

    plot_specs = [
        (("a_mount_z_rms", "a_back_z_rms"), "Vertical Mount Accel RMS (m/s²) [lower is better]", 1.0),
        (("a_mount_p95", "a_back_p95"), "Peak Mount Accel P95 (m/s²) [lower is better]", 1.0),
        (("tilt_rms_deg",), "Body Tilt RMS (deg) [lower is better]", 1.0),
        (("vx_rmse",), "Forward Velocity RMSE (m/s) [lower is better]", 1.0),
        (("wz_rmse",), "Yaw Rate RMSE (rad/s) [lower is better]", 1.0),
        (("z_mount_smooth_rmse", "height_rmse"), "Smooth Mount Height RMSE (cm) [lower is better]", 100.0),
    ]

    fig_w = max(16.0, 2.0 * len(labels) + 4.0)
    fig, axes = plt.subplots(2, 3, figsize=(fig_w, 9.5))
    for ax, (keys, title, scale) in zip(axes.flat, plot_specs):
        for i, r in enumerate(runs):
            vals = []
            for sc in scenarios:
                m = r["scenarios"].get(sc, {})
                v = _get_metric(m, *keys, default=np.nan)
                vals.append(v * scale if v is not None and np.isfinite(v) else np.nan)
            ov = _get_metric(r["overall"], *keys, default=np.nan)
            vals.append(ov * scale if ov is not None and np.isfinite(ov) else np.nan)

            arr = np.asarray(vals, dtype=np.float64)
            offset = (i - 0.5 * (n_runs - 1)) * width
            bars = ax.bar(
                x + offset,
                np.nan_to_num(arr, nan=0.0),
                width=width,
                label=r["name"],
                color=colors[i % len(colors)],
                alpha=0.88,
            )
            for b, v in zip(bars, arr):
                if np.isfinite(v):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("SuperMimic B2-W — Cross-Run Performance Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_psd_plot(runs: list[dict[str, Any]], out_path: Path) -> bool:
    psd_runs = [r for r in runs if isinstance(r["overall"].get("az_psd"), dict)]
    if not psd_runs:
        return False
    bands = [("lt2Hz", "<2 Hz (contour)"), ("2_8Hz", "2–8 Hz (suspension)"), ("8_25Hz", "8–25 Hz (chatter)"), ("total_rms", "Total RMS")]
    x = np.arange(len(bands), dtype=np.float64)
    n_runs = len(psd_runs)
    width = min(0.76 / max(n_runs, 1), 0.30)
    colors = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for i, r in enumerate(psd_runs):
        psd = r["overall"]["az_psd"]
        vals = [float(psd.get(bk, 0.0)) for bk, _ in bands]
        offset = (i - 0.5 * (n_runs - 1)) * width
        bars = ax.bar(x + offset, vals, width=width, label=r["name"], color=colors[i % len(colors)], alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in bands], fontsize=10)
    ax.set_ylabel("Vertical Mount Accel RMS (m/s²)")
    ax.set_title("Vertical Mount Acceleration 3-Band Spectral Decomposition (PSD)", fontsize=12)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def build_stress_plot(runs: list[dict[str, Any]], out_path: Path) -> bool:
    conds = _collect_stress_conditions(runs)
    stress_runs = [r for r in runs if r["stress"]]
    if not conds or not stress_runs:
        return False

    x = np.arange(len(conds), dtype=np.float64)
    n_runs = len(stress_runs)
    width = min(0.80 / max(n_runs, 1), 0.32)
    colors = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2"]
    specs = [
        (("a_mount_z_rms", "a_back_z_rms"), "Vertical Mount Accel RMS (m/s²)", 1.0),
        (("tilt_rms_deg",), "Body Tilt RMS (deg)", 1.0),
        (("vx_rmse",), "Forward Velocity RMSE (m/s)", 1.0),
        (("survival_rate",), "Survival Rate (%)", 100.0),
    ]

    fig_w = max(14.5, 1.1 * len(conds) + 3.0)
    fig, axes = plt.subplots(2, 2, figsize=(fig_w, 9.0))
    for ax, (keys, title, scale) in zip(axes.flat, specs):
        for i, r in enumerate(stress_runs):
            vals = []
            for cond in conds:
                m = r["stress"].get(cond, {})
                v = _get_metric(m, *keys, default=np.nan)
                vals.append(v * scale if v is not None and np.isfinite(v) else np.nan)
            arr = np.asarray(vals, dtype=np.float64)
            offset = (i - 0.5 * (n_runs - 1)) * width
            bars = ax.bar(
                x + offset,
                np.nan_to_num(arr, nan=0.0),
                width=width,
                label=r["name"],
                color=colors[i % len(colors)],
                alpha=0.88,
            )
            for b, v in zip(bars, arr):
                if np.isfinite(v):
                    fmt = ".0f" if scale == 100.0 else ".2f"
                    ax.text(b.get_x() + b.get_width() / 2.0, v, f"{v:{fmt}}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels(conds, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("SuperMimic B2-W — Stress & Cross-Engine Robustness Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def build_grid_video(runs: list[dict[str, Any]], out_path: Path, fps: int = 25) -> bool:
    vids = [r for r in runs if r["video"] is not None]
    if len(vids) < 2:
        return False
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("[compare] imageio not installed; skipping tiled video generation.", flush=True)
        return False

    readers = [imageio.get_reader(r["video"]) for r in vids[:4]]
    try:
        n_frames = min(r.count_frames() for r in readers)
    except Exception:
        n_frames = 1200

    n = len(readers)
    cols = 2
    rows = 1 if n <= 2 else 2
    tile_w, tile_h = 640, 360

    out_frames = []
    try:
        for fi in range(n_frames):
            tiles = []
            ok = True
            for i in range(n):
                try:
                    fr = readers[i].get_data(fi)
                except Exception:
                    ok = False
                    break
                im = Image.fromarray(fr).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                tiles.append(np.asarray(im))
            if not ok:
                break
            while len(tiles) < rows * cols:
                tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
            row_imgs = [np.concatenate(tiles[r_i * cols : (r_i + 1) * cols], axis=1) for r_i in range(rows)]
            out_frames.append(np.concatenate(row_imgs, axis=0))
    finally:
        for rd in readers:
            rd.close()

    if out_frames:
        imageio.mimsave(str(out_path), out_frames, fps=fps, macro_block_size=None)
        print(f"[compare] saved tiled comparison video ({len(out_frames)} frames): {out_path}", flush=True)
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare multiple SuperMimic B2-W evaluation & MuJoCo Sim2Sim runs"
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="List of label=path pairs (dir or JSON), e.g. Isaac=eval_b2w_scan MuJoCo=eval_sim2sim_mujoco",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="auto",
        help="Target suite key inside sim2sim_summary.json (default: auto)",
    )
    parser.add_argument("--out_dir", type=str, default="eval_compare")
    parser.add_argument("--video", type=int, default=1, choices=[0, 1], help="1=generate tiled MP4 if >=2 videos exist")
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for item in args.runs:
        if "=" not in item:
            raise SystemExit(f"Expected label=path, got '{item}'")
        label, path_str = item.split("=", 1)
        runs.append(load_run(label, path_str, suite=args.suite))

    md = build_summary_markdown(runs)
    md_path = out_dir / "summary.md"
    md_path.write_text(md, encoding="utf-8")
    print(md)

    js_path = out_dir / "summary.json"
    js_payload = {
        r["name"]: {
            "source": r["source"],
            "suite": r["suite"],
            "meta": r["meta"],
            "overall": r["overall"],
            "scenarios": r["scenarios"],
            "stress": r["stress"],
        }
        for r in runs
    }
    js_path.write_text(json.dumps(js_payload, indent=2), encoding="utf-8")

    plot_path = out_dir / "comparison.png"
    build_comparison_plot(runs, plot_path)
    print(f"[compare] saved comparison plot: {plot_path}", flush=True)

    psd_path = out_dir / "comparison_psd.png"
    if build_psd_plot(runs, psd_path):
        print(f"[compare] saved PSD comparison plot: {psd_path}", flush=True)

    stress_path = out_dir / "comparison_stress.png"
    if build_stress_plot(runs, stress_path):
        print(f"[compare] saved stress comparison plot: {stress_path}", flush=True)

    if args.video:
        vid_path = out_dir / "comparison_grid.mp4"
        build_grid_video(runs, vid_path, fps=args.fps)


if __name__ == "__main__":
    main()
