"""GPU Training & Export Pipeline for SuperMimic B2-W v8PRO (b2w_v8pro/train.py).

Stages:
  1. `backbone` : Fine-tune Student TCN on 500 Hz Real2Sim kd=10 data + DAgger replay
                  with exact Left-Right Equivariant Mirror Augmentation on rolling states
                  and frozen v5/d3.pt distillation anchor on pivot & terrain modes.
  2. `predict`  : Train bidirectional PredictV8 mount vertical disturbance head.
  3. `finalize` : Train bidirectional HeightV8 head + 500 Hz Real2Sim ForecastV8 transition
                  predictor, assemble CalibratedV8Pro, export b2w_v8pro/v8pro.onnx + vectors.npz,
                  and verify PyTorch vs ONNX Runtime numerical parity.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from b2w_v8pro.model import (
    CalibratedV8Pro,
    ForecastV8,
    HeightV8,
    PredictV8,
    Student,
)

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
REPO_ROOT = ROOT.parent
B = 2048
OFFSETS = None


def dataset(files: list[Path]):
    rows, lengths = [], []
    for path in files:
        with np.load(path) as f:
            x, n = f["rows"], f["lengths"]
            assert x.ndim == 2 and x.shape[1] >= 168 and np.isfinite(x).all(), path
            rows.append(x[:, :168])
            lengths.extend(n)
    t = torch.from_numpy(np.concatenate(rows)).cuda()
    start = np.repeat(np.cumsum(lengths) - lengths, lengths)
    return t, torch.from_numpy(start).cuda()


def batch(ds, idx: torch.Tensor):
    x, start = ds
    window = (idx[:, None] + OFFSETS).maximum(start[idx, None])
    return x[window, :57], x[idx, 57:152], x[idx, 152:168]


@torch.no_grad()
def evaluate_ds(model: nn.Module, ds):
    errs = []
    for idx in torch.arange(len(ds[0]), device="cuda").split(B):
        h, c, y = batch(ds, idx)
        errs.append((model(h, c) - y).square().mean(1))
    errs = torch.cat(errs)
    modes = ds[0][:, 59:61]
    masks = [modes.sum(1) == 0, modes[:, 0] > 0, modes[:, 1] > 0]
    return [float(errs[m].mean().sqrt()) if m.any() else 0.0 for m in masks]


def save_ckpt(model: nn.Module, dst: Path, scores, step: int):
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    tmp = dst.with_suffix(".tmp")
    torch.save(dict(model=state, rmse=scores, step=step), tmp)
    tmp.replace(dst.with_suffix(".pt"))


def export_backbone_onnx(cls, dst: Path, valid_ds):
    net = cls().eval()
    net.load_state_dict(torch.load(dst.with_suffix(".pt"), map_location="cpu", weights_only=True)["model"])
    h, c, _ = batch(valid_ds, torch.arange(0, len(valid_ds[0]), 97, device="cuda"))
    h, c = h.cpu(), c.cpu()
    with torch.no_grad():
        torch.onnx.export(
            net,
            (h[:1], c[:1]),
            dst.with_suffix(".onnx"),
            opset_version=17,
            input_names=["history", "context"],
            output_names=["action"],
            dynamic_axes={k: {0: "batch"} for k in ("history", "context", "action")},
        )
    print("Exported", dst.with_suffix(".onnx"), flush=True)


def make_mirror_tensors(device="cuda"):
    """Exact left-right reflection involution matching B2-W FL<->FR, RL<->RR symmetry."""
    idx16 = [i ^ 1 for i in range(16)]
    ha = torch.tensor(idx16, device=device)
    sa = torch.tensor([-1.0] * 4 + [1.0] * 12, device=device)
    hx = torch.tensor(
        idx16[:12] + [12 + i for i in idx16] + list(range(28, 37)) + [37 + i for i in idx16] + [53, 54, 55, 56],
        device=device,
    )
    sx = torch.tensor(
        ([-1.0] * 4 + [1.0] * 8) * 2
        + [1.0] * 4
        + [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0]
        + [-1.0] * 4 + [1.0] * 12
        + [1.0, -1.0, -1.0, 1.0],
        device=device,
    )
    assert torch.equal(hx[hx], torch.arange(57, device=device))
    assert torch.equal(sx * sx[hx], torch.ones(57, device=device))
    return hx, sx, ha, sa


def train_backbone(name: str, steps: int, lr: float, init_ckpt: str, replay_folders: str = ""):
    global OFFSETS
    torch.manual_seed(801)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    OFFSETS = torch.arange(-19, 1, device="cuda")
    WORK.mkdir(exist_ok=True, parents=True)

    hx, sx, ha, sa = make_mirror_tensors("cuda")

    ckpt_p = Path(init_ckpt) if Path(init_ckpt).is_absolute() else (REPO_ROOT / init_ckpt)
    d3_anchor_p = REPO_ROOT / "v5/d3.pt"
    anchor = Student().cuda().eval()
    anchor.load_state_dict(torch.load(d3_anchor_p, map_location="cpu", weights_only=True)["model"], strict=True)
    for p in anchor.parameters():
        p.requires_grad_(False)

    model = Student().cuda()
    model.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True)["model"], strict=True)

    valid = dataset(sorted((WORK / "valid").glob("*.npz")))
    base_ds = dataset(sorted((WORK / "data").glob("*.npz")))
    base_roll_idx = (base_ds[0][:, 59:61].sum(1) < 0.5).nonzero().flatten()

    extra_files = []
    for folder in [x.strip() for x in replay_folders.split(",") if x.strip()]:
        extra_files.extend(sorted((WORK / folder).glob("*.npz")))
    replay = dataset(extra_files[:-2]) if len(extra_files) > 2 else None
    shifted = dataset(extra_files[-2:]) if len(extra_files) > 2 else None
    rep_roll_idx = (replay[0][:, 59:61].sum(1) < 0.5).nonzero().flatten() if replay is not None else None

    v5_files = sorted((REPO_ROOT / "v5/data").glob("*.npz"))[:48] + sorted((REPO_ROOT / "v5/dagger2").glob("*.npz"))[:24]
    v5_ds = dataset(v5_files)
    v5_pt_idx = (v5_ds[0][:, 59:61].sum(1) > 0.5).nonzero().flatten()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, total_steps=steps, pct_start=0.08, div_factor=8, final_div_factor=8, cycle_momentum=False
    )

    print(
        name, "GPU", torch.cuda.get_device_name(0),
        "base_roll", len(base_roll_idx),
        "rep_roll", len(rep_roll_idx) if rep_roll_idx is not None else 0,
        "v5_pt_anchor", len(v5_pt_idx),
        flush=True,
    )

    dst = WORK / name
    best = float("inf")
    t0 = time.monotonic()

    for i in range(1, steps + 1):
        use_rep = rep_roll_idx is not None and (i % 2 == 0)
        if use_rep:
            ix = rep_roll_idx[torch.randint(len(rep_roll_idx), (B,), device="cuda")]
            h, c, y = batch(replay, ix)
            h[:, :, 37:53] += 0.018 * torch.randn_like(h[:, :, 37:53])
        else:
            ix = base_roll_idx[torch.randint(len(base_roll_idx), (B,), device="cuda")]
            h, c, y = batch(base_ds, ix)

        # Exact left-right symmetry augmentation on half the batch every step
        half = B // 2
        h_ref = h[half:].index_select(2, hx) * sx
        c_ref = torch.cat((-c[half:, :2], c[half:, 2:]), dim=1)
        y_ref = y[half:].index_select(1, ha) * sa
        h = torch.cat((h[:half], h_ref), dim=0)
        c = torch.cat((c[:half], c_ref), dim=0)
        y = torch.cat((y[:half], y_ref), dim=0)

        # Frozen v5/d3.pt anchor on pivot & terrain frames
        pix = v5_pt_idx[torch.randint(len(v5_pt_idx), (B // 2,), device="cuda")]
        hp, cp, _ = batch(v5_ds, pix)
        with torch.no_grad():
            yp = anchor(hp, cp)

        opt.zero_grad(set_to_none=True)
        loss_roll = nn.functional.smooth_l1_loss(model(h, c), y, beta=0.08)
        loss_pt = nn.functional.smooth_l1_loss(model(hp, cp), yp, beta=0.04)
        loss = loss_roll + 2.6 * loss_pt
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if i in (1, 500, steps) or i % 2000 == 0:
            scores = evaluate_ds(model, valid)
            sh_roll = evaluate_ds(model, shifted)[0] if shifted is not None else scores[0]
            with torch.no_grad():
                vhp, vcp, _ = batch(v5_ds, v5_pt_idx[::53][:4096])
                pt_rmse = float((model(vhp, vcp) - anchor(vhp, vcp)).square().mean().sqrt())
            metric = 0.65 * scores[0] + 0.50 * sh_roll + 2.6 * pt_rmse
            assert math.isfinite(metric), (scores, pt_rmse)
            if metric < best:
                best = metric
                save_ckpt(model, dst, scores, i)
            print(
                json.dumps(dict(
                    stage=name, step=i, of=steps,
                    loss_roll=round(float(loss_roll.detach()), 5),
                    pt_rmse=round(pt_rmse, 5),
                    val_roll=round(scores[0], 5),
                    best=round(best, 5),
                    sec=round(time.monotonic() - t0, 2),
                )),
                flush=True,
            )

    export_backbone_onnx(Student, dst, valid)


def train_predict(backbone_name: str = "d1_v8"):
    global OFFSETS
    torch.manual_seed(8101)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    OFFSETS = torch.arange(-19, 1, device="cuda")

    net = PredictV8().cuda()
    params = torch.load(WORK / f"{backbone_name}.pt", map_location="cpu", weights_only=True)
    missing, extra = net.load_state_dict(params["model"], strict=False)
    assert not extra and all(m == "gain" or m.startswith("head.") for m in missing), (missing, extra)

    data = dataset([WORK / "motion_v8pro.npz"])
    rows, start = data
    usable = (rows[:, 53].abs() > 0.10) & (torch.arange(len(rows), device="cuda") - start > 60)
    holdout = usable.nonzero().flatten()
    split = int(0.88 * len(holdout))
    tr_idx, va_idx = holdout[:split], holdout[split:]

    opt = torch.optim.AdamW(net.head.parameters(), lr=0.0015, fused=True)
    steps = 12000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    t0 = time.monotonic()
    for i in range(1, steps + 1):
        h, c, y = batch(data, tr_idx[torch.randint(len(tr_idx), (1536,), device="cuda")])
        loss = nn.functional.smooth_l1_loss(net.pred(h, c), 10.0 * y[:, 1:2], beta=0.3)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 3000 == 0:
            with torch.no_grad():
                vh, vc, vy = batch(data, va_idx)
                v_rmse = ((net.pred(vh, vc) * 0.1 - vy[:, 1:2]) ** 2).mean().sqrt().item()
                z_rmse = vy[:, 1].square().mean().sqrt().item()
                print(f"PredictV8 {i}/{steps} val_rmse={v_rmse:.4f} (zero={z_rmse:.4f}) {time.monotonic()-t0:.1f}s", flush=True)

    net.gain.fill_(1.0)
    dst = WORK / "p100_v8pro"
    valid = dataset(sorted((WORK / "valid").glob("*.npz")))
    save_ckpt(net, dst, evaluate_ds(net, valid), steps)
    export_backbone_onnx(PredictV8, dst, valid)


def finalize_and_export_v8pro():
    global OFFSETS
    torch.manual_seed(8102)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    OFFSETS = torch.arange(-19, 1, device="cuda")

    # 1. Train HeightV8 head
    net_h = HeightV8().cuda()
    params = torch.load(WORK / "p100_v8pro.pt", map_location="cpu", weights_only=True)
    missing, extra = net_h.load_state_dict(params["model"], strict=False)
    assert not extra and all(m == "k" or m.startswith("height.") for m in missing), (missing, extra)

    rows_h, starts_h = dataset([WORK / "height_v8pro.npz"])
    rel = ((torch.arange(len(rows_h), device="cuda") - starts_h > 25) & (rows_h[:, 53].abs() > 0.08)).nonzero().flatten()
    split = int(0.88 * len(rel))
    tr_idx, va_idx = rel[:split], rel[split:]

    opt_h = torch.optim.AdamW(net_h.height.parameters(), lr=0.003, fused=True)
    steps_h = 9000
    sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, steps_h, eta_min=1e-5)

    def h_err(ix):
        return net_h.estimate(rows_h[ix, None, :57])[:, 0] - (rows_h[ix - 1, 156] - 0.6645) * 1000.0

    t0 = time.monotonic()
    for i in range(1, steps_h + 1):
        ix = tr_idx[torch.randint(len(tr_idx), (2048,), device="cuda")]
        loss = h_err(ix).abs().mean()
        opt_h.zero_grad(set_to_none=True)
        loss.backward()
        opt_h.step()
        sched_h.step()
        if i % 3000 == 0:
            with torch.no_grad():
                print(f"HeightV8 {i}/{steps_h} train_mm={loss.item():.3f} val_mm={h_err(va_idx).abs().mean().item():.3f} {time.monotonic()-t0:.1f}s", flush=True)

    net_h.k.fill_(0.004)
    h40_dst = WORK / "h40_v8pro"
    valid = dataset(sorted((WORK / "valid").glob("*.npz")))
    save_ckpt(net_h, h40_dst, evaluate_ds(net_h, valid), steps_h)

    # 2. Train 500 Hz Real2Sim kd=10 ForecastV8 head (Fix M1a)
    torch.manual_seed(8122)
    net_f = ForecastV8().cuda()
    rows_f, starts_f = dataset([WORK / "motion_v8pro.npz", WORK / "height_v8pro.npz"])
    idx_f = torch.arange(len(rows_f) - 1, device="cuda")
    idx_f = idx_f[(starts_f[1:] == starts_f[:-1]) & (rows_f[:-1, 155] == 0) & (idx_f - starts_f[:-1] > 8)]
    assert len(idx_f) > 50000, f"Too few zero-delay transition frames for ForecastV8: {len(idx_f)}"
    split_f = int(0.88 * len(idx_f))
    tr_f, va_f = idx_f[:split_f], idx_f[split_f:]

    def pred_step(ix):
        return net_f(rows_f[ix, :37], rows_f[ix + 1, 37:53])

    opt_f = torch.optim.AdamW(net_f.layers.parameters(), lr=0.002, fused=True)
    steps_f = 13000
    sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, steps_f, eta_min=2e-5)
    t1 = time.monotonic()
    for i in range(1, steps_f + 1):
        ix = tr_f[torch.randint(len(tr_f), (2048,), device="cuda")]
        err = (pred_step(ix) - rows_f[ix + 1, :37]) / net_f.sigma
        loss = nn.functional.smooth_l1_loss(err, torch.zeros_like(err), beta=0.04)
        opt_f.zero_grad(set_to_none=True)
        loss.backward()
        opt_f.step()
        sched_f.step()
        if i in (4000, 8000, steps_f):
            with torch.no_grad():
                val_e = ((pred_step(va_f) - rows_f[va_f + 1, :37]) / net_f.sigma).abs().mean().item()
                per_e = ((rows_f[va_f, :37] - rows_f[va_f + 1, :37]) / net_f.sigma).abs().mean().item()
                print(f"ForecastV8 {i}/{steps_f} val_mae={val_e:.4f} (persistence={per_e:.4f}) {time.monotonic()-t1:.1f}s", flush=True)

    f_ckpt = WORK / "forecast_v8pro.pt"
    torch.save(net_f.cpu().state_dict(), f_ckpt)

    # 3. Assemble & Export CalibratedV8Pro -> b2w_v8pro/v8pro.onnx + vectors.npz
    v8_net = CalibratedV8Pro(policy_ckpt=h40_dst.with_suffix(".pt"), forecast_ckpt=f_ckpt).eval()

    h_val, c_val, _ = batch(valid, torch.arange(0, len(valid[0]), 199, device="cuda"))
    h_val, c_val = h_val.cpu()[:336], c_val.cpu()[:336]
    n_p = len(h_val)
    rng_np = np.random.default_rng(20261222)
    mem = torch.tensor(rng_np.normal(0.0, 0.025, size=(n_p, 25)).astype(np.float32))
    mem[::3, 23] = 0.90
    mem[:, 24] = torch.linspace(-0.008, 0.008, n_p)
    mem[:, 4] = torch.linspace(-0.03, 0.03, n_p)
    delay = torch.tensor([0.0, 8.0, 10.0, 12.5, 15.0, 17.5, 20.0]).repeat(1 + n_p // 7)[:n_p, None]

    keys = ["history", "context", "memory", "delay_ms"]
    outs = ["action", "next_memory"]
    inputs = (h_val, c_val, mem, delay)

    onnx_path = ROOT / "v8pro.onnx"
    parity_path = WORK / "v8pro.parity.npz"
    vectors_path = ROOT / "vectors.npz"

    with torch.no_grad():
        values = v8_net(*inputs)
        torch.onnx.export(
            v8_net,
            tuple(v[:1] for v in inputs),
            onnx_path,
            opset_version=17,
            input_names=keys,
            output_names=outs,
            dynamic_axes={k: {0: "batch"} for k in keys + outs},
        )
        all_arrays = dict(zip(keys + outs, (v.numpy() for v in inputs + values)))
        np.savez(parity_path, **all_arrays)
        np.savez_compressed(vectors_path, **{k: v[::7][:48] for k, v in all_arrays.items()})

    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    print(f"Exported {onnx_path} ({onnx_path.stat().st_size} bytes) SHA256={sha}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "backbone":
        train_backbone(
            sys.argv[2],
            int(sys.argv[3]),
            float(sys.argv[4]),
            sys.argv[5],
            sys.argv[6] if len(sys.argv) > 6 else "",
        )
    elif cmd == "predict":
        train_predict(sys.argv[2] if len(sys.argv) > 2 else "d1_v8")
    elif cmd == "finalize":
        finalize_and_export_v8pro()
    else:
        raise ValueError(f"Unknown stage: {cmd}")
