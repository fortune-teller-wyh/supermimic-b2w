# SPDX-License-Identifier: MIT
"""Terrain heightfields, exact GPU barycentric queries, and noisy LiDAR elevation scans for Unitree B2-W.

Provides a single unified representation shared by:
  - Real PhysX simulation (`to_trimesh()` -> Isaac Lab `create_prim_from_mesh`)
  - Pure-NumPy grid builders (`make_mixed_b2w_grid`, `make_eval_b2w_grid`, `make_playground_diversity_grid`)
    for 1:1 MuJoCo `<hfield>` parity without requiring PyTorch
  - Exact GPU surface elevation (`height(xy)` matching triangle split -> 0 mm mismatch)
  - Low-pass Gaussian reference elevation (`smooth_height(xy)`, default `sigma_smooth=1.10 m`)
  - Clean privileged heading-frame scan (`relief(p, R)` -> 11x7 = 77 points, clipped to +/-0.50 m)
  - Realistic degraded 3D LiDAR + dual-D435i elevation scan (`relief_noisy(...)` + `ScanNoiseCfg`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.ndimage

try:
    import torch
    import torch.nn.functional as F
    from .rotations import yaw_mat
except ImportError:  # pragma: no cover - allow pure-NumPy grid generation without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    yaw_mat = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch as _torch
    import trimesh as _trimesh

# B2-W heading-frame local elevation scan grid (11 longitudinal x 7 lateral = 77 points).
# Covers rear wheel overhang (-0.75 m), all 4 wheels (+/-0.33 m x, +/-0.24 m y),
# lateral clearance (+/-0.60 m), and 1.50 m forward lookahead for 5-10 cm thresholds & gravel.
SCAN_X_OFFSETS: tuple[float, ...] = (
    -0.75, -0.50, -0.30, -0.10, 0.10, 0.30, 0.50, 0.72, 0.96, 1.22, 1.50,
)
SCAN_Y_OFFSETS: tuple[float, ...] = (-0.60, -0.40, -0.20, 0.00, 0.20, 0.40, 0.60)
TERRAIN_DIM: int = len(SCAN_X_OFFSETS) * len(SCAN_Y_OFFSETS)  # 77
SCAN_CLIP: float = 0.50

# 9-point footprint around B2-W base center covering (+/-0.42, +/-0.32) m (all 4 wheels + tire radius)
_FOOTPRINT_OFFSETS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (-0.42, -0.32), (-0.42, 0.0), (-0.42, 0.32),
    (0.0, -0.32), (0.0, 0.32),
    (0.42, -0.32), (0.42, 0.0), (0.42, 0.32),
)


@dataclass
class ScanNoiseCfg:
    """Domain randomization parameters simulating realistic 3D LiDAR + dual-D435i elevation maps."""

    xy_drift_max: float = 0.04       # per-episode planar localization drift [m]
    yaw_drift_max: float = 0.04      # per-episode heading misalignment [rad]
    z_bias_max: float = 0.025        # per-episode vertical zero-offset [m]
    noise_std: float = 0.012         # per-cell Gaussian height noise [m]
    dropout_prob: float = 0.12       # cell blind-spot / occlusion dropout probability
    outlier_prob: float = 0.015      # sparse reflection / depth spike probability
    outlier_amp: float = 0.08        # max outlier spike magnitude [m]
    blur_alpha: float = 0.15         # 3x3 spatial blur blend simulating voxel grid quantization
    update_period_max: int = 4       # ZOH map refresh period range [1..4] steps (12.5..50 Hz)
    delay_steps_max: int = 3         # perception latency buffer [0..3] steps (0..60 ms)

    @classmethod
    def clean(cls) -> "ScanNoiseCfg":
        return cls(
            xy_drift_max=0.0,
            yaw_drift_max=0.0,
            z_bias_max=0.0,
            noise_std=0.0,
            dropout_prob=0.0,
            outlier_prob=0.0,
            outlier_amp=0.0,
            blur_alpha=0.0,
            update_period_max=1,
            delay_steps_max=0,
        )

    @classmethod
    def realistic(cls) -> "ScanNoiseCfg":
        """Representative real-world Unitree B2-W 32-line LiDAR + dual-D435i elevation map profile."""
        return cls(
            xy_drift_max=0.03,
            yaw_drift_max=0.025,
            z_bias_max=0.020,
            noise_std=0.012,
            dropout_prob=0.10,
            outlier_prob=0.010,
            outlier_amp=0.07,
            blur_alpha=0.15,
            update_period_max=3,
            delay_steps_max=2,
        )


class HeightfieldTerrain:
    """Regular-grid triangle-mesh terrain with exact GPU barycentric height & noisy LiDAR scan queries."""

    def __init__(
        self,
        z_grid: np.ndarray,
        x_min: float,
        y_min: float,
        res: float,
        device: str = "cpu",
        sigma_smooth: float = 1.10,
        name: str = "custom",
        eval_lanes: list[tuple[str, tuple[float, float]]] | None = None,
    ):
        if torch is None:
            raise ImportError("PyTorch is required to instantiate HeightfieldTerrain.")
        z_np = np.asarray(z_grid, dtype=np.float32)
        assert z_np.ndim == 2, f"Expected 2D heightfield (Ny, Nx), got {z_np.shape}"
        self.name = str(name)
        self.ny, self.nx = int(z_np.shape[0]), int(z_np.shape[1])
        self.x_min = float(x_min)
        self.y_min = float(y_min)
        self.res = float(res)
        self.x_max = self.x_min + (self.nx - 1) * self.res
        self.y_max = self.y_min + (self.ny - 1) * self.res
        self.sigma_smooth = float(sigma_smooth)
        self.device = str(device)
        self.eval_lanes = list(eval_lanes) if eval_lanes is not None else []

        self._z_np = z_np.copy()
        if self.sigma_smooth > 0.0 and float(np.ptp(z_np)) > 0.0:
            z_sm_np = scipy.ndimage.gaussian_filter(
                z_np, sigma=self.sigma_smooth / self.res, mode="nearest"
            ).astype(np.float32)
        else:
            z_sm_np = z_np.copy()
        self._z_smooth_np = z_sm_np

        self.z = torch.from_numpy(self._z_np).to(device=self.device, dtype=torch.float32)
        self.z_smooth = torch.from_numpy(self._z_smooth_np).to(device=self.device, dtype=torch.float32)

        # Precompute heading-frame scan offsets (TERRAIN_DIM=77, 2) with (nx_s=11, ny_s=7) ij ordering
        self._scan_nx = len(SCAN_X_OFFSETS)
        self._scan_ny = len(SCAN_Y_OFFSETS)
        gx, gy = np.meshgrid(
            np.asarray(SCAN_X_OFFSETS, dtype=np.float32),
            np.asarray(SCAN_Y_OFFSETS, dtype=np.float32),
            indexing="ij",
        )
        self.scan_offsets = torch.from_numpy(np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)).to(
            device=self.device, dtype=torch.float32
        )
        self.footprint_offsets = torch.tensor(_FOOTPRINT_OFFSETS, dtype=torch.float32, device=self.device)
        self.terrain_dim = TERRAIN_DIM
        self.scan_clip = SCAN_CLIP

    def to(self, device: str) -> "HeightfieldTerrain":
        self.device = str(device)
        self.z = self.z.to(device=self.device)
        self.z_smooth = self.z_smooth.to(device=self.device)
        self.scan_offsets = self.scan_offsets.to(device=self.device)
        self.footprint_offsets = self.footprint_offsets.to(device=self.device)
        return self

    def in_bounds(self, xy: _torch.Tensor, margin: float = 2.5) -> _torch.Tensor:
        x, y = xy[..., 0], xy[..., 1]
        return (
            (x >= self.x_min + margin)
            & (x <= self.x_max - margin)
            & (y >= self.y_min + margin)
            & (y <= self.y_max - margin)
        )

    def height(self, xy: _torch.Tensor) -> _torch.Tensor:
        """Exact barycentric height on the triangle mesh split (i00, i10, i11) & (i00, i11, i01).

        Args:
            xy: (..., 2) world x, y coordinates [m]
        Returns:
            z: (...,) exact surface height [m], piecewise differentiable w.r.t. xy
        """
        fx = ((xy[..., 0] - self.x_min) / self.res).clamp(0.0, float(self.nx - 1) - 1e-4)
        fy = ((xy[..., 1] - self.y_min) / self.res).clamp(0.0, float(self.ny - 1) - 1e-4)
        ix = fx.long()
        iy = fy.long()
        u = fx - ix.to(fx.dtype)
        v = fy - iy.to(fy.dtype)

        z00 = self.z[iy, ix]
        z10 = self.z[iy, ix + 1]
        z01 = self.z[iy + 1, ix]
        z11 = self.z[iy + 1, ix + 1]

        # Lower-right triangle (u >= v): vertices (0,0), (1,0), (1,1)
        z_lo = z00 + u * (z10 - z00) + v * (z11 - z10)
        # Upper-left triangle (u < v): vertices (0,0), (1,1), (0,1)
        z_hi = z00 + u * (z11 - z01) + v * (z01 - z00)
        return torch.where(u >= v, z_lo, z_hi)

    def smooth_height(self, xy: _torch.Tensor) -> _torch.Tensor:
        """Low-pass Gaussian-filtered terrain elevation (...,) for active-suspension height target."""
        fx = ((xy[..., 0] - self.x_min) / self.res).clamp(0.0, float(self.nx - 1) - 1e-4)
        fy = ((xy[..., 1] - self.y_min) / self.res).clamp(0.0, float(self.ny - 1) - 1e-4)
        ix = fx.long()
        iy = fy.long()
        u = fx - ix.to(fx.dtype)
        v = fy - iy.to(fy.dtype)

        z00 = self.z_smooth[iy, ix]
        z10 = self.z_smooth[iy, ix + 1]
        z01 = self.z_smooth[iy + 1, ix]
        z11 = self.z_smooth[iy + 1, ix + 1]
        return (1.0 - u) * (1.0 - v) * z00 + u * (1.0 - v) * z10 + (1.0 - u) * v * z01 + u * v * z11

    def max_footprint_height(self, xy: _torch.Tensor) -> _torch.Tensor:
        """Maximum terrain height under the B2-W 4-wheel footprint (+/-0.42, +/-0.32 m) around `xy`."""
        pts = xy.unsqueeze(-2) + self.footprint_offsets  # (..., 9, 2)
        return self.height(pts).amax(dim=-1)

    def relief(self, p: _torch.Tensor, R: _torch.Tensor) -> _torch.Tensor:
        """Clean privileged heading-frame local elevation profile relative to ground beneath base center.

        Args:
            p: (..., 3) world root position
            R: (..., 3, 3) world root rotation matrix
        Returns:
            relief: (..., 77) relative terrain heights [m], clipped to [-0.50, 0.50], zero on flat ground
        """
        H = yaw_mat(R)  # (..., 3, 3)
        H2 = H[..., :2, :2]  # (..., 2, 2)
        rot_off = torch.einsum("...ij,mj->...mi", H2, self.scan_offsets)
        pts = p[..., :2].unsqueeze(-2) + rot_off
        h_samples = self.height(pts)  # (..., 77)
        h_center = self.height(p[..., :2]).unsqueeze(-1)  # (..., 1)
        return (h_samples - h_center).clamp(-self.scan_clip, self.scan_clip)

    def relief_noisy(
        self,
        p: _torch.Tensor,
        R: _torch.Tensor,
        xy_drift: _torch.Tensor | tuple[float, float] | None = None,
        yaw_drift: _torch.Tensor | float | None = None,
        z_bias: _torch.Tensor | float | None = None,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        outlier_prob: float = 0.0,
        outlier_amp: float = 0.08,
        blur_alpha: float = 0.0,
    ) -> _torch.Tensor:
        """Realistic degraded LiDAR + dual-D435i heading-frame elevation scan.

        Simulates odometry localization drift (`xy_drift`, `yaw_drift`), elevation-map vertical
        zero-offset (`z_bias`), voxel spatial smoothing (`blur_alpha`), per-cell Gaussian noise
        (`noise_std`), sparse reflection spikes (`outlier_prob`, `outlier_amp`), and blind-spot
        cell dropouts (`dropout_prob`). Matches `relief(p, R)` identically when all degradations are 0/None.

        Args:
            p: (..., 3) world root position
            R: (..., 3, 3) world root rotation matrix
            xy_drift: optional (..., 2) or (2,) world-frame planar map drift [m]
            yaw_drift: optional (...,) or scalar heading misalignment [rad]
            z_bias: optional (...,) or scalar vertical map zero-bias [m]
            noise_std: per-cell Gaussian height noise std [m]
            dropout_prob: probability of dropping a cell to 0.0
            outlier_prob: probability of adding a uniform [-outlier_amp, +outlier_amp] spike
            outlier_amp: outlier spike amplitude [m]
            blur_alpha: 3x3 spatial blur blend factor in [0, 1]
        Returns:
            scan: (..., 77) degraded relative heights [m], clipped to [-0.50, 0.50]
        """
        dev, dt = p.device, p.dtype
        H = yaw_mat(R)
        H2 = H[..., :2, :2]  # (..., 2, 2)

        if yaw_drift is not None:
            yd = torch.as_tensor(yaw_drift, device=dev, dtype=dt)
            if yd.ndim > 0 and yd.shape[-1] == 1 and yd.ndim > p.ndim - 1:
                yd = yd.squeeze(-1)
            cy, sy = torch.cos(yd), torch.sin(yd)
            D2 = torch.stack((cy, -sy, sy, cy), dim=-1).reshape(yd.shape + (2, 2))
            H2 = H2 @ D2

        rot_off = torch.einsum("...ij,mj->...mi", H2, self.scan_offsets)
        base_xy = p[..., :2]
        if xy_drift is not None:
            xyd = torch.as_tensor(xy_drift, device=dev, dtype=dt)
            query_xy = base_xy + xyd
        else:
            query_xy = base_xy

        pts = query_xy.unsqueeze(-2) + rot_off
        h_samples = self.height(pts)
        h_center = self.height(base_xy).unsqueeze(-1)
        rel = h_samples - h_center

        if z_bias is not None:
            zb = torch.as_tensor(z_bias, device=dev, dtype=dt)
            if zb.ndim > 0 and zb.ndim < rel.ndim and not (zb.ndim >= 2 and zb.shape[-1] == 1):
                zb = zb.unsqueeze(-1)
            rel = rel + zb

        if blur_alpha > 0.0:
            a_b = float(max(0.0, min(1.0, blur_alpha)))
            grid = rel.reshape(-1, 1, self._scan_nx, self._scan_ny)
            padded = F.pad(grid, (1, 1, 1, 1), mode="replicate")
            blurred = F.avg_pool2d(padded, kernel_size=3, stride=1).reshape_as(rel)
            rel = (1.0 - a_b) * rel + a_b * blurred

        if noise_std > 0.0:
            rel = rel + torch.randn_like(rel) * float(noise_std)

        if outlier_prob > 0.0 and outlier_amp > 0.0:
            omask = torch.rand_like(rel) < float(outlier_prob)
            spikes = (2.0 * torch.rand_like(rel) - 1.0) * float(outlier_amp)
            rel = torch.where(omask, rel + spikes, rel)

        if dropout_prob > 0.0:
            dmask = torch.rand_like(rel) < float(dropout_prob)
            rel = torch.where(dmask, torch.zeros_like(rel), rel)

        return rel.clamp(-self.scan_clip, self.scan_clip)

    def to_trimesh(self) -> _trimesh.Trimesh:
        """Build a trimesh matching `height(xy)` triangle-for-triangle with elevation + grid vertex colors."""
        import trimesh

        xs = self.x_min + np.arange(self.nx, dtype=np.float32) * self.res
        ys = self.y_min + np.arange(self.ny, dtype=np.float32) * self.res
        xx, yy = np.meshgrid(xs, ys, indexing="xy")  # (Ny, Nx)
        verts = np.stack((xx, yy, self._z_np), axis=-1).reshape(-1, 3)

        iy, ix = np.meshgrid(
            np.arange(self.ny - 1, dtype=np.int64),
            np.arange(self.nx - 1, dtype=np.int64),
            indexing="ij",
        )
        i00 = iy * self.nx + ix
        i10 = i00 + 1
        i01 = i00 + self.nx
        i11 = i01 + 1
        f1 = np.stack((i00, i10, i11), axis=-1).reshape(-1, 3)
        f2 = np.stack((i00, i11, i01), axis=-1).reshape(-1, 3)
        faces = np.concatenate((f1, f2), axis=0)

        # Linear-space high-contrast topographic palette + 2 cm contours + 0.5/1.0 m world grid
        z_scale = max(float(np.abs(self._z_np).max()), 0.06)
        t = np.clip(self._z_np / z_scale, -1.0, 1.0)
        c_low = np.array([18.0, 46.0, 88.0], dtype=np.float32)   # cool steel-blue troughs
        c_mid = np.array([48.0, 54.0, 62.0], dtype=np.float32)   # matte charcoal-slate flat ground
        c_hi = np.array([178.0, 80.0, 26.0], dtype=np.float32)   # warm terracotta-amber crests
        rgb = np.where(
            t[..., None] >= 0.0,
            c_mid + t[..., None] * (c_hi - c_mid),
            c_mid + (-t[..., None]) * (c_low - c_mid),
        )
        contour_step = 0.02
        z_mod = np.abs(((self._z_np + 0.5 * contour_step) % contour_step) - 0.5 * contour_step)
        on_contour = (np.abs(self._z_np) > 0.005) & (z_mod < 0.0022)
        rgb[on_contour] *= 0.72
        minor_half = max(0.55 * self.res, 0.020)
        major_half = max(0.75 * self.res, 0.030)
        gx_minor = np.abs((xx * 2.0) - np.round(xx * 2.0)) * 0.5
        gy_minor = np.abs((yy * 2.0) - np.round(yy * 2.0)) * 0.5
        on_minor = (gx_minor < minor_half) | (gy_minor < minor_half)
        gx_major = np.abs(xx - np.round(xx))
        gy_major = np.abs(yy - np.round(yy))
        on_major = (gx_major < major_half) | (gy_major < major_half)
        rgb[on_minor] *= 0.72
        rgb[on_major] *= 0.45
        rgba = np.concatenate(
            (np.clip(rgb, 0, 255).astype(np.uint8), np.full((self.ny, self.nx, 1), 255, dtype=np.uint8)),
            axis=-1,
        )

        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.visual.vertex_colors = rgba.reshape(-1, 4)
        return mesh

    def describe(self) -> str:
        z_min = float(self._z_np.min())
        z_max = float(self._z_np.max())
        z_std = float(self._z_np.std())
        return (
            f"HeightfieldTerrain(name={self.name}, size=({self.x_max - self.x_min:.1f}x{self.y_max - self.y_min:.1f}m), "
            f"res={self.res:.3f}m, grid={self.nx}x{self.ny}, z=[{z_min:+.3f}, {z_max:+.3f}]m, std={z_std:.3f}m, "
            f"sigma_smooth={self.sigma_smooth:.2f}m, relief_dim={self.terrain_dim})"
        )


# ---------------------------------------------------------------------------
# Pure-NumPy terrain primitives & deterministic grid builders (shared 1:1 with MuJoCo)
# ---------------------------------------------------------------------------


def _smoothstep_cos(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return (0.5 * (1.0 - np.cos(math.pi * u))).astype(np.float32)


def _raised_cosine_bumps(
    coord: np.ndarray,
    centers: np.ndarray,
    height: float,
    half_width: float,
) -> np.ndarray:
    out = np.zeros_like(coord, dtype=np.float32)
    for c in centers:
        d = np.abs(coord - float(c))
        m = d < half_width
        out[m] = np.maximum(out[m], 0.5 * height * (1.0 + np.cos(math.pi * d[m] / half_width)))
    return out


def _trapezoid_thresholds(
    coord: np.ndarray,
    centers: list[float] | np.ndarray,
    heights: list[float] | np.ndarray | float,
    top_width: float = 0.25,
    bevel: float = 0.06,
) -> np.ndarray:
    """Sharp trapezoidal thresholds/curbs with flat top `top_width` and linear `bevel` edges."""
    out = np.zeros_like(coord, dtype=np.float32)
    ht = 0.5 * float(top_width)
    bv = max(float(bevel), 1e-4)
    if np.ndim(heights) == 0:
        h_list = [float(heights)] * len(centers)
    else:
        h_list = [float(h) for h in heights]
    for c, h in zip(centers, h_list):
        d = np.abs(coord - float(c))
        prof = np.clip(1.0 - np.maximum(d - ht, 0.0) / bv, 0.0, 1.0) * h
        out = np.maximum(out, prof.astype(np.float32))
    return out


def _box_plateau(
    xx: np.ndarray,
    yy: np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    height: float,
    bevel: float = 0.06,
) -> np.ndarray:
    """Rectangular raised step/platform with beveled edges."""
    bv = max(float(bevel), 1e-4)
    wx = np.clip(np.minimum((xx - x0) / bv, (x1 - xx) / bv), 0.0, 1.0)
    wy = np.clip(np.minimum((yy - y0) / bv, (y1 - yy) / bv), 0.0, 1.0)
    return (float(height) * np.minimum(wx, wy)).astype(np.float32)


def _tile_weights_1d(coords: np.ndarray, edges: np.ndarray, blend: float) -> list[np.ndarray]:
    """C1 partition-of-unity 1D weights for contiguous tiles defined by `edges`."""
    n_tiles = len(edges) - 1
    ws = []
    hb = 0.5 * blend
    for i in range(n_tiles):
        lo, hi = float(edges[i]), float(edges[i + 1])
        w = np.ones_like(coords, dtype=np.float32)
        if i > 0:
            w *= _smoothstep_cos((coords - (lo - hb)) / blend)
        if i < n_tiles - 1:
            w *= _smoothstep_cos(((hi + hb) - coords) / blend)
        ws.append(w)
    w_sum = np.maximum(sum(ws), 1e-6)
    return [w / w_sum for w in ws]


def make_mixed_b2w_grid(
    scale: float = 1.0,
    seed: int = 0,
    size: float = 80.0,
    res: float = 0.04,
) -> tuple[np.ndarray, float, float, float, list[tuple[str, tuple[float, float]]]]:
    """Build 80x80 m, res=0.04 m, 5x5=25 C1-blended training heightfield for Unitree B2-W.

    Tile mix (25 tiles):
      - flat (2): clean flat cruise & regression
      - thresholds (5): 5-10 cm sharp trapezoidal thresholds (orthogonal & 45-deg oblique, single & double)
      - gravel (4): high-frequency gravel/stones (corr=0.18-0.35 m, amp=2.5-5.5 cm)
      - bumps (3): 5-11 cm raised-cosine speed bumps
      - moguls (3): asymmetric checkerboard moguls
      - low_steps (3): 5-10 cm raised rectangular platforms/curbs
      - waves (3): undulating sine waves (+ cross-wave coupling)
      - slopes (2): 6-12 deg C1 ramps & ridges
    """
    rng = np.random.default_rng(seed)
    half = 0.5 * float(size)
    n = int(round(size / res)) + 1
    xs = -half + np.arange(n, dtype=np.float32) * res
    ys = -half + np.arange(n, dtype=np.float32) * res

    edges = np.linspace(-half, half, 6, dtype=np.float32)  # 5x5 tiles of 16 m each
    wx_list = _tile_weights_1d(xs, edges, blend=1.6)
    wy_list = _tile_weights_1d(ys, edges, blend=1.6)

    tile_types = [
        "flat", "thresholds", "gravel", "bumps", "moguls",
        "low_steps", "waves", "thresholds", "gravel", "slopes",
        "bumps", "thresholds", "flat", "moguls", "low_steps",
        "gravel", "waves", "thresholds", "bumps", "gravel",
        "slopes", "low_steps", "moguls", "thresholds", "waves",
    ]
    assert len(tile_types) == 25
    rng.shuffle(tile_types)

    z_total = np.zeros((n, n), dtype=np.float32)
    for idx, ttype in enumerate(tile_types):
        r, c = divmod(idx, 5)
        wy = wy_list[r]
        wx = wx_list[c]
        ry = np.flatnonzero(wy > 1e-6)
        rx = np.flatnonzero(wx > 1e-6)
        r0, r1 = int(ry[0]), int(ry[-1]) + 1
        c0, c1 = int(rx[0]), int(rx[-1]) + 1
        xx, yy = np.meshgrid(xs[c0:c1], ys[r0:r1], indexing="xy")
        w2d = wy[r0:r1, None] * wx[None, c0:c1]
        xc = 0.5 * float(edges[c] + edges[c + 1])
        yc = 0.5 * float(edges[r] + edges[r + 1])

        if ttype == "flat":
            zt = np.zeros_like(xx, dtype=np.float32)
        elif ttype == "thresholds":
            # 5-10 cm sharp trapezoidal thresholds, orthogonal & 45-deg oblique, single & double pairs
            ang = float(rng.choice([0.0, 0.5 * math.pi, 0.25 * math.pi, -0.25 * math.pi]))
            proj = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            spacing = float(rng.uniform(2.2, 3.2))
            double_pair = bool(rng.random() < 0.45)
            base_centers = np.arange(-12.0, 12.1, spacing, dtype=np.float32) + float(rng.uniform(-0.4, 0.4))
            centers: list[float] = []
            heights: list[float] = []
            for bc in base_centers:
                h_t = float(rng.uniform(0.050, 0.100))
                centers.append(float(bc))
                heights.append(h_t)
                if double_pair:
                    centers.append(float(bc) + float(rng.uniform(0.75, 1.05)))
                    heights.append(float(rng.uniform(0.050, 0.095)))
            top_w = float(rng.uniform(0.18, 0.34))
            bevel = float(rng.uniform(0.045, 0.075))
            zt = _trapezoid_thresholds(proj, centers, heights, top_width=top_w, bevel=bevel)
        elif ttype == "gravel":
            # High-frequency gravel/stones: corr=0.18-0.35 m, amp=2.5-5.5 cm
            raw = rng.standard_normal(xx.shape).astype(np.float32)
            corr_m = float(rng.uniform(0.18, 0.35))
            sm = scipy.ndimage.gaussian_filter(raw, sigma=corr_m / res, mode="reflect")
            std = max(float(sm.std()), 1e-6)
            target_amp = float(rng.uniform(0.025, 0.055))
            zt = np.clip((sm / (2.2 * std)) * target_amp, -target_amp * 1.35, target_amp * 1.35).astype(np.float32)
            # Subtle secondary pebble texture (~0.10 m) for realistic tire chatter
            peb = scipy.ndimage.gaussian_filter(
                rng.standard_normal(xx.shape).astype(np.float32), sigma=0.10 / res, mode="reflect"
            )
            peb_std = max(float(peb.std()), 1e-6)
            zt += np.clip((peb / (2.5 * peb_std)) * (0.28 * target_amp), -0.015, 0.015).astype(np.float32)
        elif ttype == "bumps":
            h_bump = float(rng.uniform(0.050, 0.110))
            half_w = float(rng.uniform(0.24, 0.42))
            spacing = float(rng.uniform(1.8, 2.8))
            ang = float(rng.choice([0.0, 0.5 * math.pi, 0.25 * math.pi, -0.25 * math.pi]))
            proj = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            centers = np.arange(-12.0, 12.1, spacing, dtype=np.float32) + float(rng.uniform(0.0, spacing))
            zt = _raised_cosine_bumps(proj, centers, height=h_bump, half_width=half_w)
        elif ttype == "moguls":
            amp = float(rng.uniform(0.045, 0.075))
            lx = float(rng.uniform(1.6, 2.4))
            ly = float(rng.uniform(1.0, 1.5))
            ang = float(rng.uniform(0.0, math.pi))
            u = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            v = -(xx - xc) * math.sin(ang) + (yy - yc) * math.cos(ang)
            zt = (amp * np.sin(2.0 * math.pi * u / lx) * np.cos(2.0 * math.pi * v / ly)).astype(np.float32)
        elif ttype == "low_steps":
            # 5-10 cm raised rectangular platforms & curbs with beveled risers
            zt = np.zeros_like(xx, dtype=np.float32)
            n_plat = int(rng.integers(5, 9))
            for _ in range(n_plat):
                px = xc + float(rng.uniform(-6.0, 6.0))
                py = yc + float(rng.uniform(-6.0, 6.0))
                hw = float(rng.uniform(0.9, 2.2))
                hl = float(rng.uniform(0.9, 2.2))
                h_step = float(rng.uniform(0.050, 0.100))
                plat = _box_plateau(xx, yy, px - hw, px + hw, py - hl, py + hl, h_step, bevel=0.06)
                zt = np.maximum(zt, plat)
        elif ttype == "waves":
            amp = float(rng.uniform(0.045, 0.085))
            lam = float(rng.uniform(1.8, 3.2))
            ang = float(rng.uniform(0.0, math.pi))
            proj = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            zt = (amp * np.sin(2.0 * math.pi * proj / lam + phase)).astype(np.float32)
            if rng.random() < 0.55:
                proj2 = -(xx - xc) * math.sin(ang) + (yy - yc) * math.cos(ang)
                zt += (0.45 * amp * np.sin(2.0 * math.pi * proj2 / (lam * 0.9) + 0.7)).astype(np.float32)
        elif ttype == "slopes":
            # 6-12 deg C1 ramps/ridges: max slope = amp_h * (2*pi/12) in [0.105, 0.213] rad (~6-12 deg)
            ang = float(rng.uniform(0.0, math.pi))
            u = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            v = -(xx - xc) * math.sin(ang) + (yy - yc) * math.cos(ang)
            amp_h = float(rng.uniform(0.20, 0.40))
            zt = (amp_h * np.sin(2.0 * math.pi * u / 12.0) + 0.06 * np.sin(2.0 * math.pi * v / 10.0)).astype(
                np.float32
            )
        else:
            raise ValueError(f"Unknown tile type: {ttype}")

        z_total[r0:r1, c0:c1] += w2d * zt

    z_total *= float(scale)
    return z_total, -half, -half, float(res), []


def make_eval_b2w_grid(
    scale: float = 1.0,
    res: float = 0.03,
) -> tuple[np.ndarray, float, float, float, list[tuple[str, tuple[float, float]]]]:
    """Deterministic 7-lane B2-W evaluation terrain (`res=0.03 m`, lanes at y = -18..+18 m).

    Lanes (all start on a clean flat pad at x=0 and travel along +X):
      0. y = -18.0 m : flat_cruise        (flat dynamic cruise/turn)
      1. y = -12.0 m : thresholds_5_10cm  (3 thresholds: 5.0, 7.5, 10.0 cm @ x=2.0, 4.5, 7.0 m, top=0.25m, bevel=6cm)
      2. y =  -6.0 m : oblique_thresholds (45-deg oblique 6.0 cm @ x=2.4 m & -45-deg 8.0 cm @ x=5.4 m)
      3. y =   0.0 m : gravel_rough       (high-freq gravel/sand-rock rough, corr=0.22 m, amp=4.0 cm)
      4. y =  +6.0 m : speed_bumps        (4 raised-cosine bumps H=7.0 cm, half_w=0.32 m @ x=2.0, 4.0, 6.0, 8.0 m)
      5. y = +12.0 m : asym_moguls        (asymmetric checkerboard moguls A=5.5 cm, lx=2.0 m, ly=1.1 m)
      6. y = +18.0 m : turn_and_threshold (flat pivot pad -> 6.5 cm @ x=2.4 & 8.5 cm @ x=4.8 + slalom rough)
    """
    x_min, x_max = -4.0, 16.0
    y_min, y_max = -22.0, 22.0
    nx = int(round((x_max - x_min) / res)) + 1
    ny = int(round((y_max - y_min) / res)) + 1
    xs = x_min + np.arange(nx, dtype=np.float32) * res
    ys = y_min + np.arange(ny, dtype=np.float32) * res
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    z = np.zeros((ny, nx), dtype=np.float32)

    def lane_mask(y_center: float, half_w: float = 2.4, fade: float = 0.5) -> np.ndarray:
        d = np.abs(yy - y_center)
        return _smoothstep_cos((half_w + fade - d) / fade)

    # Lane 0 (y = -18.0): flat_cruise (z = 0)

    # Lane 1 (y = -12.0): thresholds_5_10cm (5 cm, 7.5 cm, 10 cm @ x=2.0, 4.5, 7.0 m, top=0.25 m, bevel=0.06 m)
    z1 = _trapezoid_thresholds(
        xx, centers=[2.0, 4.5, 7.0], heights=[0.050, 0.075, 0.100], top_width=0.25, bevel=0.06
    )
    z += lane_mask(-12.0) * z1

    # Lane 2 (y = -6.0): oblique_thresholds (45-deg oblique 6 cm & 8 cm thresholds)
    inv_sqrt2 = math.sqrt(0.5)
    proj_p45 = (xx - 2.4) * inv_sqrt2 + (yy - (-6.0)) * inv_sqrt2
    proj_m45 = (xx - 5.4) * inv_sqrt2 - (yy - (-6.0)) * inv_sqrt2
    z2a = _trapezoid_thresholds(proj_p45, centers=[0.0], heights=[0.060], top_width=0.25, bevel=0.06)
    z2b = _trapezoid_thresholds(proj_m45, centers=[0.0], heights=[0.080], top_width=0.25, bevel=0.06)
    z2 = np.maximum(z2a, z2b) * _smoothstep_cos((xx - 0.7) / 0.3)
    z += lane_mask(-6.0) * z2

    # Lane 3 (y = 0.0): gravel_rough (deterministic high-freq gravel/sand-rock rough, corr=0.22 m, amp=4.0 cm)
    rng3 = np.random.default_rng(202603)
    raw3 = rng3.standard_normal((ny, nx)).astype(np.float32)
    sm3 = scipy.ndimage.gaussian_filter(raw3, sigma=0.22 / res, mode="reflect")
    sm3 = np.clip((sm3 / (2.2 * max(float(sm3.std()), 1e-6))) * 0.040, -0.055, 0.055).astype(np.float32)
    ramp3 = _smoothstep_cos((xx - 0.8) / 0.6)
    z += lane_mask(0.0) * (sm3 * ramp3)

    # Lane 4 (y = +6.0): speed_bumps (4 raised-cosine bumps H=7.0 cm, half_w=0.32 m)
    z4 = _raised_cosine_bumps(
        xx, np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32), height=0.070, half_width=0.32
    )
    z += lane_mask(6.0) * z4

    # Lane 5 (y = +12.0): asym_moguls (asymmetric checkerboard moguls A=5.5 cm)
    ramp5 = _smoothstep_cos((xx - 0.8) / 0.6)
    z5 = (
        0.055
        * np.sin(2.0 * math.pi * (xx - 0.8) / 2.0)
        * np.cos(2.0 * math.pi * (yy - 12.0) / 1.1)
        * ramp5
    ).astype(np.float32)
    z += lane_mask(12.0) * z5

    # Lane 6 (y = +18.0): turn_and_threshold (flat pivot pad -> 6.5 cm & 8.5 cm thresholds + slalom rough)
    z6_thr = _trapezoid_thresholds(
        xx, centers=[2.4, 4.8], heights=[0.065, 0.085], top_width=0.25, bevel=0.06
    )
    rng6 = np.random.default_rng(202606)
    raw6 = rng6.standard_normal((ny, nx)).astype(np.float32)
    sm6 = scipy.ndimage.gaussian_filter(raw6, sigma=0.45 / res, mode="reflect")
    sm6 = np.clip((sm6 / (2.2 * max(float(sm6.std()), 1e-6))) * 0.032, -0.045, 0.045).astype(np.float32)
    z6 = z6_thr + sm6 * _smoothstep_cos((xx - 5.6) / 0.8)
    z += lane_mask(18.0) * z6

    z *= float(scale)
    eval_lanes: list[tuple[str, tuple[float, float]]] = [
        ("flat_cruise", (0.0, -18.0)),
        ("thresholds_5_10cm", (0.0, -12.0)),
        ("oblique_thresholds", (0.0, -6.0)),
        ("gravel_rough", (0.0, 0.0)),
        ("speed_bumps", (0.0, 6.0)),
        ("asym_moguls", (0.0, 12.0)),
        ("turn_and_threshold", (0.0, 18.0)),
    ]
    return z, x_min, y_min, float(res), eval_lanes


def make_playground_diversity_grid(
    scale: float = 1.0,
    res: float = 0.03,
) -> tuple[np.ndarray, float, float, float, list[tuple[str, tuple[float, float]]]]:
    """MuJoCo-Playground-inspired 5-lane diversity validation terrain (`res=0.03 m`, y = -12..+12 m).

    Lanes (all start on a clean flat pad at x=0 and travel along +X):
      0. y = -12.0 m : steps_updown         (steps up/down 6 cm -> 9 cm -> 0 cm -> 7.5 cm -> 0 cm)
      1. y =  -6.0 m : gravel_ramp_9deg     (9-deg uphill/downhill ramp overlaid with 2.5 cm gravel)
      2. y =   0.0 m : discrete_bumps       (staggered discrete 2D stepping bumps H=6.5-8.5 cm)
      3. y =  +6.0 m : double_oblique_curbs (pairs of closely spaced oblique curbs H=6.5 & 8.0 cm)
      4. y = +12.0 m : compound_waves_bumps (undulating sine waves A=5.0 cm + 5.5 cm speed bumps)
    """
    x_min, x_max = -4.0, 16.0
    y_min, y_max = -16.0, 16.0
    nx = int(round((x_max - x_min) / res)) + 1
    ny = int(round((y_max - y_min) / res)) + 1
    xs = x_min + np.arange(nx, dtype=np.float32) * res
    ys = y_min + np.arange(ny, dtype=np.float32) * res
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    z = np.zeros((ny, nx), dtype=np.float32)

    def lane_mask(y_center: float, half_w: float = 2.4, fade: float = 0.5) -> np.ndarray:
        d = np.abs(yy - y_center)
        return _smoothstep_cos((half_w + fade - d) / fade)

    # Lane 0 (y = -12.0): steps up/down 6-9 cm
    s0a = _box_plateau(xx, yy, 1.8, 3.6, -14.8, -9.2, 0.060, bevel=0.06)
    s0b = _box_plateau(xx, yy, 3.6, 5.4, -14.8, -9.2, 0.090, bevel=0.06)
    s0c = _box_plateau(xx, yy, 6.2, 8.2, -14.8, -9.2, 0.075, bevel=0.06)
    z0 = np.maximum(np.maximum(s0a, s0b), s0c)
    z += lane_mask(-12.0) * z0

    # Lane 1 (y = -6.0): 9-deg gravel ramp (tan(9 deg) = 0.15838 -> rise 0.44 m over 2.8 m)
    slope = math.tan(math.radians(9.0))
    ramp_up = np.clip((xx - 1.6) * slope, 0.0, 2.8 * slope)
    ramp_dn = np.clip((8.8 - xx) * slope, 0.0, 2.8 * slope)
    z1_base = np.minimum(ramp_up, ramp_dn).astype(np.float32)
    # Smooth corners slightly (~0.15 m) so ramp transitions are C1-like
    z1_base = scipy.ndimage.gaussian_filter(z1_base, sigma=0.12 / res, mode="nearest").astype(np.float32)
    rng1 = np.random.default_rng(202611)
    g1 = scipy.ndimage.gaussian_filter(rng1.standard_normal((ny, nx)).astype(np.float32), sigma=0.24 / res, mode="reflect")
    g1 = np.clip((g1 / (2.2 * max(float(g1.std()), 1e-6))) * 0.025, -0.035, 0.035).astype(np.float32)
    z1 = z1_base + g1 * _smoothstep_cos((xx - 1.0) / 0.6)
    z += lane_mask(-6.0) * z1

    # Lane 2 (y = 0.0): discrete stepping bumps (staggered L/R 2D raised-cosine domes)
    z2 = np.zeros((ny, nx), dtype=np.float32)
    bump_specs = [
        (1.8, -0.28, 0.065, 0.34),
        (2.7, +0.28, 0.075, 0.34),
        (3.6, -0.25, 0.080, 0.35),
        (4.5, +0.25, 0.070, 0.34),
        (5.4, 0.00, 0.085, 0.40),
        (6.4, -0.30, 0.075, 0.34),
        (7.3, +0.30, 0.085, 0.34),
        (8.2, -0.22, 0.070, 0.34),
    ]
    for bx, by, bh, br in bump_specs:
        d = np.hypot(xx - bx, yy - by)
        m = d < br
        z2[m] = np.maximum(z2[m], (0.5 * bh * (1.0 + np.cos(math.pi * d[m] / br))).astype(np.float32))
    z += lane_mask(0.0) * z2

    # Lane 3 (y = +6.0): double oblique curbs (pairs spaced 0.90 m apart at +35 deg and -35 deg)
    c35, s35 = math.cos(math.radians(35.0)), math.sin(math.radians(35.0))
    p3a = (xx - 2.2) * c35 + (yy - 6.0) * s35
    p3b = (xx - 5.8) * c35 - (yy - 6.0) * s35
    z3a = _trapezoid_thresholds(p3a, centers=[0.0, 0.90], heights=[0.065, 0.070], top_width=0.22, bevel=0.055)
    z3b = _trapezoid_thresholds(p3b, centers=[0.0, 0.95], heights=[0.080, 0.075], top_width=0.22, bevel=0.055)
    z3 = np.maximum(z3a, z3b) * _smoothstep_cos((xx - 0.8) / 0.3)
    z += lane_mask(6.0) * z3

    # Lane 4 (y = +12.0): compound waves + bumps
    ramp4 = _smoothstep_cos((xx - 0.8) / 0.6)
    z4_w = (0.050 * np.sin(2.0 * math.pi * (xx - 0.8) / 2.6) * ramp4).astype(np.float32)
    z4_b = _raised_cosine_bumps(xx, np.array([2.2, 4.7, 7.2], dtype=np.float32), height=0.055, half_width=0.30)
    z += lane_mask(12.0) * (z4_w + z4_b)

    z *= float(scale)
    eval_lanes: list[tuple[str, tuple[float, float]]] = [
        ("steps_updown", (0.0, -12.0)),
        ("gravel_ramp_9deg", (0.0, -6.0)),
        ("discrete_bumps", (0.0, 0.0)),
        ("double_oblique_curbs", (0.0, 6.0)),
        ("compound_waves_bumps", (0.0, 12.0)),
    ]
    return z, x_min, y_min, float(res), eval_lanes


# ---------------------------------------------------------------------------
# HeightfieldTerrain factory wrappers
# ---------------------------------------------------------------------------


def build_mixed_b2w_terrain(
    device: str = "cpu",
    scale: float = 1.0,
    seed: int = 0,
    size: float = 80.0,
    res: float = 0.04,
    sigma_smooth: float = 1.10,
) -> HeightfieldTerrain:
    z, x_min, y_min, r, lanes = make_mixed_b2w_grid(scale=scale, seed=seed, size=size, res=res)
    return HeightfieldTerrain(
        z,
        x_min=x_min,
        y_min=y_min,
        res=r,
        device=device,
        sigma_smooth=sigma_smooth,
        name=f"mixed_b2w(s={scale:.2f})",
        eval_lanes=lanes,
    )


def build_eval_b2w_terrain(
    device: str = "cpu",
    scale: float = 1.0,
    res: float = 0.03,
    sigma_smooth: float = 1.10,
) -> HeightfieldTerrain:
    z, x_min, y_min, r, lanes = make_eval_b2w_grid(scale=scale, res=res)
    return HeightfieldTerrain(
        z,
        x_min=x_min,
        y_min=y_min,
        res=r,
        device=device,
        sigma_smooth=sigma_smooth,
        name=f"eval_b2w(s={scale:.2f})",
        eval_lanes=lanes,
    )


def build_playground_diversity_terrain(
    device: str = "cpu",
    scale: float = 1.0,
    res: float = 0.03,
    sigma_smooth: float = 1.10,
) -> HeightfieldTerrain:
    z, x_min, y_min, r, lanes = make_playground_diversity_grid(scale=scale, res=res)
    return HeightfieldTerrain(
        z,
        x_min=x_min,
        y_min=y_min,
        res=r,
        device=device,
        sigma_smooth=sigma_smooth,
        name=f"playground_diversity(s={scale:.2f})",
        eval_lanes=lanes,
    )


def build_terrain(
    name: str,
    device: str = "cpu",
    scale: float = 1.0,
    seed: int = 0,
    sigma_smooth: float = 1.10,
) -> HeightfieldTerrain | None:
    """Factory returning `None` for 'flat' or a B2-W `HeightfieldTerrain`."""
    key = str(name).strip().lower()
    if key in ("flat", "none", ""):
        return None
    if key == "mixed_b2w":
        return build_mixed_b2w_terrain(device=device, scale=scale, seed=seed, sigma_smooth=sigma_smooth)
    if key == "eval_b2w":
        return build_eval_b2w_terrain(device=device, scale=scale, sigma_smooth=sigma_smooth)
    if key == "playground_diversity":
        return build_playground_diversity_terrain(device=device, scale=scale, sigma_smooth=sigma_smooth)
    raise ValueError(
        f"Unknown terrain preset '{name}'. Choose from: flat, mixed_b2w, eval_b2w, playground_diversity."
    )
