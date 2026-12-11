# SPDX-License-Identifier: MIT
"""Terrain heightfields, exact GPU barycentric queries, and noisy LiDAR elevation scans for Unitree B2-W.

Provides a single unified representation shared by:
  - Real PhysX simulation (`to_trimesh()` -> Isaac Lab `create_prim_from_mesh`)
  - Pure-NumPy grid builders (`make_mixed_b2w_grid`, `make_eval_b2w_grid`, `make_playground_diversity_grid`)
    for 1:1 MuJoCo `<hfield>` parity without requiring PyTorch
  - Exact GPU surface elevation (`height(xy)` matching triangle split -> 0 mm mismatch)
  - Low-pass Gaussian reference elevation (`smooth_height(xy)`, default `sigma_smooth=0.95 m`)
  - Clean privileged heading-frame scan (`relief(p, R)` -> 13x7 = 91 points, clipped to +/-0.50 m)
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

# B2-W heading-frame local elevation scan grid (13 longitudinal x 7 lateral = 91 points).
# Denser 12-14 cm longitudinal spacing in the front takeoff zone (+0.04..+0.68 m) and y = +/-0.24 m
# aligned directly with B2-W wheel tracks (+/-0.2375 m) for crisp 14 cm threshold & split-level sensing.
SCAN_X_OFFSETS: tuple[float, ...] = (
    -0.72, -0.48, -0.30, -0.12, 0.04, 0.18, 0.30, 0.42, 0.54, 0.68, 0.84, 1.04, 1.30,
)
SCAN_Y_OFFSETS: tuple[float, ...] = (-0.64, -0.44, -0.24, 0.00, 0.24, 0.44, 0.64)
TERRAIN_DIM: int = len(SCAN_X_OFFSETS) * len(SCAN_Y_OFFSETS)  # 91
SCAN_CLIP: float = 0.50
SIGMA_SMOOTH_DEFAULT: float = 0.95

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
        sigma_smooth: float = SIGMA_SMOOTH_DEFAULT,
        name: str = "custom",
        eval_lanes: list[tuple[str, tuple[float, float]]] | None = None,
        tile_types: list[str] | None = None,
        tile_grid_n: int = 5,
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

        # Optional tile-type metadata for terrain-aware command matching (0=other, 1=flat, 2=high_thresholds)
        self.tile_types: list[str] = list(tile_types) if tile_types is not None else []
        self._tile_grid_n = int(tile_grid_n)
        if self.tile_types and len(self.tile_types) == self._tile_grid_n * self._tile_grid_n:
            tid = []
            for tt in self.tile_types:
                if tt == "flat":
                    tid.append(1)
                elif tt == "high_thresholds":
                    tid.append(2)
                else:
                    tid.append(0)
            self._tile_id_grid: _torch.Tensor | None = torch.tensor(
                tid, dtype=torch.int64, device=self.device
            ).view(self._tile_grid_n, self._tile_grid_n)
        else:
            self._tile_id_grid = None

    def to(self, device: str) -> "HeightfieldTerrain":
        self.device = str(device)
        self.z = self.z.to(device=self.device)
        self.z_smooth = self.z_smooth.to(device=self.device)
        self.scan_offsets = self.scan_offsets.to(device=self.device)
        self.footprint_offsets = self.footprint_offsets.to(device=self.device)
        if self._tile_id_grid is not None:
            self._tile_id_grid = self._tile_id_grid.to(device=self.device)
        return self

    def tile_class_at(self, xy: _torch.Tensor) -> _torch.Tensor:
        """Return tile class IDs for `(..., 2)` world xy: 0=other, 1=flat, 2=high_thresholds."""
        if self._tile_id_grid is None:
            return torch.zeros(xy.shape[:-1], dtype=torch.int64, device=xy.device)
        n = self._tile_grid_n
        span_x = max(self.x_max - self.x_min, 1e-6)
        span_y = max(self.y_max - self.y_min, 1e-6)
        cx = (((xy[..., 0] - self.x_min) / span_x) * n).long().clamp(0, n - 1)
        ry = (((xy[..., 1] - self.y_min) / span_y) * n).long().clamp(0, n - 1)
        return self._tile_id_grid[ry, cx]

    def is_flat_tile(self, xy: _torch.Tensor) -> _torch.Tensor:
        return self.tile_class_at(xy) == 1

    def is_high_thresh_tile(self, xy: _torch.Tensor) -> _torch.Tensor:
        return self.tile_class_at(xy) == 2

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
    size: float = 72.0,
    res: float = 0.03,
    return_tiles: bool = False,
):
    """Build 72x72 m, res=0.03 m, 5x5=25 C1-blended Stage 1 V3 training heightfield for Unitree B2-W.

    Tile mix (25 tiles):
      - flat (5 / 20%): clean flat ground for 360-deg pivot-stepping & crisp fwd/bwd
      - low_thresholds_bumps (4 / 16%): 4-8 cm smooth/beveled low thresholds & speed bumps
      - high_thresholds (4 / 16%): spatial curriculum 10 -> 12 -> 14 -> 15 cm steep thresholds (top=0.25-0.35m, bevel=2.5-3.5cm)
      - split_level_gravel (4 / 16%): sustained 3-6 m L/R 6-11 cm split-level road + high-freq gravel (corr=0.20m, amp=2.5-3.5cm)
      - potholes_blocks (3 / 12%): isolated single-wheel discrete blocks & depressions (w=0.35-0.60m, h=5-11cm)
      - asym_moguls_waves (3 / 12%): 6-9 cm staggered checkerboard moguls & waves
      - ramps_gravel (2 / 8%): 7-12 deg gravel ramps
    """
    rng = np.random.default_rng(seed)
    half = 0.5 * float(size)
    n = int(round(size / res)) + 1
    xs = -half + np.arange(n, dtype=np.float32) * res
    ys = -half + np.arange(n, dtype=np.float32) * res

    edges = np.linspace(-half, half, 6, dtype=np.float32)  # 5x5 tiles of 14.4 m each
    wx_list = _tile_weights_1d(xs, edges, blend=1.4)
    wy_list = _tile_weights_1d(ys, edges, blend=1.4)

    tile_types = [
        "flat", "flat", "flat", "flat", "flat",
        "low_thresholds_bumps", "low_thresholds_bumps", "low_thresholds_bumps", "low_thresholds_bumps",
        "high_thresholds", "high_thresholds", "high_thresholds", "high_thresholds",
        "split_level_gravel", "split_level_gravel", "split_level_gravel", "split_level_gravel",
        "potholes_blocks", "potholes_blocks", "potholes_blocks",
        "asym_moguls_waves", "asym_moguls_waves", "asym_moguls_waves",
        "ramps_gravel", "ramps_gravel",
    ]
    assert len(tile_types) == 25
    rng.shuffle(tile_types)

    # Spatial curriculum heights across the 4 high_thresholds tiles: 10 -> 12 -> 14 -> 15 cm
    high_thresh_levels = [0.10, 0.12, 0.14, 0.15]
    high_thresh_idx = 0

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
        elif ttype == "low_thresholds_bumps":
            # 4-8 cm smooth/beveled low thresholds & raised-cosine speed bumps
            ang = float(rng.choice([0.0, 0.5 * math.pi, 0.25 * math.pi, -0.25 * math.pi]))
            proj = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            spacing = float(rng.uniform(2.0, 2.8))
            centers = np.arange(-10.0, 10.1, spacing, dtype=np.float32) + float(rng.uniform(-0.3, 0.3))
            if rng.random() < 0.55:
                heights = [float(rng.uniform(0.040, 0.080)) for _ in centers]
                top_w = float(rng.uniform(0.18, 0.28))
                bevel = float(rng.uniform(0.045, 0.070))
                zt = _trapezoid_thresholds(proj, centers, heights, top_width=top_w, bevel=bevel)
            else:
                h_bump = float(rng.uniform(0.045, 0.080))
                half_w = float(rng.uniform(0.24, 0.38))
                zt = _raised_cosine_bumps(proj, centers, height=h_bump, half_width=half_w)
        elif ttype == "high_thresholds":
            # Spatial curriculum gradient: 10 -> 12 -> 14 -> 15 cm steep thresholds (orthogonal & oblique)
            base_h = high_thresh_levels[min(high_thresh_idx, len(high_thresh_levels) - 1)]
            high_thresh_idx += 1
            ang = float(rng.choice([0.0, 0.5 * math.pi, 0.22 * math.pi, -0.22 * math.pi]))
            proj = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            spacing = float(rng.uniform(2.6, 3.4))
            centers = np.arange(-9.5, 9.6, spacing, dtype=np.float32) + float(rng.uniform(-0.3, 0.3))
            heights = [float(np.clip(base_h + rng.uniform(-0.008, 0.008), 0.095, 0.155)) for _ in centers]
            top_w = float(rng.uniform(0.25, 0.35))
            bevel = float(rng.uniform(0.025, 0.035))
            zt = _trapezoid_thresholds(proj, centers, heights, top_width=top_w, bevel=bevel)
        elif ttype == "split_level_gravel":
            # Sustained 3-6 m L/R height differential (6-11 cm switching L-high <-> R-high) + high-freq gravel
            ang = float(rng.choice([0.0, 0.5 * math.pi]))
            u = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            v = -(xx - xc) * math.sin(ang) + (yy - yc) * math.cos(ang)
            seg_len = float(rng.uniform(3.2, 5.5))
            half_diff = 0.5 * float(rng.uniform(0.060, 0.110))
            # Alternating longitudinal segments with smooth 0.5 m transitions
            seg_sign = np.tanh(3.5 * np.sin(math.pi * u / seg_len)).astype(np.float32)
            # Smooth 0.30 m lateral transition across repeating 2.8 m lane centerlines
            v_rel = ((v + 1.4) % 2.8) - 1.4
            lat_sign = (2.0 * _smoothstep_cos((v_rel + 0.15) / 0.30) - 1.0).astype(np.float32)
            z_split = (half_diff * seg_sign * lat_sign).astype(np.float32)
            # High-freq gravel (corr=0.20 m, amp=2.5-3.5 cm)
            raw = rng.standard_normal(xx.shape).astype(np.float32)
            sm = scipy.ndimage.gaussian_filter(raw, sigma=0.20 / res, mode="reflect")
            std = max(float(sm.std()), 1e-6)
            g_amp = float(rng.uniform(0.025, 0.035))
            z_grav = np.clip((sm / (2.2 * std)) * g_amp, -g_amp * 1.35, g_amp * 1.35).astype(np.float32)
            zt = z_split + z_grav
        elif ttype == "potholes_blocks":
            # Isolated single-wheel discrete blocks & depressions (w=0.35-0.60 m, h=5-11 cm)
            zt = np.zeros_like(xx, dtype=np.float32)
            n_feat = int(rng.integers(26, 38))
            for _ in range(n_feat):
                px = xc + float(rng.uniform(-6.2, 6.2))
                py = yc + float(rng.uniform(-6.2, 6.2))
                hw = 0.5 * float(rng.uniform(0.35, 0.60))
                hl = 0.5 * float(rng.uniform(0.35, 0.60))
                h_mag = float(rng.uniform(0.050, 0.110))
                sign = 1.0 if rng.random() < 0.60 else -1.0
                feat = _box_plateau(xx, yy, px - hw, px + hw, py - hl, py + hl, h_mag, bevel=0.05)
                if sign > 0:
                    zt = np.maximum(zt, feat)
                else:
                    zt = np.minimum(zt, -feat)
        elif ttype == "asym_moguls_waves":
            # 6-9 cm staggered checkerboard moguls & waves for fluid wave suspension
            amp = float(rng.uniform(0.060, 0.090))
            lx = float(rng.uniform(1.8, 2.6))
            ly = float(rng.uniform(1.0, 1.5))
            ang = float(rng.uniform(0.0, math.pi))
            u = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            v = -(xx - xc) * math.sin(ang) + (yy - yc) * math.cos(ang)
            zt = (amp * np.sin(2.0 * math.pi * u / lx) * np.cos(2.0 * math.pi * v / ly)).astype(np.float32)
            if rng.random() < 0.50:
                zt += (0.35 * amp * np.sin(2.0 * math.pi * u / (lx * 1.4) + 0.8)).astype(np.float32)
        elif ttype == "ramps_gravel":
            # 7-12 deg C1 ramps overlaid with 2-3 cm gravel
            ang = float(rng.uniform(0.0, math.pi))
            u = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            v = -(xx - xc) * math.sin(ang) + (yy - yc) * math.cos(ang)
            amp_h = float(rng.uniform(0.24, 0.41))
            z_ramp = (amp_h * np.sin(2.0 * math.pi * u / 12.0) + 0.05 * np.sin(2.0 * math.pi * v / 10.0)).astype(
                np.float32
            )
            raw = rng.standard_normal(xx.shape).astype(np.float32)
            sm = scipy.ndimage.gaussian_filter(raw, sigma=0.22 / res, mode="reflect")
            std = max(float(sm.std()), 1e-6)
            g_amp = float(rng.uniform(0.020, 0.030))
            z_grav = np.clip((sm / (2.2 * std)) * g_amp, -0.04, 0.04).astype(np.float32)
            zt = z_ramp + z_grav
        else:
            raise ValueError(f"Unknown tile type: {ttype}")

        z_total[r0:r1, c0:c1] += w2d * zt

    z_total *= float(scale)
    if return_tiles:
        return z_total, -half, -half, float(res), [], tile_types
    return z_total, -half, -half, float(res), []


def make_eval_b2w_grid(
    scale: float = 1.0,
    res: float = 0.03,
) -> tuple[np.ndarray, float, float, float, list[tuple[str, tuple[float, float]]]]:
    """Deterministic 5-lane Stage 1 V3 B2-W evaluation terrain (`res=0.03 m`, lanes at y = -12..+12 m).

    Lanes (all start on a clean flat pad at x=0 and travel along +X):
      0. y = -12.0 m : flat_fwd_bwd   (clean flat ground: +0.75 m/s fwd -> stop -> -0.65 m/s rev -> stop)
      1. y =  -6.0 m : low_threshold  (3 low thresholds: 5.0, 5.5, 6.0 cm @ x=2.2, 4.4, 6.6 m, top=0.22m, bevel=5cm)
      2. y =   0.0 m : high_threshold (2 steep 14.0 cm thresholds @ x=2.2, 5.0 m, top=0.30m, bevel=2.5cm > R_wheel)
      3. y =  +6.0 m : asym_gravel    (alternating 8 cm L/R split-level shelves x=[1.2,4.2] & [4.6,8.0] + 2.8 cm gravel)
      4. y = +12.0 m : pivot_360      (clean flat ground: 360-deg in-place diagonal stepping pivot)
    """
    x_min, x_max = -4.0, 14.0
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

    # Lane 0 (y = -12.0): flat_fwd_bwd (z = 0)

    # Lane 1 (y = -6.0): low_threshold (5.0, 5.5, 6.0 cm @ x=2.2, 4.4, 6.6 m, top=0.22 m, bevel=0.05 m)
    z1 = _trapezoid_thresholds(
        xx, centers=[2.2, 4.4, 6.6], heights=[0.050, 0.055, 0.060], top_width=0.22, bevel=0.05
    )
    z += lane_mask(-6.0) * z1

    # Lane 2 (y = 0.0): high_threshold (2 steep 14.0 cm thresholds @ x=2.2, 5.0 m, top=0.30 m, bevel=0.025 m)
    z2 = _trapezoid_thresholds(
        xx, centers=[2.2, 5.0], heights=[0.140, 0.140], top_width=0.30, bevel=0.025
    )
    z += lane_mask(0.0) * z2

    # Lane 3 (y = +6.0): asym_gravel
    #   x in [1.2, 4.2]: left (+y) +4 cm / right (-y) -4 cm (8 cm L/R diff)
    #   x in [4.6, 8.0]: left (+y) -4 cm / right (-y) +4 cm (8 cm L/R diff)
    #   smooth lateral transition across y=6.0 over 0.30 m + high-freq gravel (corr=0.20 m, amp=2.8 cm)
    lat_s = (2.0 * _smoothstep_cos((yy - (6.0 - 0.15)) / 0.30) - 1.0).astype(np.float32)
    seg_a = _smoothstep_cos((xx - 1.05) / 0.30) * _smoothstep_cos((4.35 - xx) / 0.30)
    seg_b = _smoothstep_cos((xx - 4.45) / 0.30) * _smoothstep_cos((8.15 - xx) / 0.30)
    z3_split = (0.040 * lat_s * (seg_a - seg_b)).astype(np.float32)
    rng3 = np.random.default_rng(202603)
    raw3 = rng3.standard_normal((ny, nx)).astype(np.float32)
    sm3 = scipy.ndimage.gaussian_filter(raw3, sigma=0.20 / res, mode="reflect")
    sm3 = np.clip((sm3 / (2.2 * max(float(sm3.std()), 1e-6))) * 0.028, -0.040, 0.040).astype(np.float32)
    ramp3 = _smoothstep_cos((xx - 0.8) / 0.4)
    z += lane_mask(6.0) * (z3_split + sm3 * ramp3)

    # Lane 4 (y = +12.0): pivot_360 (z = 0)

    z *= float(scale)
    eval_lanes: list[tuple[str, tuple[float, float]]] = [
        ("flat_fwd_bwd", (0.0, -12.0)),
        ("low_threshold", (0.0, -6.0)),
        ("high_threshold", (0.0, 0.0)),
        ("asym_gravel", (0.0, 6.0)),
        ("pivot_360", (0.0, 12.0)),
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
    size: float = 72.0,
    res: float = 0.03,
    sigma_smooth: float = SIGMA_SMOOTH_DEFAULT,
) -> HeightfieldTerrain:
    z, x_min, y_min, r, lanes, tile_types = make_mixed_b2w_grid(
        scale=scale, seed=seed, size=size, res=res, return_tiles=True
    )
    return HeightfieldTerrain(
        z,
        x_min=x_min,
        y_min=y_min,
        res=r,
        device=device,
        sigma_smooth=sigma_smooth,
        name=f"mixed_b2w(s={scale:.2f})",
        eval_lanes=lanes,
        tile_types=tile_types,
        tile_grid_n=5,
    )


def build_eval_b2w_terrain(
    device: str = "cpu",
    scale: float = 1.0,
    res: float = 0.03,
    sigma_smooth: float = SIGMA_SMOOTH_DEFAULT,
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
    sigma_smooth: float = SIGMA_SMOOTH_DEFAULT,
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
    sigma_smooth: float = SIGMA_SMOOTH_DEFAULT,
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
