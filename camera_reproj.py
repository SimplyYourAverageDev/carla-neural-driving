"""Custom Triton GPU homography reprojection: 2 wide-FOV CARLA cameras -> 3 exact LEAD rectilinear views.

LEAD's 3 front cameras (sensor_rig_config.py) are:
  - front-left : yaw=-57.5 deg, fov=60 deg, 384x384
  - front      : yaw=  0.0 deg, fov=60 deg, 384x384
  - front-right: yaw=+57.5 deg, fov=60 deg, 384x384
Spanning [-87.5, +87.5] deg (175 deg total) all at z=2.25 m.

Rendering 2 wide cameras at yaw = -43.75 deg and +43.75 deg (fov=95 deg, 640x480) drops Epic
server rendering from 46.4 ms (21.5 Hz) to 31.3 ms (31.9 Hz) and saves ~0.8 GB VRAM.
This Triton kernel reprojects both BGRA source frames into the 3 exact 384x384 rectilinear
views using Catmull-Rom bicubic sampling and feathering over the center seam. It takes about 0.74 ms on an RTX 5090
including the copies to and from the GPU.
"""

import math
import numpy as np
import torch
import triton
import triton.language as tl

WIDE_CAM_SPECS = [
    {"id": "wide_left",  "x": 0.10, "y": 0.0, "z": 2.25, "yaw": -43.75, "pitch": 0.0, "roll": 0.0, "width": 640, "height": 480, "fov": 95.0},
    {"id": "wide_right", "x": 0.10, "y": 0.0, "z": 2.25, "yaw":  43.75, "pitch": 0.0, "roll": 0.0, "width": 640, "height": 480, "fov": 95.0},
]


@triton.jit
def _cubic_w(t):
    a = -0.5  # Catmull-Rom
    at = tl.abs(t)
    w1 = ((a + 2.0) * at - (a + 3.0)) * at * at + 1.0
    w2 = ((a * at - 5.0 * a) * at + 8.0 * a) * at - 4.0 * a
    return tl.where(at <= 1.0, w1, tl.where(at < 2.0, w2, 0.0))


@triton.jit
def _sample_bicubic_bgra(src_ptr, sx, sy, ch, mask, Hs: tl.constexpr, Ws: tl.constexpr):
    ix = tl.floor(sx).to(tl.int32)
    iy = tl.floor(sy).to(tl.int32)
    fx = sx - ix.to(tl.float32)
    fy = sy - iy.to(tl.float32)

    wx0 = _cubic_w(fx + 1.0)
    wx1 = _cubic_w(fx)
    wx2 = _cubic_w(fx - 1.0)
    wx3 = _cubic_w(fx - 2.0)
    wy0 = _cubic_w(fy + 1.0)
    wy1 = _cubic_w(fy)
    wy2 = _cubic_w(fy - 1.0)
    wy3 = _cubic_w(fy - 2.0)

    x0 = tl.maximum(0, tl.minimum(Ws - 1, ix - 1))
    x1 = tl.maximum(0, tl.minimum(Ws - 1, ix))
    x2 = tl.maximum(0, tl.minimum(Ws - 1, ix + 1))
    x3 = tl.maximum(0, tl.minimum(Ws - 1, ix + 2))
    y0 = tl.maximum(0, tl.minimum(Hs - 1, iy - 1))
    y1 = tl.maximum(0, tl.minimum(Hs - 1, iy))
    y2 = tl.maximum(0, tl.minimum(Hs - 1, iy + 1))
    y3 = tl.maximum(0, tl.minimum(Hs - 1, iy + 2))

    r0 = (
        wx0 * tl.load(src_ptr + (y0 * Ws + x0) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx1 * tl.load(src_ptr + (y0 * Ws + x1) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx2 * tl.load(src_ptr + (y0 * Ws + x2) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx3 * tl.load(src_ptr + (y0 * Ws + x3) * 4 + ch, mask=mask, other=0).to(tl.float32)
    )
    r1 = (
        wx0 * tl.load(src_ptr + (y1 * Ws + x0) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx1 * tl.load(src_ptr + (y1 * Ws + x1) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx2 * tl.load(src_ptr + (y1 * Ws + x2) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx3 * tl.load(src_ptr + (y1 * Ws + x3) * 4 + ch, mask=mask, other=0).to(tl.float32)
    )
    r2 = (
        wx0 * tl.load(src_ptr + (y2 * Ws + x0) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx1 * tl.load(src_ptr + (y2 * Ws + x1) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx2 * tl.load(src_ptr + (y2 * Ws + x2) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx3 * tl.load(src_ptr + (y2 * Ws + x3) * 4 + ch, mask=mask, other=0).to(tl.float32)
    )
    r3 = (
        wx0 * tl.load(src_ptr + (y3 * Ws + x0) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx1 * tl.load(src_ptr + (y3 * Ws + x1) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx2 * tl.load(src_ptr + (y3 * Ws + x2) * 4 + ch, mask=mask, other=0).to(tl.float32)
        + wx3 * tl.load(src_ptr + (y3 * Ws + x3) * 4 + ch, mask=mask, other=0).to(tl.float32)
    )
    return wy0 * r0 + wy1 * r1 + wy2 * r2 + wy3 * r3


@triton.jit
def _reproj_bicubic_bgra_to_bgr_kernel(
    src_l_ptr,    # uint8 [Hs, Ws, 4] BGRA
    src_r_ptr,    # uint8 [Hs, Ws, 4] BGRA
    map_l_ptr,    # float32 [384, 1152, 2]
    map_r_ptr,    # float32 [384, 1152, 2]
    weight_r_ptr, # float32 [384, 1152]
    gain_l_ptr,   # float32 [3] per-channel exposure match gain for left cam
    gain_r_ptr,   # float32 [3] per-channel exposure match gain for right cam
    out_bgr_ptr,  # uint8 [384, 1152, 3] BGR
    Hs: tl.constexpr,
    Ws: tl.constexpr,
    H_out: tl.constexpr,
    W_out: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    ox = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    oy = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    px = ox[None, :]
    py = oy[:, None]
    mask = (px < W_out) & (py < H_out)
    idx = py * W_out + px

    wr = tl.load(weight_r_ptr + idx, mask=mask, other=0.0)
    wl = 1.0 - wr
    use_l = mask & (wl > 0.0)
    use_r = mask & (wr > 0.0)

    sxl = tl.load(map_l_ptr + idx * 2 + 0, mask=use_l, other=0.0)
    syl = tl.load(map_l_ptr + idx * 2 + 1, mask=use_l, other=0.0)
    sxr = tl.load(map_r_ptr + idx * 2 + 0, mask=use_r, other=0.0)
    syr = tl.load(map_r_ptr + idx * 2 + 1, mask=use_r, other=0.0)

    dst3 = idx * 3
    for ch in tl.static_range(0, 3):
        gl = tl.load(gain_l_ptr + ch)
        gr = tl.load(gain_r_ptr + ch)
        vl = _sample_bicubic_bgra(src_l_ptr, sxl, syl, ch, use_l, Hs, Ws) * gl
        vr = _sample_bicubic_bgra(src_r_ptr, sxr, syr, ch, use_r, Hs, Ws) * gr
        val = tl.maximum(0.0, tl.minimum(255.0, wl * vl + wr * vr + 0.5)).to(tl.uint8)
        tl.store(out_bgr_ptr + dst3 + ch, val, mask=mask)


def _compute_homography_map(
    target_yaws: list[float],
    target_fov: float,
    src_yaw: float,
    src_fov: float,
    ws: int,
    hs: int,
    tile: int = 384,
) -> np.ndarray:
    """Precompute exact (sx, sy) source pixel coordinates for 3 stitched [tile, 3*tile] views."""
    ft = (tile / 2.0) / math.tan(math.radians(target_fov) / 2.0)
    fs = (ws / 2.0) / math.tan(math.radians(src_fov) / 2.0)
    u = np.arange(tile, dtype=np.float64) + 0.5 - tile / 2.0
    v = np.arange(tile, dtype=np.float64) + 0.5 - tile / 2.0
    uu, vv = np.meshgrid(u, v)
    ry = uu / ft
    rz = -vv / ft

    out = np.zeros((tile, 3 * tile, 2), dtype=np.float32)
    for i, tyaw in enumerate(target_yaws):
        dy = math.radians(tyaw - src_yaw)
        c, s = math.cos(dy), math.sin(dy)
        xs = c * 1.0 - s * ry
        ys = s * 1.0 + c * ry
        zs = rz
        xs_safe = np.where(xs > 0.05, xs, 0.05)
        sx = ws / 2.0 + fs * (ys / xs_safe) - 0.5
        sy = hs / 2.0 - fs * (zs / xs_safe) - 0.5
        out[:, i * tile:(i + 1) * tile, 0] = sx.astype(np.float32)
        out[:, i * tile:(i + 1) * tile, 1] = sy.astype(np.float32)
    return out


class TwoCamToThreeReprojector:
    """GPU Triton bicubic reprojector turning 2 wide CARLA cameras into LEAD's 3 exact 384x384 BGR views."""

    def __init__(
        self,
        target_yaws: list[float] = (-57.5, 0.0, 57.5),
        target_fov: float = 60.0,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.ws = WIDE_CAM_SPECS[0]["width"]
        self.hs = WIDE_CAM_SPECS[0]["height"]
        src_fov = WIDE_CAM_SPECS[0]["fov"]

        map_l = _compute_homography_map(list(target_yaws), target_fov, WIDE_CAM_SPECS[0]["yaw"], src_fov, self.ws, self.hs)
        map_r = _compute_homography_map(list(target_yaws), target_fov, WIDE_CAM_SPECS[1]["yaw"], src_fov, self.ws, self.hs)

        # Smooth 48px cosine feather across the center of the front camera (x = 384 + 192 = 576)
        wr = np.zeros((384, 1152), dtype=np.float32)
        wr[:, 600:] = 1.0
        t = np.linspace(0.0, math.pi, 48, dtype=np.float32)
        wr[:, 552:600] = (0.5 - 0.5 * np.cos(t))[None, :]

        # Precompute integer sample coords along the center overlap strip for fast GPU exposure matching
        ov_l = map_l[:, 568:584, :].astype(np.int64)
        ov_r = map_r[:, 568:584, :].astype(np.int64)
        self.ov_l_idx = torch.from_numpy((np.clip(ov_l[..., 1], 0, self.hs - 1) * self.ws + np.clip(ov_l[..., 0], 0, self.ws - 1)).reshape(-1)).to(self.device)
        self.ov_r_idx = torch.from_numpy((np.clip(ov_r[..., 1], 0, self.hs - 1) * self.ws + np.clip(ov_r[..., 0], 0, self.ws - 1)).reshape(-1)).to(self.device)

        self.map_l_gpu = torch.from_numpy(map_l).to(self.device)
        self.map_r_gpu = torch.from_numpy(map_r).to(self.device)
        self.wr_gpu = torch.from_numpy(wr).to(self.device)

        self.src_l_gpu = torch.empty((self.hs, self.ws, 4), dtype=torch.uint8, device=self.device)
        self.src_r_gpu = torch.empty((self.hs, self.ws, 4), dtype=torch.uint8, device=self.device)
        self.out_bgr_gpu = torch.empty((384, 1152, 3), dtype=torch.uint8, device=self.device)
        self.out_bgr_pin = torch.empty((384, 1152, 3), dtype=torch.uint8, pin_memory=True)

    def reproject_to_3_bgr(self, wide_l_bgra: np.ndarray, wide_r_bgra: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reproject 2 (480, 640, 4) BGRA numpy frames into 3 (384, 384, 3) BGR views."""
        self.src_l_gpu.copy_(torch.from_numpy(wide_l_bgra), non_blocking=True)
        self.src_r_gpu.copy_(torch.from_numpy(wide_r_bgra), non_blocking=True)

        # Match exposure seamlessly on GPU using the identical-ray center overlap strip
        fl = self.src_l_gpu.view(-1, 4)[self.ov_l_idx, :3].float().mean(dim=0)
        fr = self.src_r_gpu.view(-1, 4)[self.ov_r_idx, :3].float().mean(dim=0)
        ratio = torch.sqrt((fr + 1.0) / (fl + 1.0)).clamp(0.75, 1.33)
        gain_l = ratio
        gain_r = 1.0 / ratio

        BX, BY = 32, 8
        _reproj_bicubic_bgra_to_bgr_kernel[(triton.cdiv(1152, BX), triton.cdiv(384, BY))](
            self.src_l_gpu, self.src_r_gpu, self.map_l_gpu, self.map_r_gpu, self.wr_gpu,
            gain_l, gain_r, self.out_bgr_gpu,
            Hs=self.hs, Ws=self.ws, H_out=384, W_out=1152, BLOCK_X=BX, BLOCK_Y=BY,
        )
        self.out_bgr_pin.copy_(self.out_bgr_gpu)
        arr = self.out_bgr_pin.numpy()
        return arr[:, 0:384].copy(), arr[:, 384:768].copy(), arr[:, 768:1152].copy()
