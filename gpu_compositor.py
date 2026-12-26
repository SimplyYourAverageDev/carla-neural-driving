"""Custom Triton GPU 1920x1080 dashboard compositor + zero-copy NV12/NVENC output.

Replaces demo.py's CPU OpenCV multiprocessing pool + 6.2 MB BGR24 ffmpeg pipe with
a GPU-resident Triton rendering pipeline:
  1. Fused bicubic 3-camera upscale (384x1152 CHW RGB -> 640x1920 BGR) + tile dividers
  2. Fused BEV semantic 12-class argmax + palette LUT + 90-deg CCW rotation -> panel
  3. Fused LiDAR Inferno colormap LUT + zero-mask + 90-deg CCW rotation -> panel
  4. Fused perspective semantic nearest-resize + 10-class argmax + LUT -> panel
  5. Fused perspective depth bilinear/area downsample + log1p + Magma LUT -> panel
  6. GPU Triton route-ribbon alpha-blend rasterizer (zero full-frame copy/addWeighted)
  7. GPU Triton SDF anti-aliased line segment & circle rasterizer (3D boxes, waypoints, BEV, radar)
  8. GPU Triton bitmap-glyph text label renderer (pre-baked OpenCV Hershey anti-aliased atlas)
  9. Tiny pinned-memory CPU HUD (536x384, ~0.3 ms) async-DMA'd to GPU
 10. Fused static-chrome alpha-composite + BGR -> NV12 (BT.601) conversion for zero-copy NVENC.
"""

import math
import cv2
import numpy as np
import torch
import triton
import triton.language as tl

W, H = 1920, 1080
TILE = 640
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX
ACCENT = (255, 200, 40)       # BGR
ROUTE_C = (240, 240, 0)       # cyan
WP_C = (40, 80, 255)
TP_C = (0, 230, 255)

BOX_CLASSES = {
    0: ("CAR", (255, 110, 30), 1.5, False),
    1: ("PED", (60, 255, 60), 1.8, False),
    2: ("LIGHT", (60, 60, 255), 0.05, True),
    3: ("STOP", (160, 160, 250), 0.05, True),
    4: ("EMERGENCY", (200, 60, 255), 1.8, False),
    5: ("OBSTACLE", (40, 220, 255), 0.8, False),
    6: ("BIKE", (60, 60, 255), 1.7, False),
}
EDGES = np.array(
    [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)],
    dtype=np.int32,
)


# ---------------------------------------------------------------------------
# Triton Kernels: Heavy Neural / Sensor Panels
# ---------------------------------------------------------------------------

@triton.jit
def _cubic_weight(t):
    """Catmull-Rom cubic kernel (a = -0.75, matching OpenCV INTER_CUBIC)."""
    a = -0.75
    at = tl.abs(t)
    w1 = ((a + 2.0) * at - (a + 3.0)) * at * at + 1.0
    w2 = ((a * at - 5.0 * a) * at + 8.0 * a) * at - 4.0 * a
    return tl.where(at <= 1.0, w1, tl.where(at < 2.0, w2, 0.0))


@triton.jit
def _bicubic_rgb_chw_to_bgr_canvas_kernel(
    rgb_ptr,      # float32 [3, H_in, W_in] in 0..255 RGB
    canvas_ptr,   # uint8   [H_canvas, W_canvas, 3] BGR
    H_in: tl.constexpr,
    W_in: tl.constexpr,
    H_out: tl.constexpr,
    W_out: tl.constexpr,
    W_canvas: tl.constexpr,
    TILE_W: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    bx = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    by = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    ox = bx[None, :]
    oy = by[:, None]
    mask = (ox < W_out) & (oy < H_out)

    sx = (ox.to(tl.float32) + 0.5) * (W_in / W_out) - 0.5
    sy = (oy.to(tl.float32) + 0.5) * (H_in / H_out) - 0.5

    ix = tl.floor(sx).to(tl.int32)
    iy = tl.floor(sy).to(tl.int32)
    fx = sx - ix.to(tl.float32)
    fy = sy - iy.to(tl.float32)

    wx0 = _cubic_weight(fx + 1.0)
    wx1 = _cubic_weight(fx)
    wx2 = _cubic_weight(fx - 1.0)
    wx3 = _cubic_weight(fx - 2.0)

    wy0 = _cubic_weight(fy + 1.0)
    wy1 = _cubic_weight(fy)
    wy2 = _cubic_weight(fy - 1.0)
    wy3 = _cubic_weight(fy - 2.0)

    plane = H_in * W_in
    x0 = tl.maximum(0, tl.minimum(W_in - 1, ix - 1))
    x1 = tl.maximum(0, tl.minimum(W_in - 1, ix))
    x2 = tl.maximum(0, tl.minimum(W_in - 1, ix + 1))
    x3 = tl.maximum(0, tl.minimum(W_in - 1, ix + 2))

    y0 = tl.maximum(0, tl.minimum(H_in - 1, iy - 1))
    y1 = tl.maximum(0, tl.minimum(H_in - 1, iy))
    y2 = tl.maximum(0, tl.minimum(H_in - 1, iy + 1))
    y3 = tl.maximum(0, tl.minimum(H_in - 1, iy + 2))

    is_div = ((ox >= TILE_W - 1) & (ox <= TILE_W)) | ((ox >= 2 * TILE_W - 1) & (ox <= 2 * TILE_W))

    dst_base = (oy * W_canvas + ox) * 3
    for c_rgb in tl.static_range(0, 3):
        c_off = c_rgb * plane
        r0 = (
            wx0 * tl.load(rgb_ptr + c_off + y0 * W_in + x0, mask=mask, other=0.0)
            + wx1 * tl.load(rgb_ptr + c_off + y0 * W_in + x1, mask=mask, other=0.0)
            + wx2 * tl.load(rgb_ptr + c_off + y0 * W_in + x2, mask=mask, other=0.0)
            + wx3 * tl.load(rgb_ptr + c_off + y0 * W_in + x3, mask=mask, other=0.0)
        )
        r1 = (
            wx0 * tl.load(rgb_ptr + c_off + y1 * W_in + x0, mask=mask, other=0.0)
            + wx1 * tl.load(rgb_ptr + c_off + y1 * W_in + x1, mask=mask, other=0.0)
            + wx2 * tl.load(rgb_ptr + c_off + y1 * W_in + x2, mask=mask, other=0.0)
            + wx3 * tl.load(rgb_ptr + c_off + y1 * W_in + x3, mask=mask, other=0.0)
        )
        r2 = (
            wx0 * tl.load(rgb_ptr + c_off + y2 * W_in + x0, mask=mask, other=0.0)
            + wx1 * tl.load(rgb_ptr + c_off + y2 * W_in + x1, mask=mask, other=0.0)
            + wx2 * tl.load(rgb_ptr + c_off + y2 * W_in + x2, mask=mask, other=0.0)
            + wx3 * tl.load(rgb_ptr + c_off + y2 * W_in + x3, mask=mask, other=0.0)
        )
        r3 = (
            wx0 * tl.load(rgb_ptr + c_off + y3 * W_in + x0, mask=mask, other=0.0)
            + wx1 * tl.load(rgb_ptr + c_off + y3 * W_in + x1, mask=mask, other=0.0)
            + wx2 * tl.load(rgb_ptr + c_off + y3 * W_in + x2, mask=mask, other=0.0)
            + wx3 * tl.load(rgb_ptr + c_off + y3 * W_in + x3, mask=mask, other=0.0)
        )
        acc = wy0 * r0 + wy1 * r1 + wy2 * r2 + wy3 * r3
        val = tl.maximum(0.0, tl.minimum(255.0, acc + 0.5)).to(tl.uint8)
        val = tl.where(is_div, tl.full(val.shape, 20, dtype=tl.uint8), val)
        tl.store(canvas_ptr + dst_base + (2 - c_rgb), val, mask=mask)


@triton.jit
def _bev_sem_rot90_lut_kernel(
    logits_ptr,   # float/bf16 [C, H_in=320, W_in=384]
    lut_ptr,      # uint8 [C, 3] BGR
    canvas_ptr,   # uint8 [H_canvas, W_canvas, 3] BGR
    H_in: tl.constexpr,
    W_in: tl.constexpr,
    C: tl.constexpr,
    dst_x0: tl.constexpr,
    dst_y0: tl.constexpr,
    W_canvas: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    ox = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    oy = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    px = ox[None, :]
    py = oy[:, None]
    mask = (px < 384) & (py < 384)

    in_rot = (px >= 32) & (px < 352) & mask
    src_r = px - 32
    src_c = (W_in - 1) - py
    spatial_idx = src_r * W_in + src_c
    plane = H_in * W_in

    best_val = tl.full((BLOCK_Y, BLOCK_X), -1e30, dtype=tl.float32)
    best_cls = tl.zeros((BLOCK_Y, BLOCK_X), dtype=tl.int32)
    for ch in tl.static_range(0, C):
        v = tl.load(logits_ptr + ch * plane + spatial_idx, mask=in_rot, other=-1e30).to(tl.float32)
        better = v > best_val
        best_val = tl.where(better, v, best_val)
        best_cls = tl.where(better, ch, best_cls)

    b = tl.where(in_rot, tl.load(lut_ptr + best_cls * 3 + 0, mask=in_rot, other=18), tl.full(best_cls.shape, 18, tl.uint8))
    g = tl.where(in_rot, tl.load(lut_ptr + best_cls * 3 + 1, mask=in_rot, other=18), tl.full(best_cls.shape, 18, tl.uint8))
    r = tl.where(in_rot, tl.load(lut_ptr + best_cls * 3 + 2, mask=in_rot, other=18), tl.full(best_cls.shape, 18, tl.uint8))

    dst_base = ((dst_y0 + py) * W_canvas + (dst_x0 + px)) * 3
    tl.store(canvas_ptr + dst_base + 0, b, mask=mask)
    tl.store(canvas_ptr + dst_base + 1, g, mask=mask)
    tl.store(canvas_ptr + dst_base + 2, r, mask=mask)


@triton.jit
def _lidar_inferno_rot90_kernel(
    lidar_ptr,    # float32 [H_in=320, W_in=384]
    lut_ptr,      # uint8 [256, 3] BGR INFERNO colormap
    canvas_ptr,   # uint8 [H_canvas, W_canvas, 3] BGR
    H_in: tl.constexpr,
    W_in: tl.constexpr,
    dst_x0: tl.constexpr,
    dst_y0: tl.constexpr,
    W_canvas: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    ox = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    oy = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    px = ox[None, :]
    py = oy[:, None]
    mask = (px < 384) & (py < 384)

    in_rot = (px >= 32) & (px < 352) & mask
    src_r = px - 32
    src_c = (W_in - 1) - py
    val = tl.load(lidar_ptr + src_r * W_in + src_c, mask=in_rot, other=0.0)
    g = tl.maximum(0.0, tl.minimum(1.0, val * 1.6))
    nonzero = in_rot & (g > 0.0)
    idx = (g * 255.0).to(tl.int32)

    b = tl.where(nonzero, tl.load(lut_ptr + idx * 3 + 0, mask=nonzero, other=18), tl.full(idx.shape, 18, tl.uint8))
    gr = tl.where(nonzero, tl.load(lut_ptr + idx * 3 + 1, mask=nonzero, other=18), tl.full(idx.shape, 18, tl.uint8))
    r = tl.where(nonzero, tl.load(lut_ptr + idx * 3 + 2, mask=nonzero, other=18), tl.full(idx.shape, 18, tl.uint8))

    dst_base = ((dst_y0 + py) * W_canvas + (dst_x0 + px)) * 3
    tl.store(canvas_ptr + dst_base + 0, b, mask=mask)
    tl.store(canvas_ptr + dst_base + 1, gr, mask=mask)
    tl.store(canvas_ptr + dst_base + 2, r, mask=mask)


@triton.jit
def _persp_sem_resize_lut_kernel(
    logits_ptr,   # float/bf16 [C, H_in, W_in]
    lut_ptr,      # uint8 [C, 3] BGR
    canvas_ptr,   # uint8 [H_canvas, W_canvas, 3] BGR
    H_in: tl.constexpr,
    W_in: tl.constexpr,
    C: tl.constexpr,
    H_out: tl.constexpr,
    W_out: tl.constexpr,
    dst_x0: tl.constexpr,
    dst_y0: tl.constexpr,
    W_canvas: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    ox = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    oy = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    px = ox[None, :]
    py = oy[:, None]
    mask = (px < W_out) & (py < H_out)

    sx = tl.minimum(W_in - 1, (px.to(tl.float32) * (W_in / W_out)).to(tl.int32))
    sy = tl.minimum(H_in - 1, (py.to(tl.float32) * (H_in / H_out)).to(tl.int32))
    spatial_idx = sy * W_in + sx
    plane = H_in * W_in

    best_val = tl.full((BLOCK_Y, BLOCK_X), -1e30, dtype=tl.float32)
    best_cls = tl.zeros((BLOCK_Y, BLOCK_X), dtype=tl.int32)
    for ch in tl.static_range(0, C):
        v = tl.load(logits_ptr + ch * plane + spatial_idx, mask=mask, other=-1e30).to(tl.float32)
        better = v > best_val
        best_val = tl.where(better, v, best_val)
        best_cls = tl.where(better, ch, best_cls)

    b = tl.load(lut_ptr + best_cls * 3 + 0, mask=mask, other=0)
    g = tl.load(lut_ptr + best_cls * 3 + 1, mask=mask, other=0)
    r = tl.load(lut_ptr + best_cls * 3 + 2, mask=mask, other=0)

    dst_base = ((dst_y0 + py) * W_canvas + (dst_x0 + px)) * 3
    tl.store(canvas_ptr + dst_base + 0, b, mask=mask)
    tl.store(canvas_ptr + dst_base + 1, g, mask=mask)
    tl.store(canvas_ptr + dst_base + 2, r, mask=mask)


@triton.jit
def _persp_depth_magma_kernel(
    depth_ptr,    # float/bf16 [H_in, W_in]
    lut_ptr,      # uint8 [256, 3] BGR MAGMA
    canvas_ptr,   # uint8 [H_canvas, W_canvas, 3] BGR
    inv_log_max,
    H_in: tl.constexpr,
    W_in: tl.constexpr,
    H_out: tl.constexpr,
    W_out: tl.constexpr,
    dst_x0: tl.constexpr,
    dst_y0: tl.constexpr,
    W_canvas: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    ox = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    oy = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    px = ox[None, :]
    py = oy[:, None]
    mask = (px < W_out) & (py < H_out)

    fx = (px.to(tl.float32) + 0.5) * (W_in / W_out) - 0.5
    fy = (py.to(tl.float32) + 0.5) * (H_in / H_out) - 0.5
    x0 = tl.maximum(0, tl.minimum(W_in - 1, tl.floor(fx).to(tl.int32)))
    y0 = tl.maximum(0, tl.minimum(H_in - 1, tl.floor(fy).to(tl.int32)))
    x1 = tl.minimum(W_in - 1, x0 + 1)
    y1 = tl.minimum(H_in - 1, y0 + 1)
    wx = fx - tl.floor(fx)
    wy = fy - tl.floor(fy)

    d00 = tl.load(depth_ptr + y0 * W_in + x0, mask=mask, other=0.0).to(tl.float32)
    d01 = tl.load(depth_ptr + y0 * W_in + x1, mask=mask, other=0.0).to(tl.float32)
    d10 = tl.load(depth_ptr + y1 * W_in + x0, mask=mask, other=0.0).to(tl.float32)
    d11 = tl.load(depth_ptr + y1 * W_in + x1, mask=mask, other=0.0).to(tl.float32)
    d = (1.0 - wy) * ((1.0 - wx) * d00 + wx * d01) + wy * ((1.0 - wx) * d10 + wx * d11)

    d_pos = tl.maximum(0.0, d)
    inv = tl.maximum(0.0, tl.minimum(1.0, 1.0 - tl.log(1.0 + d_pos) * inv_log_max))
    idx = (inv * 255.0).to(tl.int32)

    b = tl.load(lut_ptr + idx * 3 + 0, mask=mask, other=0)
    g = tl.load(lut_ptr + idx * 3 + 1, mask=mask, other=0)
    r = tl.load(lut_ptr + idx * 3 + 2, mask=mask, other=0)

    dst_base = ((dst_y0 + py) * W_canvas + (dst_x0 + px)) * 3
    tl.store(canvas_ptr + dst_base + 0, b, mask=mask)
    tl.store(canvas_ptr + dst_base + 1, g, mask=mask)
    tl.store(canvas_ptr + dst_base + 2, r, mask=mask)


# ---------------------------------------------------------------------------
# Triton Kernels: GPU Vector Rasterizer (Route Ribbon, AA Lines, AA Circles, Glyph Labels)
# ---------------------------------------------------------------------------

@triton.jit
def _ribbon_quads_blend_kernel(
    canvas_ptr,   # uint8   [H_canvas, W_canvas, 3] BGR (in-place alpha blend)
    quads_ptr,    # float32 [N_quads, 10]: (x0,y0, x1,y1, x2,y2, x3,y3, clip_x0, clip_x1)
    n_quads,
    y_start,      # int32 bounding box of ribbon in canvas
    W_out: tl.constexpr,
    H_out: tl.constexpr,
    W_canvas: tl.constexpr,
    col_b: tl.constexpr,
    col_g: tl.constexpr,
    col_r: tl.constexpr,
    alpha: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    ox = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    oy = y_start + tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    px = ox[None, :].to(tl.float32) + 0.5
    py = oy[:, None].to(tl.float32) + 0.5
    mask = (ox[None, :] < W_out) & (oy[:, None] < H_out)

    hit = tl.zeros((BLOCK_Y, BLOCK_X), dtype=tl.int1)
    for q in range(0, n_quads):
        qb = q * 10
        cx0 = tl.load(quads_ptr + qb + 8)
        cx1 = tl.load(quads_ptr + qb + 9)
        x0 = tl.load(quads_ptr + qb + 0)
        y0 = tl.load(quads_ptr + qb + 1)
        x1 = tl.load(quads_ptr + qb + 2)
        y1 = tl.load(quads_ptr + qb + 3)
        x2 = tl.load(quads_ptr + qb + 4)
        y2 = tl.load(quads_ptr + qb + 5)
        x3 = tl.load(quads_ptr + qb + 6)
        y3 = tl.load(quads_ptr + qb + 7)

        # Signed cross products for convex quad (both winding orders supported)
        e0 = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)
        e1 = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        e2 = (x3 - x2) * (py - y2) - (y3 - y2) * (px - x2)
        e3 = (x0 - x3) * (py - y3) - (y0 - y3) * (px - x3)
        inside = ((e0 >= 0.0) & (e1 >= 0.0) & (e2 >= 0.0) & (e3 >= 0.0)) | (
            (e0 <= 0.0) & (e1 <= 0.0) & (e2 <= 0.0) & (e3 <= 0.0)
        )
        inside = inside & (px >= cx0) & (px < cx1)
        hit = hit | inside

    active = mask & hit
    p3 = (oy[:, None] * W_canvas + ox[None, :]) * 3
    ia = 1.0 - alpha
    cb = tl.load(canvas_ptr + p3 + 0, mask=active, other=0).to(tl.float32)
    cg = tl.load(canvas_ptr + p3 + 1, mask=active, other=0).to(tl.float32)
    cr = tl.load(canvas_ptr + p3 + 2, mask=active, other=0).to(tl.float32)
    tl.store(canvas_ptr + p3 + 0, (ia * cb + alpha * col_b + 0.5).to(tl.uint8), mask=active)
    tl.store(canvas_ptr + p3 + 1, (ia * cg + alpha * col_g + 0.5).to(tl.uint8), mask=active)
    tl.store(canvas_ptr + p3 + 2, (ia * cr + alpha * col_r + 0.5).to(tl.uint8), mask=active)


@triton.jit
def _draw_aa_segments_kernel(
    canvas_ptr,   # uint8   [H_canvas, W_canvas, 3] BGR
    segs_ptr,     # float32 [N, 12]: (x0,y0, x1,y1, half_w, b,g,r, cx0,cy0,cx1,cy1)
    n_segs,
    W_canvas: tl.constexpr,
    H_canvas: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # 1 program per segment; iterates over tight clipped AABB of that segment
    sid = tl.program_id(0)
    if sid >= n_segs:
        return
    sb = sid * 12
    x0 = tl.load(segs_ptr + sb + 0)
    y0 = tl.load(segs_ptr + sb + 1)
    x1 = tl.load(segs_ptr + sb + 2)
    y1 = tl.load(segs_ptr + sb + 3)
    hw = tl.load(segs_ptr + sb + 4)
    cb = tl.load(segs_ptr + sb + 5)
    cg = tl.load(segs_ptr + sb + 6)
    cr = tl.load(segs_ptr + sb + 7)
    cx0 = tl.load(segs_ptr + sb + 8)
    cy0 = tl.load(segs_ptr + sb + 9)
    cx1 = tl.load(segs_ptr + sb + 10)
    cy1 = tl.load(segs_ptr + sb + 11)

    pad = hw + 1.5
    bx0 = tl.maximum(cx0, tl.floor(tl.minimum(x0, x1) - pad)).to(tl.int32)
    by0 = tl.maximum(cy0, tl.floor(tl.minimum(y0, y1) - pad)).to(tl.int32)
    bx1 = tl.minimum(cx1, tl.ceil(tl.maximum(x0, x1) + pad)).to(tl.int32)
    by1 = tl.minimum(cy1, tl.ceil(tl.maximum(y0, y1) + pad)).to(tl.int32)

    bx0 = tl.maximum(0, bx0)
    by0 = tl.maximum(0, by0)
    bx1 = tl.minimum(W_canvas, bx1)
    by1 = tl.minimum(H_canvas, by1)
    bw = bx1 - bx0
    bh = by1 - by0
    if bw <= 0 or bh <= 0:
        return

    dx = x1 - x0
    dy = y1 - y0
    len2 = dx * dx + dy * dy + 1e-9
    inv_len2 = 1.0 / len2

    # Walk along the segment's major axis in tight strips rather than the full AABB
    # (for diagonal lines across 640px, stepping along length visits ~4*L pixels vs L*L!)
    seg_len = tl.sqrt(len2)
    n_steps = tl.maximum(1, tl.ceil(seg_len).to(tl.int32) + 2)
    ux = dx / tl.maximum(seg_len, 1e-6)
    uy = dy / tl.maximum(seg_len, 1e-6)
    # Perpendicular band half-extent
    band = tl.ceil(hw + 1.5).to(tl.int32)

    # For short segments or steep boxes, simple strip walk along x or y is super fast & race-free
    # Use major axis: if |dx| >= |dy|, iterate x in [bx0, bx1) and y around line_y(x) +/- dy_band
    if tl.abs(dx) >= tl.abs(dy):
        slope = dy / tl.where(tl.abs(dx) > 1e-6, dx, 1.0)
        y_rad = tl.ceil((hw + 1.5) * tl.sqrt(1.0 + slope * slope)).to(tl.int32) + 1
        offs = tl.arange(0, BLOCK)
        for xs in range(bx0, bx1, BLOCK):
            xx = xs + offs
            m_x = xx < bx1
            fx = xx.to(tl.float32) + 0.5
            # Center y of segment at fx (clamped to endpoints)
            t_est = tl.maximum(0.0, tl.minimum(1.0, (fx - x0) / tl.where(tl.abs(dx) > 1e-6, dx, 1.0)))
            yc = tl.floor(y0 + t_est * dy).to(tl.int32)
            for dy_off in range(-y_rad, y_rad + 1):
                yy = yc + dy_off
                m = m_x & (yy >= by0) & (yy < by1)
                fy = yy.to(tl.float32) + 0.5
                t = tl.maximum(0.0, tl.minimum(1.0, ((fx - x0) * dx + (fy - y0) * dy) * inv_len2))
                qx = x0 + t * dx
                qy = y0 + t * dy
                dist = tl.sqrt((fx - qx) * (fx - qx) + (fy - qy) * (fy - qy))
                cov = tl.maximum(0.0, tl.minimum(1.0, hw + 0.5 - dist))
                active = m & (cov > 0.0)
                p3 = (yy * W_canvas + xx) * 3
                b0 = tl.load(canvas_ptr + p3 + 0, mask=active, other=0).to(tl.float32)
                g0 = tl.load(canvas_ptr + p3 + 1, mask=active, other=0).to(tl.float32)
                r0 = tl.load(canvas_ptr + p3 + 2, mask=active, other=0).to(tl.float32)
                ic = 1.0 - cov
                tl.store(canvas_ptr + p3 + 0, (ic * b0 + cov * cb + 0.5).to(tl.uint8), mask=active)
                tl.store(canvas_ptr + p3 + 1, (ic * g0 + cov * cg + 0.5).to(tl.uint8), mask=active)
                tl.store(canvas_ptr + p3 + 2, (ic * r0 + cov * cr + 0.5).to(tl.uint8), mask=active)
    else:
        slope = dx / tl.where(tl.abs(dy) > 1e-6, dy, 1.0)
        x_rad = tl.ceil((hw + 1.5) * tl.sqrt(1.0 + slope * slope)).to(tl.int32) + 1
        offs = tl.arange(0, BLOCK)
        for ys in range(by0, by1, BLOCK):
            yy = ys + offs
            m_y = yy < by1
            fy = yy.to(tl.float32) + 0.5
            t_est = tl.maximum(0.0, tl.minimum(1.0, (fy - y0) / tl.where(tl.abs(dy) > 1e-6, dy, 1.0)))
            xc = tl.floor(x0 + t_est * dx).to(tl.int32)
            for dx_off in range(-x_rad, x_rad + 1):
                xx = xc + dx_off
                m = m_y & (xx >= bx0) & (xx < bx1)
                fx = xx.to(tl.float32) + 0.5
                t = tl.maximum(0.0, tl.minimum(1.0, ((fx - x0) * dx + (fy - y0) * dy) * inv_len2))
                qx = x0 + t * dx
                qy = y0 + t * dy
                dist = tl.sqrt((fx - qx) * (fx - qx) + (fy - qy) * (fy - qy))
                cov = tl.maximum(0.0, tl.minimum(1.0, hw + 0.5 - dist))
                active = m & (cov > 0.0)
                p3 = (yy * W_canvas + xx) * 3
                b0 = tl.load(canvas_ptr + p3 + 0, mask=active, other=0).to(tl.float32)
                g0 = tl.load(canvas_ptr + p3 + 1, mask=active, other=0).to(tl.float32)
                r0 = tl.load(canvas_ptr + p3 + 2, mask=active, other=0).to(tl.float32)
                ic = 1.0 - cov
                tl.store(canvas_ptr + p3 + 0, (ic * b0 + cov * cb + 0.5).to(tl.uint8), mask=active)
                tl.store(canvas_ptr + p3 + 1, (ic * g0 + cov * cg + 0.5).to(tl.uint8), mask=active)
                tl.store(canvas_ptr + p3 + 2, (ic * r0 + cov * cr + 0.5).to(tl.uint8), mask=active)


@triton.jit
def _draw_aa_circles_kernel(
    canvas_ptr,   # uint8   [H_canvas, W_canvas, 3] BGR
    circs_ptr,    # float32 [N, 12]: (cx, cy, r_outer, r_inner, b, g, r, clip_x0, clip_y0, clip_x1, clip_y1, is_rect)
    n_circs,
    W_canvas: tl.constexpr,
    H_canvas: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Also supports filled axis-aligned rects when is_rect > 0.5 (using r_outer=half_w, r_inner=half_h)
    cid = tl.program_id(0)
    if cid >= n_circs:
        return
    base = cid * 12
    cx = tl.load(circs_ptr + base + 0)
    cy = tl.load(circs_ptr + base + 1)
    r_out = tl.load(circs_ptr + base + 2)
    r_in = tl.load(circs_ptr + base + 3)
    cb = tl.load(circs_ptr + base + 4)
    cg = tl.load(circs_ptr + base + 5)
    cr = tl.load(circs_ptr + base + 6)
    x0c = tl.load(circs_ptr + base + 7)
    y0c = tl.load(circs_ptr + base + 8)
    x1c = tl.load(circs_ptr + base + 9)
    y1c = tl.load(circs_ptr + base + 10)
    is_rect = tl.load(circs_ptr + base + 11) > 0.5

    rx = r_out + 1.5
    ry = (r_in + 1.5) if is_rect else (r_out + 1.5)
    bx0 = tl.maximum(0, tl.maximum(x0c, tl.floor(cx - rx)).to(tl.int32))
    by0 = tl.maximum(0, tl.maximum(y0c, tl.floor(cy - ry)).to(tl.int32))
    bx1 = tl.minimum(W_canvas, tl.minimum(x1c, tl.ceil(cx + rx)).to(tl.int32))
    by1 = tl.minimum(H_canvas, tl.minimum(y1c, tl.ceil(cy + ry)).to(tl.int32))
    if bx1 <= bx0 or by1 <= by0:
        return

    offs = tl.arange(0, BLOCK)
    for yy in range(by0, by1):
        fy = yy + 0.5
        for xs in range(bx0, bx1, BLOCK):
            xx = xs + offs
            m = xx < bx1
            fx = xx.to(tl.float32) + 0.5
            if is_rect:
                inside = (tl.abs(fx - cx) <= r_out) & (tl.abs(fy - cy) <= r_in)
                cov = tl.where(inside, 1.0, 0.0)
            else:
                d = tl.sqrt((fx - cx) * (fx - cx) + (fy - cy) * (fy - cy))
                c_out = tl.maximum(0.0, tl.minimum(1.0, r_out + 0.5 - d))
                c_in = tl.where(r_in > 0.0, tl.maximum(0.0, tl.minimum(1.0, d - r_in + 0.5)), 1.0)
                cov = tl.minimum(c_out, c_in)
            active = m & (cov > 0.0)
            p3 = (yy * W_canvas + xx) * 3
            b0 = tl.load(canvas_ptr + p3 + 0, mask=active, other=0).to(tl.float32)
            g0 = tl.load(canvas_ptr + p3 + 1, mask=active, other=0).to(tl.float32)
            r0 = tl.load(canvas_ptr + p3 + 2, mask=active, other=0).to(tl.float32)
            ic = 1.0 - cov
            tl.store(canvas_ptr + p3 + 0, (ic * b0 + cov * cb + 0.5).to(tl.uint8), mask=active)
            tl.store(canvas_ptr + p3 + 1, (ic * g0 + cov * cg + 0.5).to(tl.uint8), mask=active)
            tl.store(canvas_ptr + p3 + 2, (ic * r0 + cov * cr + 0.5).to(tl.uint8), mask=active)


@triton.jit
def _draw_labels_atlas_kernel(
    canvas_ptr,   # uint8 [H_canvas, W_canvas, 3] BGR
    atlas_ptr,    # uint8 [96, GH, GW] anti-aliased glyph alpha (ASCII 32..127)
    gwidth_ptr,   # int32 [96] per-char advance width
    lbl_meta_ptr, # int32 [N, 10]: (x, y, x0, y0, x1, y1, n_chars, b, g, r)
    lbl_txt_ptr,  # uint8 [N, MAX_CHARS] ASCII - 32
    n_labels,
    W_canvas: tl.constexpr,
    H_canvas: tl.constexpr,
    GH: tl.constexpr,
    GW: tl.constexpr,
    MAX_CHARS: tl.constexpr,
    BLOCK_X: tl.constexpr,
):
    lid = tl.program_id(0)
    if lid >= n_labels:
        return
    mb = lid * 10
    org_x = tl.load(lbl_meta_ptr + mb + 0)
    org_y = tl.load(lbl_meta_ptr + mb + 1)
    x0 = tl.maximum(0, tl.load(lbl_meta_ptr + mb + 2))
    y0 = tl.maximum(0, tl.load(lbl_meta_ptr + mb + 3))
    x1 = tl.minimum(W_canvas, tl.load(lbl_meta_ptr + mb + 4))
    y1 = tl.minimum(H_canvas, tl.load(lbl_meta_ptr + mb + 5))
    n_chars = tl.load(lbl_meta_ptr + mb + 6)
    cb = tl.load(lbl_meta_ptr + mb + 7).to(tl.float32)
    cg = tl.load(lbl_meta_ptr + mb + 8).to(tl.float32)
    cr = tl.load(lbl_meta_ptr + mb + 9).to(tl.float32)

    # 1. Darken backdrop box by 0.6 (keep 0.4)
    offs = tl.arange(0, BLOCK_X)
    for yy in range(y0, y1):
        for xs in range(x0, x1, BLOCK_X):
            xx = xs + offs
            m = xx < x1
            p3 = (yy * W_canvas + xx) * 3
            for ch in tl.static_range(0, 3):
                v = tl.load(canvas_ptr + p3 + ch, mask=m, other=0).to(tl.float32) * 0.4
                tl.store(canvas_ptr + p3 + ch, (v + 0.5).to(tl.uint8), mask=m)

    # 2. Blit glyphs from pre-baked atlas
    pen_x = org_x
    top_y = org_y - (GH - 4)
    g_offs = tl.arange(0, 16)
    for ci in range(0, n_chars):
        code = tl.load(lbl_txt_ptr + lid * MAX_CHARS + ci).to(tl.int32)
        adv = tl.load(gwidth_ptr + code)
        for gy in range(0, GH):
            yy = top_y + gy
            if yy >= 0 and yy < H_canvas:
                xx = pen_x + g_offs
                m = (g_offs < GW) & (xx >= x0) & (xx < x1)
                a = tl.load(atlas_ptr + (code * GH + gy) * GW + g_offs, mask=m, other=0).to(tl.float32) * (1.0 / 255.0)
                active = m & (a > 0.0)
                p3 = (yy * W_canvas + xx) * 3
                b0 = tl.load(canvas_ptr + p3 + 0, mask=active, other=0).to(tl.float32)
                g0 = tl.load(canvas_ptr + p3 + 1, mask=active, other=0).to(tl.float32)
                r0 = tl.load(canvas_ptr + p3 + 2, mask=active, other=0).to(tl.float32)
                ia = 1.0 - a
                tl.store(canvas_ptr + p3 + 0, (ia * b0 + a * cb + 0.5).to(tl.uint8), mask=active)
                tl.store(canvas_ptr + p3 + 1, (ia * g0 + a * cg + 0.5).to(tl.uint8), mask=active)
                tl.store(canvas_ptr + p3 + 2, (ia * r0 + a * cr + 0.5).to(tl.uint8), mask=active)
        pen_x += adv


# ---------------------------------------------------------------------------
# Triton Kernel: Fused Static Chrome Composite + BGR -> NV12 (BT.601)
# ---------------------------------------------------------------------------

@triton.jit
def _composite_static_and_bgr_to_nv12_kernel(
    canvas_ptr,    # uint8 [H, W, 3] BGR
    st_bgr_ptr,    # uint8 [H, W, 3] static chrome BGR (header, borders, titles)
    st_alpha_ptr,  # uint8 [H, W]    static chrome alpha (0..255)
    y_plane_ptr,   # uint8 [H, W]
    uv_plane_ptr,  # uint8 [H//2, W]
    H: tl.constexpr,
    W: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    qx = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    qy = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    px = (qx * 2)[None, :]
    py = (qy * 2)[:, None]
    mask = (px < W) & (py < H)

    u_acc = tl.zeros((BLOCK_Y, BLOCK_X), dtype=tl.float32)
    v_acc = tl.zeros((BLOCK_Y, BLOCK_X), dtype=tl.float32)

    for dy in tl.static_range(0, 2):
        for dx in tl.static_range(0, 2):
            yy = py + dy
            xx = px + dx
            idx = yy * W + xx
            p3 = idx * 3
            a = tl.load(st_alpha_ptr + idx, mask=mask, other=0).to(tl.float32) * (1.0 / 255.0)
            ia = 1.0 - a
            b = ia * tl.load(canvas_ptr + p3 + 0, mask=mask, other=0).to(tl.float32) + a * tl.load(st_bgr_ptr + p3 + 0, mask=mask, other=0).to(tl.float32)
            g = ia * tl.load(canvas_ptr + p3 + 1, mask=mask, other=0).to(tl.float32) + a * tl.load(st_bgr_ptr + p3 + 1, mask=mask, other=0).to(tl.float32)
            r = ia * tl.load(canvas_ptr + p3 + 2, mask=mask, other=0).to(tl.float32) + a * tl.load(st_bgr_ptr + p3 + 2, mask=mask, other=0).to(tl.float32)

            y_val = 0.257 * r + 0.504 * g + 0.098 * b + 16.0
            u_acc += -0.148 * r - 0.291 * g + 0.439 * b + 128.0
            v_acc += 0.439 * r - 0.368 * g - 0.071 * b + 128.0

            y_u8 = tl.maximum(16.0, tl.minimum(235.0, y_val + 0.5)).to(tl.uint8)
            tl.store(y_plane_ptr + idx, y_u8, mask=mask)

    u_u8 = tl.maximum(16.0, tl.minimum(240.0, u_acc * 0.25 + 0.5)).to(tl.uint8)
    v_u8 = tl.maximum(16.0, tl.minimum(240.0, v_acc * 0.25 + 0.5)).to(tl.uint8)
    uv_idx = qy[:, None] * W + qx[None, :] * 2
    tl.store(uv_plane_ptr + uv_idx + 0, u_u8, mask=mask)
    tl.store(uv_plane_ptr + uv_idx + 1, v_u8, mask=mask)


@triton.jit
def _composite_static_to_bgr_kernel(
    canvas_ptr,    # uint8 [H, W, 3] BGR (updated in-place)
    st_bgr_ptr,
    st_alpha_ptr,
    H: tl.constexpr,
    W: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    ox = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    oy = tl.program_id(1) * BLOCK_Y + tl.arange(0, BLOCK_Y)
    px = ox[None, :]
    py = oy[:, None]
    mask = (px < W) & (py < H)
    idx = py * W + px
    a = tl.load(st_alpha_ptr + idx, mask=mask, other=0).to(tl.float32) * (1.0 / 255.0)
    active = mask & (a > 0.0)
    ia = 1.0 - a
    p3 = idx * 3
    for ch in tl.static_range(0, 3):
        c = tl.load(canvas_ptr + p3 + ch, mask=active, other=0).to(tl.float32)
        s = tl.load(st_bgr_ptr + p3 + ch, mask=active, other=0).to(tl.float32)
        tl.store(canvas_ptr + p3 + ch, (ia * c + a * s + 0.5).to(tl.uint8), mask=active)


# ---------------------------------------------------------------------------
# Helpers: Colormaps, Glyph Atlas, Static Chrome, Geometry Projection
# ---------------------------------------------------------------------------

def _cv2_colormap_lut(cmap_id: int) -> np.ndarray:
    return cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cmap_id).reshape(256, 3).copy()


def _build_glyph_atlas(scale: float = 0.48) -> tuple[np.ndarray, np.ndarray, int]:
    """Pre-bake ASCII 32..127 OpenCV FONT_HERSHEY_SIMPLEX anti-aliased glyphs into [96, GH, GW]."""
    GH, GW = 20, 16
    atlas = np.zeros((96, GH, GW), dtype=np.uint8)
    widths = np.zeros(96, dtype=np.int32)
    baseline = GH - 4
    for i in range(96):
        ch = chr(32 + i)
        (tw, _), _ = cv2.getTextSize(ch, FONT, scale, 1)
        widths[i] = max(1, min(GW - 1, tw + 1))
        cv2.putText(atlas[i], ch, (0, baseline), FONT, scale, 255, 1, cv2.LINE_AA)
    return atlas, widths, GH


def _build_static_chrome() -> tuple[np.ndarray, np.ndarray]:
    """Pre-render static header, legend, and panel title bars + borders into (bgr, alpha)."""
    bgr = np.zeros((H, W, 3), dtype=np.uint8)
    alpha = np.zeros((H, W), dtype=np.uint8)

    # Top header bar (darken alpha 0.7 -> alpha=178 over black, then crisp text at alpha=255)
    alpha[0:34, 0:W] = 178

    def draw_text(text, org, font, scale, color, thick=1, opaque_bg=False):
        if opaque_bg:
            cv2.putText(bgr, text, org, font, scale, color, thick, cv2.LINE_AA)
            return
        # Render text into a single-channel AA mask over translucent black header bar
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.putText(mask, text, org, font, scale, 255, thick, cv2.LINE_AA)
        nz = mask > 0
        m = mask[nz].astype(np.float32) / 255.0
        col = np.array(color, dtype=np.float32)
        bgr[nz] = np.clip(bgr[nz].astype(np.float32) * (1.0 - m[:, None]) + col[None, :] * m[:, None] + 0.5, 0, 255).astype(np.uint8)
        alpha[nz] = np.clip(alpha[nz].astype(np.float32) * (1.0 - m) + 255.0 * m + 0.5, 0, 255).astype(np.uint8)

    draw_text("WHAT THE NETWORK SEES", (14, 23), FONT_B, 0.62, ACCENT)
    draw_text("its 3 input cameras (384x384 each, left / front / right)  +  what it predicts:",
              (290, 23), FONT, 0.5, (230, 230, 230))
    x = 1000
    for txt, col in (("path", ROUTE_C), ("2 s waypoints", WP_C), ("detections", (255, 110, 30)), ("GPS route target", TP_C)):
        bgr[12:25, x:x + 15] = col
        alpha[12:25, x:x + 15] = 255
        draw_text(txt, (x + 20, 23), FONT, 0.5, (230, 230, 230))
        x += 40 + cv2.getTextSize(txt, FONT, 0.5, 1)[0][0]

    # Bottom panel chrome (title bars + outer borders; HUD panel draws its own dynamic title bar)
    y0 = TILE + 8
    panels = [
        (8, y0, 384, 384, "PREDICTED BEV", "x = radar head", True),
        (400, y0, 384, 384, "LIDAR INPUT  (2 sensors)", "green = radar input", True),
        (792, y0, 576, 384, "PREDICTED SEMANTICS + DEPTH  (from cameras)", None, True),
        (1376, y0, W - 8 - 1376, 384, "NETWORK OUTPUT -> CONTROL", None, False),
    ]
    for px, py, pw, ph, title, right, draw_hdr in panels:
        if draw_hdr:
            bgr[py:py + 26, px:px + pw] = 0
            alpha[py:py + 26, px:px + pw] = 255
            bgr[py + 25, px:px + pw] = ACCENT
            alpha[py + 25, px:px + pw] = 255
            draw_text(title, (px + 10, py + 18), FONT, 0.48, (235, 235, 235), opaque_bg=True)
            if right:
                (tw, _), _ = cv2.getTextSize(right, FONT, 0.43, 1)
                draw_text(right, (px + pw - tw - 10, py + 18), FONT, 0.43, ACCENT, opaque_bg=True)
        # Outer 1px border around full panel
        for slice_y, slice_x in (
            (py, slice(px, px + pw)),
            (py + ph + 25, slice(px, px + pw)),
            (slice(py, py + ph + 26), px),
            (slice(py, py + ph + 26), px + pw - 1),
        ):
            bgr[slice_y, slice_x] = (110, 110, 110)
            alpha[slice_y, slice_x] = 255

    return np.ascontiguousarray(bgr), np.ascontiguousarray(alpha)


def _bev_px(x: float, y: float) -> tuple[float, float]:
    return 32.0 + (y + 40.0) * 4.0, (64.0 - x) * 4.0


def _box_corners(b: np.ndarray, height: float) -> np.ndarray:
    x, y, hl, hw, yaw = float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])
    c, s = math.cos(yaw), math.sin(yaw)
    g0 = (x + hl * c - hw * s, y + hl * s + hw * c)
    g1 = (x + hl * c + hw * s, y + hl * s - hw * c)
    g2 = (x - hl * c + hw * s, y - hl * s - hw * c)
    g3 = (x - hl * c - hw * s, y - hl * s + hw * c)
    return np.array([
        [g0[0], g0[1], 0.0], [g1[0], g1[1], 0.0], [g2[0], g2[1], 0.0], [g3[0], g3[1], 0.0],
        [g0[0], g0[1], height], [g1[0], g1[1], height], [g2[0], g2[1], height], [g3[0], g3[1], height],
    ], dtype=np.float64)


class _CamProj:
    def __init__(self, specs):
        self.cams = specs
        self.cs = [(math.cos(math.radians(s[3])), math.sin(math.radians(s[3]))) for s in specs]
        self.fs = [TILE / 2.0 / math.tan(math.radians(s[4]) / 2.0) for s in specs]

    def to_cam(self, pts: np.ndarray, i: int) -> np.ndarray:
        cx, cy, cz, _, _ = self.cams[i]
        c, s = self.cs[i]
        dx = pts[..., 0] - cx
        dy = pts[..., 1] - cy
        return np.stack([dx * c + dy * s, -dx * s + dy * c, pts[..., 2] - cz], -1)

    def proj(self, pc: np.ndarray, i: int) -> np.ndarray:
        f = self.fs[i]
        return np.stack([i * TILE + TILE / 2.0 + f * pc[..., 1] / pc[..., 0], TILE / 2.0 - f * pc[..., 2] / pc[..., 0]], -1)

    def segments_canvas(self, a: np.ndarray, b: np.ndarray, i: int, near: float = 0.3) -> np.ndarray:
        pa, pb = self.to_cam(a, i), self.to_cam(b, i)
        keep = (pa[:, 0] >= near) | (pb[:, 0] >= near)
        if not np.any(keep):
            return np.zeros((0, 2, 2), dtype=np.float32)
        pa, pb = pa[keep], pb[keep]
        da = pa[:, 0] < near
        if np.any(da):
            t = ((near - pa[:, 0]) / np.where(da, pb[:, 0] - pa[:, 0], 1.0))[:, None]
            pa = np.where(da[:, None], pa + (pb - pa) * t, pa)
        db = pb[:, 0] < near
        if np.any(db):
            t = ((near - pb[:, 0]) / np.where(db, pa[:, 0] - pb[:, 0], 1.0))[:, None]
            pb = np.where(db[:, None], pb + (pa - pb) * t, pb)
        u = np.stack([self.proj(pa, i), self.proj(pb, i)], 1)
        ok = np.abs(u).reshape(len(u), 4).max(1) < 1e5
        return u[ok].astype(np.float32)


class GPUCompositor:
    """Renders the full 1920x1080 demo.py dashboard on GPU with fused Triton kernels."""

    MAX_QUADS = 256
    MAX_SEGS = 1024
    MAX_CIRCS = 512
    MAX_LABELS = 64
    MAX_CHARS = 32

    def __init__(
        self,
        cam_specs: list[tuple],
        map_name: str,
        bev_colors_bgr: np.ndarray,
        sem_colors_bgr: np.ndarray,
        depth_max: float = 80.0,
        device: torch.device | str = "cuda",
    ):
        self.device = torch.device(device)
        self.cams = _CamProj(cam_specs)
        self.map_name = map_name
        self.inv_log_max = 1.0 / math.log1p(float(depth_max))

        # Static LUTs on GPU
        self.bev_lut = torch.from_numpy(np.ascontiguousarray(bev_colors_bgr, dtype=np.uint8)).to(self.device)
        self.sem_lut = torch.from_numpy(np.ascontiguousarray(sem_colors_bgr, dtype=np.uint8)).to(self.device)
        self.inferno_lut = torch.from_numpy(_cv2_colormap_lut(cv2.COLORMAP_INFERNO)).to(self.device)
        self.magma_lut = torch.from_numpy(_cv2_colormap_lut(cv2.COLORMAP_MAGMA)).to(self.device)

        # Static chrome & glyph atlas on GPU (uploaded ONCE)
        st_bgr, st_alpha = _build_static_chrome()
        self.st_bgr_gpu = torch.from_numpy(st_bgr).to(self.device)
        self.st_alpha_gpu = torch.from_numpy(st_alpha).to(self.device)

        atlas, gwidths, self.gh = _build_glyph_atlas(0.48)
        self.gw = atlas.shape[2]
        self.atlas_gpu = torch.from_numpy(atlas).to(self.device)
        self.gwidths_gpu = torch.from_numpy(gwidths).to(self.device)
        self.gwidths_np = gwidths

        # Pre-render static HUD base (536x410 including title bar) so each frame only copies 659 KB
        self.hud_x = 1376
        self.hud_y = TILE + 8
        self.hud_w = W - 8 - self.hud_x
        self.hud_h = 384 + 26
        self.hud_base = self._build_hud_base()
        self.hud_pin = torch.empty((self.hud_h, self.hud_w, 3), dtype=torch.uint8, pin_memory=True)
        self.hud_np = self.hud_pin.numpy()

        # Reusable GPU canvas & ping-pong double-buffered NV12 output surfaces (race-free async D2H/NVENC)
        self.canvas = torch.zeros((H, W, 3), dtype=torch.uint8, device=self.device)
        self._nv12_bufs = [
            torch.empty((H + H // 2, W), dtype=torch.uint8, device=self.device),
            torch.empty((H + H // 2, W), dtype=torch.uint8, device=self.device),
        ]
        self._nv12_idx = 0

        # Tiny pinned + GPU buffers for vector primitives (~50 KB total)
        self.quads_pin = torch.empty((self.MAX_QUADS, 10), dtype=torch.float32, pin_memory=True)
        self.quads_gpu = torch.empty((self.MAX_QUADS, 10), dtype=torch.float32, device=self.device)
        self.segs_pin = torch.empty((self.MAX_SEGS, 12), dtype=torch.float32, pin_memory=True)
        self.segs_gpu = torch.empty((self.MAX_SEGS, 12), dtype=torch.float32, device=self.device)
        self.circs_pin = torch.empty((self.MAX_CIRCS, 12), dtype=torch.float32, pin_memory=True)
        self.circs_gpu = torch.empty((self.MAX_CIRCS, 12), dtype=torch.float32, device=self.device)
        self.lbl_meta_pin = torch.empty((self.MAX_LABELS, 10), dtype=torch.int32, pin_memory=True)
        self.lbl_meta_gpu = torch.empty((self.MAX_LABELS, 10), dtype=torch.int32, device=self.device)
        self.lbl_txt_pin = torch.empty((self.MAX_LABELS, self.MAX_CHARS), dtype=torch.uint8, pin_memory=True)
        self.lbl_txt_gpu = torch.empty((self.MAX_LABELS, self.MAX_CHARS), dtype=torch.uint8, device=self.device)

    def _build_hud_base(self) -> np.ndarray:
        """Pre-render all static labels inside the 536x410 HUD box (including 26px title bar)."""
        img = np.zeros((self.hud_h, self.hud_w, 3), dtype=np.uint8)
        cv2.line(img, (0, 25), (self.hud_w - 1, 25), ACCENT, 1)
        cv2.putText(img, "NETWORK OUTPUT -> CONTROL", (10, 18), FONT, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        cy = 26
        cv2.putText(img, "NEURAL NET DRIVING", (12, cy + 30), FONT_B, 0.72, (90, 255, 90), 1, cv2.LINE_AA)
        cv2.putText(img, "LEAD TransFuser v6, ResNet-34", (12, cy + 52), FONT, 0.44, (190, 190, 190), 1, cv2.LINE_AA)
        cv2.putText(img, "km/h (measured)", (120, cy + 90), FONT, 0.43, (170, 170, 170), 1, cv2.LINE_AA)
        for i, k in enumerate(("steer", "throttle", "brake")):
            cv2.putText(img, k, (12, cy + 132 + i * 20 + 9), FONT, 0.43, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(img, "target speed head (km/h)", (310, cy + 84), FONT, 0.42, (190, 190, 190), 1, cv2.LINE_AA)
        cv2.rectangle(img, (10, cy + 210), (self.hud_w - 10, cy + 210 + 92), (60, 60, 60), 1)
        cv2.putText(img, "speed (white) vs net target speed (blue), km/h, last 10 s",
                    (16, cy + 226), FONT, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(img, "inputs: 3x RGB 384x384, 2x LiDAR, 4x radar, GNSS + IMU, speedometer,",
                    (12, cy + 322), FONT, 0.41, (175, 175, 175), 1, cv2.LINE_AA)
        cv2.putText(img, "sparse GPS route points. No map, no HD lanes, no simulator state.",
                    (12, cy + 340), FONT, 0.41, (175, 175, 175), 1, cv2.LINE_AA)
        return img

    def _draw_hud(self, s: dict) -> None:
        """Draw only the changing HUD telemetry directly into pinned memory (536x410, <0.25 ms)."""
        np.copyto(self.hud_np, self.hud_base)
        img = self.hud_np
        w = self.hud_w
        rt = f"{s['net_ms']:.0f} ms / step"
        (tw, _), _ = cv2.getTextSize(rt, FONT, 0.43, 1)
        cv2.putText(img, rt, (w - tw - 10, 18), FONT, 0.43, ACCENT, 1, cv2.LINE_AA)
        cy = 26
        cv2.putText(img, f"{s['speed'] * 3.6:3.0f}", (10, cy + 112), FONT_B, 1.9, (255, 255, 255), 2, cv2.LINE_AA)
        ts = s["target_speed"]
        cv2.putText(img, f"target {ts * 3.6:.0f} km/h" if ts is not None else "target -",
                    (120, cy + 112), FONT, 0.55, ACCENT, 1, cv2.LINE_AA)
        for i, (val, frac, col, cen) in enumerate((
                (f"{s['steer']:+.2f}", s["steer"], ACCENT, True),
                (f"{s['throttle']:.2f}", s["throttle"], (90, 255, 90), False),
                (f"{s['brake']:.2f}", s["brake"], (60, 60, 255), False))):
            yy = cy + 132 + i * 20
            cv2.rectangle(img, (86, yy), (236, yy + 9), (70, 70, 70), -1)
            if cen:
                cx = 86 + 75
                e = cx + int(frac * 75)
                cv2.rectangle(img, (min(cx, e), yy), (max(cx, e), yy + 9), col, -1)
                cv2.line(img, (cx, yy - 2), (cx, yy + 11), (200, 200, 200), 1)
            else:
                cv2.rectangle(img, (86, yy), (86 + int(max(0.0, min(frac, 1.0)) * 150), yy + 9), col, -1)
            cv2.putText(img, val, (246, yy + 9), FONT, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

        probs, classes = s["speed_probs"], s["speed_classes"]
        bx, by, bw, bh = 310, cy + 96, w - 322, 92
        if probs is not None:
            n = len(probs)
            cw = bw / n
            for i, (p, c) in enumerate(zip(probs, classes)):
                x0 = int(bx + i * cw + 2)
                top = int(by + bh - p * bh)
                col = (60, 60, 255) if i == 0 else ACCENT
                cv2.rectangle(img, (x0, top), (int(x0 + cw - 4), by + bh), col, -1)
                cv2.putText(img, f"{c * 3.6:.0f}", (x0, by + bh + 14), FONT, 0.36, (180, 180, 180), 1, cv2.LINE_AA)

        hist = s["hist"]
        pw, ph, py = w - 20, 92, cy + 210
        for series, col in ((hist["target"], ACCENT), (hist["speed"], (255, 255, 255))):
            if len(series) >= 2:
                arr = np.asarray(series, np.float32)
                xs = 10.0 + np.linspace(0.0, pw, len(arr), dtype=np.float32)
                ys = py + ph - np.clip(arr, 0.0, 60.0) * (ph / 60.0)
                cv2.polylines(img, [np.column_stack((xs, ys)).astype(np.int32)], False, col, 2, cv2.LINE_AA)

        cv2.putText(img, f"sim t {s['sim_t']:5.1f} s   |   CARLA 1.0 (UE5)  {self.map_name}",
                    (12, cy + 358), FONT, 0.41, (175, 175, 175), 1, cv2.LINE_AA)

    def _pack_vectors(self, s: dict) -> tuple[int, int, int, int, int]:
        """Pack route quads, AA segments, AA circles, and text labels into tiny pinned arrays."""
        quads = self.quads_pin.numpy()
        segs = self.segs_pin.numpy()
        circs = self.circs_pin.numpy()
        lmeta = self.lbl_meta_pin.numpy()
        ltxt = self.lbl_txt_pin.numpy()
        nq = ns = nc = nl = 0
        ribbon_ymin = TILE

        def add_seg(x0, y0, x1, y1, hw, col, cx0, cy0, cx1, cy1):
            nonlocal ns
            if ns < self.MAX_SEGS:
                segs[ns] = (x0, y0, x1, y1, hw, col[0], col[1], col[2], cx0, cy0, cx1, cy1)
                ns += 1

        def add_circ(cx, cy, ro, ri, col, cx0, cy0, cx1, cy1, is_rect=0.0):
            nonlocal nc
            if nc < self.MAX_CIRCS:
                circs[nc] = (cx, cy, ro, ri, col[0], col[1], col[2], cx0, cy0, cx1, cy1, is_rect)
                nc += 1

        def add_label(text, ox, oy, col, cx0=0, cy0=0, cx1=W, cy1=TILE):
            nonlocal nl
            if nl >= self.MAX_LABELS or not text:
                return
            t = text[:self.MAX_CHARS]
            codes = [max(0, min(95, ord(c) - 32)) for c in t]
            tw = int(sum(self.gwidths_np[c] for c in codes))
            lx0 = max(cx0, int(ox) - 3)
            ly0 = max(cy0, int(oy) - (self.gh - 4) - 2)
            lx1 = min(cx1, int(ox) + tw + 3)
            ly1 = min(cy1, int(oy) + 4)
            if lx1 <= lx0 or ly1 <= ly0:
                return
            lmeta[nl] = (int(ox), int(oy), lx0, ly0, lx1, ly1, len(codes), col[0], col[1], col[2])
            ltxt[nl, :len(codes)] = codes
            nl += 1

        # 1. Predicted route ribbon quads on top camera strip
        route = s["route"]
        if route is not None and len(route) > 1:
            r = np.vstack(([[0.0, 0.0]], route))
            seg_d = np.linalg.norm(np.diff(r, axis=0), axis=1)
            acc = np.concatenate(([0.0], np.cumsum(seg_d)))
            if acc[-1] > 0.4:
                t = np.arange(0.0, acc[-1], 0.4)
                dense = np.column_stack((np.interp(t, acc, r[:, 0]), np.interp(t, acc, r[:, 1])))
                tang = np.gradient(dense, axis=0)
                tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
                nrm = np.column_stack((-tang[:, 1], tang[:, 0]))
                left = np.column_stack((dense - nrm * 0.85, np.full(len(dense), 0.05)))
                right = np.column_stack((dense + nrm * 0.85, np.full(len(dense), 0.05)))
                for i in range(len(self.cams.cams)):
                    pl, pr = self.cams.to_cam(left, i), self.cams.to_cam(right, i)
                    ok = (pl[:, 0] > 0.5) & (pr[:, 0] > 0.5)
                    ul, ur = self.cams.proj(pl, i), self.cams.proj(pr, i)
                    tx0, tx1 = float(i * TILE), float((i + 1) * TILE)
                    for k in range(len(dense) - 1):
                        if ok[k] and ok[k + 1] and nq < self.MAX_QUADS:
                            q = (ul[k, 0], ul[k, 1], ul[k + 1, 0], ul[k + 1, 1],
                                 ur[k + 1, 0], ur[k + 1, 1], ur[k, 0], ur[k, 1])
                            if max(abs(v) for v in q) < 1e5:
                                quads[nq] = (*q, tx0, tx1)
                                ribbon_ymin = min(ribbon_ymin, max(0, int(min(q[1], q[3], q[5], q[7])) - 1))
                                nq += 1

        def add_cam_segs(sa, sb, col, hw):
            for i in range(len(self.cams.cams)):
                u = self.cams.segments_canvas(sa, sb, i)
                tx0, tx1 = float(i * TILE), float((i + 1) * TILE)
                for seg in u:
                    add_seg(seg[0, 0], seg[0, 1], seg[1, 0], seg[1, 1], hw, col, tx0, 0.0, tx1, float(TILE))

        def project_cam_pt(p):
            out = []
            for i in range(len(self.cams.cams)):
                pc = self.cams.to_cam(np.array([p], dtype=np.float64), i)
                if pc[0, 0] < 0.5:
                    continue
                u = self.cams.proj(pc, i)[0]
                if i * TILE <= u[0] < (i + 1) * TILE and 0.0 <= u[1] < TILE:
                    out.append((i, float(u[0]), float(u[1]), float(pc[0, 0])))
            return out

        # 2. Waypoints on camera strip
        wps = s["waypoints"]
        if wps is not None and len(wps) > 0:
            pts = np.column_stack((np.vstack(([[0.0, 0.0]], wps)), np.full(len(wps) + 1, 0.05)))
            add_cam_segs(pts[:-1], pts[1:], WP_C, 1.1)
            for w in wps:
                for i, ux, uy, d in project_cam_pt((w[0], w[1], 0.05)):
                    add_circ(ux, uy, max(3.0, 60.0 / d), 0.0, WP_C, i * TILE, 0.0, (i + 1) * TILE, TILE)
            if math.hypot(wps[-1][0], wps[-1][1]) > 2.0:
                for i, ux, uy, _ in project_cam_pt((wps[-1][0], wps[-1][1], 0.05)):
                    add_label("+2.0 s", ux + 8, uy - 6, WP_C, i * TILE, 0, (i + 1) * TILE, TILE)

        # 3. GPS target point pin
        tp = s["target_points"].get("target_point")
        if tp is not None:
            for i, ux, uy, d in project_cam_pt((tp[0], tp[1], 0.0)):
                top_y = uy - 1500.0 / max(d, 5.0)
                tx0, tx1 = float(i * TILE), float((i + 1) * TILE)
                add_seg(ux, uy, ux, top_y, 1.1, TP_C, tx0, 0.0, tx1, TILE)
                add_circ(ux, top_y, 8.0, 6.0, TP_C, tx0, 0.0, tx1, TILE)
                add_label(f"GPS target {d:.0f} m", ux + 10, top_y + 4, TP_C, int(tx0), 0, int(tx1), TILE)

        # 4. Predicted 3D boxes (camera strip) + 2D BEV boxes
        bev_x0, bev_y0 = 8.0, float(TILE + 8 + 26)
        bev_x1, bev_y1 = bev_x0 + 384.0, bev_y0 + 384.0
        for b in s["boxes"]:
            cls_id = int(b[7])
            name, col, h, plate = BOX_CLASSES.get(cls_id, ("?", (200, 200, 200), 1.0, False))
            corners = _box_corners(b, h)
            e = EDGES[:4] if plate else EDGES
            add_cam_segs(corners[e[:, 0]], corners[e[:, 1]], col, 1.1)
            txt = f"{name} {b[8]:.2f}"
            if cls_id in (0, 1, 4, 6) and abs(b[5]) > 0.5:
                txt += f"  {b[5] * 3.6:.0f} km/h"
            for i, ux, uy, _ in project_cam_pt((b[0], b[1], h + 0.4)):
                add_label(txt, ux - 30, uy, col, i * TILE, 0, (i + 1) * TILE, TILE)
            # BEV 2D box polygon
            bpts = [_bev_px(corners[k, 0], corners[k, 1]) for k in range(4)]
            for k in range(4):
                p0, p1 = bpts[k], bpts[(k + 1) % 4]
                add_seg(bev_x0 + p0[0], bev_y0 + p0[1], bev_x0 + p1[0], bev_y0 + p1[1],
                        1.1, col, bev_x0, bev_y0, bev_x1, bev_y1)

        # 5. BEV overlays: radar detections (tilted X), route, waypoints, target points, ego rect
        rd = s["radar_detections"]
        if rd is not None:
            for x, y, _, valid in rd:
                if valid > 0.5:
                    ux, uy = _bev_px(float(x), float(y))
                    cx, cy = bev_x0 + ux, bev_y0 + uy
                    add_seg(cx - 4.0, cy - 4.0, cx + 4.0, cy + 4.0, 1.1, (40, 40, 255), bev_x0, bev_y0, bev_x1, bev_y1)
                    add_seg(cx - 4.0, cy + 4.0, cx + 4.0, cy - 4.0, 1.1, (40, 40, 255), bev_x0, bev_y0, bev_x1, bev_y1)
        if route is not None and len(route) > 1:
            rpts = [_bev_px(float(x), float(y)) for x, y in route]
            for k in range(len(rpts) - 1):
                add_seg(bev_x0 + rpts[k][0], bev_y0 + rpts[k][1], bev_x0 + rpts[k + 1][0], bev_y0 + rpts[k + 1][1],
                        1.6, ROUTE_C, bev_x0, bev_y0, bev_x1, bev_y1)
        if wps is not None:
            for x, y in wps:
                ux, uy = _bev_px(float(x), float(y))
                add_circ(bev_x0 + ux, bev_y0 + uy, 3.0, 0.0, WP_C, bev_x0, bev_y0, bev_x1, bev_y1)
        for k, rad in (("previous_target_point", 4.0), ("target_point", 7.0), ("next_target_point", 4.0)):
            p = s["target_points"].get(k)
            if p is not None:
                ux, uy = _bev_px(float(p[0]), float(p[1]))
                ux = max(4.0, min(380.0, ux))
                uy = max(4.0, min(380.0, uy))
                add_circ(bev_x0 + ux, bev_y0 + uy, rad + 1.0, max(0.0, rad - 1.0), TP_C, bev_x0, bev_y0, bev_x1, bev_y1)

        # Ego vehicle white rectangle on BEV and LiDAR panels
        ex0, ey0 = _bev_px(2.45, -1.06)
        ex1, ey1 = _bev_px(-2.45, 1.06)
        ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
        ehw, ehh = 0.5 * abs(ex1 - ex0), 0.5 * abs(ey1 - ey0)
        add_circ(bev_x0 + ecx, bev_y0 + ecy, ehw, ehh, (255, 255, 255), bev_x0, bev_y0, bev_x1, bev_y1, is_rect=1.0)

        # 6. LiDAR panel radar input dots + ego rect
        lid_x0, lid_y0 = 400.0, bev_y0
        lid_x1, lid_y1 = lid_x0 + 384.0, bev_y1
        ri = s["radar_input"]
        if ri is not None:
            for x, y in ri[:, :2]:
                if x != 0.0 or y != 0.0:
                    ux, uy = _bev_px(float(x), float(y))
                    add_circ(lid_x0 + ux, lid_y0 + uy, 2.0, 0.0, (60, 255, 60), lid_x0, lid_y0, lid_x1, lid_y1)
        add_circ(lid_x0 + ecx, lid_y0 + ecy, ehw, ehh, (255, 255, 255), lid_x0, lid_y0, lid_x1, lid_y1, is_rect=1.0)

        if s.get("ff"):
            add_label(">> 3x  WAITING", W // 2 - 70, 72, ACCENT, 0, 40, W, 100)

        return nq, ns, nc, nl, ribbon_ymin

    def render_frame_gpu(
        self,
        rgb_chw: torch.Tensor,          # [3, 384, 1152] float32 0..255 RGB (GPU)
        bev_logits: torch.Tensor,       # [12, 320, 384] float/bf16 (GPU)
        lidar_hw: torch.Tensor,         # [320, 384] float32 (GPU)
        sem_logits: torch.Tensor,       # [10, Hs, Ws] float/bf16 (GPU)
        depth_hw: torch.Tensor,         # [Hd, Wd] float/bf16 (GPU)
        meta: dict,
        output_format: str = "nv12",    # "nv12" or "bgr"
    ) -> torch.Tensor:
        """Render the complete 1920x1080 dashboard on GPU; return NV12 or BGR GPU tensor."""
        BX, BY = 32, 8

        # 1-5. Launch heavy GPU neural/sensor panel kernels FIRST (async on GPU while CPU packs the small vectors)
        _, H_in, W_in = rgb_chw.shape
        _bicubic_rgb_chw_to_bgr_canvas_kernel[(triton.cdiv(W, BX), triton.cdiv(TILE, BY))](
            rgb_chw.contiguous(), self.canvas,
            H_in=H_in, W_in=W_in, H_out=TILE, W_out=W, W_canvas=W, TILE_W=TILE, BLOCK_X=BX, BLOCK_Y=BY,
        )
        C_bev, Hb, Wb = bev_logits.shape
        _bev_sem_rot90_lut_kernel[(triton.cdiv(384, BX), triton.cdiv(384, BY))](
            bev_logits.contiguous(), self.bev_lut, self.canvas,
            H_in=Hb, W_in=Wb, C=C_bev, dst_x0=8, dst_y0=TILE + 8 + 26, W_canvas=W, BLOCK_X=BX, BLOCK_Y=BY,
        )
        Hl, Wl = lidar_hw.shape
        _lidar_inferno_rot90_kernel[(triton.cdiv(384, BX), triton.cdiv(384, BY))](
            lidar_hw.contiguous(), self.inferno_lut, self.canvas,
            H_in=Hl, W_in=Wl, dst_x0=400, dst_y0=TILE + 8 + 26, W_canvas=W, BLOCK_X=BX, BLOCK_Y=BY,
        )
        C_sem, Hs, Ws = sem_logits.shape
        _persp_sem_resize_lut_kernel[(triton.cdiv(576, BX), triton.cdiv(192, BY))](
            sem_logits.contiguous(), self.sem_lut, self.canvas,
            H_in=Hs, W_in=Ws, C=C_sem, H_out=192, W_out=576, dst_x0=792, dst_y0=TILE + 8 + 26, W_canvas=W, BLOCK_X=BX, BLOCK_Y=BY,
        )
        Hd, Wd = depth_hw.shape
        _persp_depth_magma_kernel[(triton.cdiv(576, BX), triton.cdiv(192, BY))](
            depth_hw.contiguous(), self.magma_lut, self.canvas, self.inv_log_max,
            H_in=Hd, W_in=Wd, H_out=192, W_out=576, dst_x0=792, dst_y0=TILE + 8 + 218, W_canvas=W, BLOCK_X=BX, BLOCK_Y=BY,
        )

        # 6. While GPU renders panels, CPU packs tiny vectors (~0.1 ms) & tiny 536x384 HUD (~0.25 ms)
        nq, ns, nc, nl, ribbon_ymin = self._pack_vectors(meta)
        self._draw_hud(meta)

        # Async DMA tiny HUD + primitive arrays to GPU (~650 KB total)
        self.canvas[self.hud_y:self.hud_y + self.hud_h, self.hud_x:self.hud_x + self.hud_w].copy_(
            self.hud_pin, non_blocking=True
        )
        if nq > 0:
            self.quads_gpu[:nq].copy_(self.quads_pin[:nq], non_blocking=True)
            rh = TILE - ribbon_ymin
            if rh > 0:
                _ribbon_quads_blend_kernel[(triton.cdiv(W, BX), triton.cdiv(rh, BY))](
                    self.canvas, self.quads_gpu, nq, ribbon_ymin,
                    W_out=W, H_out=TILE, W_canvas=W,
                    col_b=ROUTE_C[0], col_g=ROUTE_C[1], col_r=ROUTE_C[2], alpha=0.45,
                    BLOCK_X=BX, BLOCK_Y=BY,
                )
        if ns > 0:
            self.segs_gpu[:ns].copy_(self.segs_pin[:ns], non_blocking=True)
            _draw_aa_segments_kernel[(ns,)](
                self.canvas, self.segs_gpu, ns, W_canvas=W, H_canvas=H, BLOCK=64,
            )
        if nc > 0:
            self.circs_gpu[:nc].copy_(self.circs_pin[:nc], non_blocking=True)
            _draw_aa_circles_kernel[(nc,)](
                self.canvas, self.circs_gpu, nc, W_canvas=W, H_canvas=H, BLOCK=32,
            )
        if nl > 0:
            self.lbl_meta_gpu[:nl].copy_(self.lbl_meta_pin[:nl], non_blocking=True)
            self.lbl_txt_gpu[:nl].copy_(self.lbl_txt_pin[:nl], non_blocking=True)
            _draw_labels_atlas_kernel[(nl,)](
                self.canvas, self.atlas_gpu, self.gwidths_gpu,
                self.lbl_meta_gpu, self.lbl_txt_gpu, nl,
                W_canvas=W, H_canvas=H, GH=self.gh, GW=self.gw, MAX_CHARS=self.MAX_CHARS, BLOCK_X=64,
            )

        # 7. Final fused static-chrome composite (+ BGR -> NV12 if NV12 output requested)
        if output_format == "nv12":
            nv12 = self._nv12_bufs[self._nv12_idx]
            self._nv12_idx ^= 1
            _composite_static_and_bgr_to_nv12_kernel[(triton.cdiv(W // 2, BX), triton.cdiv(H // 2, BY))](
                self.canvas, self.st_bgr_gpu, self.st_alpha_gpu,
                nv12[:H], nv12[H:],
                H=H, W=W, BLOCK_X=BX, BLOCK_Y=BY,
            )
            return nv12
        else:
            _composite_static_to_bgr_kernel[(triton.cdiv(W, BX), triton.cdiv(H, BY))](
                self.canvas, self.st_bgr_gpu, self.st_alpha_gpu,
                H=H, W=W, BLOCK_X=BX, BLOCK_Y=BY,
            )
            return self.canvas
