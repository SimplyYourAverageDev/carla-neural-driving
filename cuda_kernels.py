"""Custom Triton GPU kernels accelerating LEAD TransFuser preprocessing and postprocessing.

Kernels:
  1. Fused multi-sweep LiDAR ego-motion alignment + Z/XY filtering + transposed BEV rasterization
     directly into the GPU float32 model input tensor (replaces CPU align_lidar + np.bincount + H2D).
  2. Fused GPU CenterNet local-max + top-k gather + angle/ego-frame box decode
     (replaces 5x permute().contiguous() + gather + CPU numpy loop).
"""

import math
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Fused Multi-Sweep Ego-Motion Alignment + BEV Density Rasterization
# ---------------------------------------------------------------------------

@triton.jit
def _lidar_align_splat_kernel(
    pts_ptr,          # float32 [N, 3] concatenated points across sweeps
    sweep_idx_ptr,    # int32   [N]    which sweep each point belongs to (0..S-1)
    tf_ptr,           # float32 [S, 4] per-sweep (dx, dy, cos_y, sin_y) where y = -dyaw
    grid_ptr,         # int32   [ny * nx] output count grid (already transposed: iy * nx + ix)
    n_points,
    x0: tl.constexpr,
    x1: tl.constexpr,
    y0: tl.constexpr,
    y1: tl.constexpr,
    z_min: tl.constexpr,
    z_max: tl.constexpr,
    ppm: tl.constexpr,
    nx: tl.constexpr,
    ny: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_points

    base = offs * 3
    x = tl.load(pts_ptr + base + 0, mask=mask, other=0.0)
    y = tl.load(pts_ptr + base + 1, mask=mask, other=0.0)
    z = tl.load(pts_ptr + base + 2, mask=mask, other=0.0)

    # Check Z bounds early (alignment is planar in XY, z is unchanged)
    valid = mask & (z >= z_min) & (z <= z_max)

    s = tl.load(sweep_idx_ptr + offs, mask=valid, other=0)
    tbase = s * 4
    dx = tl.load(tf_ptr + tbase + 0, mask=valid, other=0.0)
    dy = tl.load(tf_ptr + tbase + 1, mask=valid, other=0.0)
    cy = tl.load(tf_ptr + tbase + 2, mask=valid, other=1.0)
    sy = tl.load(tf_ptr + tbase + 3, mask=valid, other=0.0)

    # Matches point_clouds.align_lidar(pts, [-dx, -dy, 0], -dyaw):
    # px = x - (-dx) = x + dx, py = y - (-dy) = y + dy
    # ox =  cos(yaw) * px + sin(yaw) * py   (R(yaw).T @ [px, py])
    # oy = -sin(yaw) * px + cos(yaw) * py
    px = x + dx
    py = y + dy
    ox = cy * px + sy * py
    oy = -sy * px + cy * py

    in_bounds = valid & (ox >= x0) & (ox <= x1) & (oy >= y0) & (oy <= y1)

    ix = tl.minimum(((ox - x0) * ppm).to(tl.int32), nx - 1)
    iy = tl.minimum(((oy - y0) * ppm).to(tl.int32), ny - 1)
    # Transposed layout: row = iy, col = ix -> matches (cells / cap).T
    cell_idx = iy * nx + ix
    tl.atomic_add(grid_ptr + cell_idx, 1, mask=in_bounds)


@triton.jit
def _lidar_norm_kernel(
    grid_ptr,     # int32   [ny * nx]
    out_ptr,      # float32 [ny * nx]
    n_cells,
    inv_cap,      # float32 (1.0 / max_lidar_points_per_bev_pixel)
    cap,          # int32   max_lidar_points_per_bev_pixel
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_cells
    c = tl.load(grid_ptr + offs, mask=mask, other=0)
    c = tl.minimum(c, cap)
    tl.store(out_ptr + offs, c.to(tl.float32) * inv_cap, mask=mask)


class GPULidarRasterizer:
    """Reusable GPU buffer & fused Triton kernel for multi-sweep LiDAR BEV rasterization."""

    def __init__(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z_min: float,
        z_max: float,
        ppm: int,
        cap: int,
        device: torch.device | str = "cuda",
        max_points: int = 400_000,
    ):
        self.x0, self.x1 = float(x0), float(x1)
        self.y0, self.y1 = float(y0), float(y1)
        self.z_min, self.z_max = float(z_min), float(z_max)
        self.ppm = int(ppm)
        self.nx = int((x1 - x0) * ppm)
        self.ny = int((y1 - y0) * ppm)
        self.cap = int(cap)
        self.inv_cap = 1.0 / float(cap)
        self.device = torch.device(device)

        self.grid_i32 = torch.empty((self.ny, self.nx), dtype=torch.int32, device=self.device)
        self.out_f32 = torch.empty((1, 1, self.ny, self.nx), dtype=torch.float32, device=self.device)
        self.pts_buf = torch.empty((max_points, 3), dtype=torch.float32, device=self.device)
        self.sidx_buf = torch.empty((max_points,), dtype=torch.int32, device=self.device)
        self.tf_buf = torch.empty((16, 4), dtype=torch.float32, device=self.device)

    def rasterize_sweeps(
        self,
        sweeps_gpu: list[torch.Tensor],
        ego_dx: list[float],
        ego_dy: list[float],
        ego_dyaw: list[float],
    ) -> torch.Tensor:
        """Align and splat a list of already-on-GPU (Ni, 3) float32 sweeps into [1, 1, ny, nx]."""
        self.grid_i32.zero_()
        total = sum(int(t.shape[0]) for t in sweeps_gpu)
        if total == 0:
            self.out_f32.zero_()
            return self.out_f32

        if total > self.pts_buf.shape[0]:
            new_cap = int(total * 1.5)
            self.pts_buf = torch.empty((new_cap, 3), dtype=torch.float32, device=self.device)
            self.sidx_buf = torch.empty((new_cap,), dtype=torch.int32, device=self.device)

        n_sweeps = len(sweeps_gpu)
        tf_host = torch.empty((n_sweeps, 4), dtype=torch.float32)
        cursor = 0
        for i, sw in enumerate(sweeps_gpu):
            n = int(sw.shape[0])
            if n > 0:
                self.pts_buf[cursor:cursor + n].copy_(sw, non_blocking=True)
                self.sidx_buf[cursor:cursor + n].fill_(i)
                cursor += n
            y = -float(ego_dyaw[i])
            tf_host[i, 0] = float(ego_dx[i])
            tf_host[i, 1] = float(ego_dy[i])
            tf_host[i, 2] = math.cos(y)
            tf_host[i, 3] = math.sin(y)

        self.tf_buf[:n_sweeps].copy_(tf_host, non_blocking=True)

        BLOCK = 512
        grid_splat = (triton.cdiv(total, BLOCK),)
        _lidar_align_splat_kernel[grid_splat](
            self.pts_buf,
            self.sidx_buf,
            self.tf_buf,
            self.grid_i32,
            total,
            x0=self.x0,
            x1=self.x1,
            y0=self.y0,
            y1=self.y1,
            z_min=self.z_min,
            z_max=self.z_max,
            ppm=self.ppm,
            nx=self.nx,
            ny=self.ny,
            BLOCK=BLOCK,
        )

        n_cells = self.nx * self.ny
        grid_norm = (triton.cdiv(n_cells, BLOCK),)
        _lidar_norm_kernel[grid_norm](
            self.grid_i32,
            self.out_f32,
            n_cells,
            self.inv_cap,
            self.cap,
            BLOCK=BLOCK,
        )
        return self.out_f32


# ---------------------------------------------------------------------------
# 2. Fused GPU CenterNet Decode (avoids 5x permute().contiguous() + CPU loop)
# ---------------------------------------------------------------------------

@triton.jit
def _centernet_gather_ego_kernel(
    topk_inds_ptr,     # int64   [K] flat spatial indices (y * W + x)
    topk_clses_ptr,    # int64   [K]
    topk_scores_ptr,   # float32 [K]
    wh_ptr,            # float32 [2, H*W]
    offset_ptr,        # float32 [2, H*W]
    yaw_cls_ptr,       # float32 [N_YAW, H*W]
    yaw_res_ptr,       # float32 [1, H*W]
    vel_ptr,           # float32 [1, H*W]
    out_ptr,           # float32 [K, 9] (x, y, w, h, yaw, vel, brake, cls, score) in ego frame
    HW,
    W,
    min_x,
    min_y,
    angle_per_class,
    has_vel: tl.constexpr,
    N_YAW: tl.constexpr,
    K: tl.constexpr,
):
    k = tl.program_id(0)
    if k >= K:
        return
    idx = tl.load(topk_inds_ptr + k)
    cls_id = tl.load(topk_clses_ptr + k).to(tl.float32)
    score = tl.load(topk_scores_ptr + k)

    ty = (idx // W).to(tl.float32)
    tx = (idx % W).to(tl.float32)

    off_x = tl.load(offset_ptr + 0 * HW + idx)
    off_y = tl.load(offset_ptr + 1 * HW + idx)
    w = tl.load(wh_ptr + 0 * HW + idx)
    h = tl.load(wh_ptr + 1 * HW + idx)

    # Argmax over N_YAW yaw bins directly without materializing transposed tensor
    best_val = -1e30
    best_bin = 0
    for b in tl.static_range(0, N_YAW):
        v = tl.load(yaw_cls_ptr + b * HW + idx)
        is_better = v > best_val
        best_val = tl.where(is_better, v, best_val)
        best_bin = tl.where(is_better, b, best_bin)

    yres = tl.load(yaw_res_ptr + idx)
    yaw = best_bin.to(tl.float32) * angle_per_class + yres
    pi = 3.141592653589793
    yaw = tl.where(yaw > pi, yaw - 2.0 * pi, yaw)

    vel = tl.load(vel_ptr + idx) if has_vel else 0.0

    # Matches: batch_bboxes[:, :, :4] *= ppm followed by box_rows_to_ego_frame (/ ppm + [min_x, min_y])
    ex = tx + off_x + min_x
    ey = ty + off_y + min_y

    ob = k * 9
    tl.store(out_ptr + ob + 0, ex)
    tl.store(out_ptr + ob + 1, ey)
    tl.store(out_ptr + ob + 2, w)
    tl.store(out_ptr + ob + 3, h)
    tl.store(out_ptr + ob + 4, yaw)
    tl.store(out_ptr + ob + 5, vel)
    tl.store(out_ptr + ob + 6, 0.0)
    tl.store(out_ptr + ob + 7, cls_id)
    tl.store(out_ptr + ob + 8, score)


def decode_centernet_ego_gpu(
    bbox_pred,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode CenterNetBoundingBoxPrediction directly into [K, 9] ego-frame float32 GPU tensor.

    Matches LEAD's CenterNetBoundingBoxPrediction.bounding_boxes_in_ego_frame (for batch size 1),
    before confidence thresholding. Returns GPU tensor [K, 9].
    """
    cfg = bbox_pred.lead_config.policy.transfuser
    k = int(cfg.max_center_net_detections)
    kernel = int(cfg.center_net_max_pooling_kernel_size)
    pad = (kernel - 1) // 2

    heat = bbox_pred.center_heatmap_pred.float()
    hmax = torch.nn.functional.max_pool2d(heat, kernel, stride=1, padding=pad)
    scores = torch.where(hmax == heat, heat, torch.zeros_like(heat))

    _, _, H, W = scores.shape
    HW = H * W
    topk_scores, topk_inds_all = torch.topk(scores.reshape(-1), k)
    topk_clses = torch.div(topk_inds_all, HW, rounding_mode="trunc")
    topk_inds = topk_inds_all % HW

    if out_buf is None or out_buf.shape != (k, 9):
        out_buf = torch.empty((k, 9), dtype=torch.float32, device=heat.device)

    wh = bbox_pred.wh_pred[0].float().contiguous()
    offset = bbox_pred.offset_pred[0].float().contiguous()
    yaw_cls = bbox_pred.yaw_class_pred[0].float().contiguous()
    yaw_res = bbox_pred.yaw_res_pred[0].float().contiguous()
    has_vel = bbox_pred.velocity_pred is not None and bool(cfg.predict_box_velocity)
    vel = bbox_pred.velocity_pred[0].float().contiguous() if has_vel else yaw_res

    n_yaw = int(cfg.num_yaw_bins)
    angle_per_class = 2.0 * math.pi / float(n_yaw)

    _centernet_gather_ego_kernel[(k,)](
        topk_inds,
        topk_clses,
        topk_scores,
        wh,
        offset,
        yaw_cls,
        yaw_res,
        vel,
        out_buf,
        HW,
        W,
        float(cfg.bev_min_x_meter),
        float(cfg.bev_min_y_meter),
        angle_per_class,
        has_vel=has_vel,
        N_YAW=n_yaw,
        K=k,
    )
    return out_buf
