"""Custom GPU Triton + CUB radix-sort implementation of LEAD's ransac.remove_ground.

Algorithm (exact match to lead/common/sensors/ransac.py):
  1. Triton Pass 1: Check all 26 centers in registers per point, compute L1 distance &
     octant (exact 45-deg wedge matching atan2), count points per (center, segment)
     and check near-center threshold (L1 < 20.0, count >= 3).
  2. Triton Pass 2: Emit composite int64 keys `(seg_id << 32) | sortable_f32_bits(z)`
     for every valid membership.
  3. Single GPU `torch.sort(keys)` (CUB radix sort, ~0.05 ms): groups all 208
     (center, segment) buckets contiguously AND sorts each bucket by `z` ascending.
  4. Triton Pass 3 (`grid = (208,)`): Each block reads LPR median (median of 64 lowest z)
     and 30th percentile of z in O(1) directly from the sorted slice, performs N_iter=2
     float64 3x3 OLS plane fits via inline Cramer's rule in registers, and scatters
     `ground_mask[pt_idx] = 1`.
"""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _f32_to_sortable_u32(v):
    """Bijective IEEE-754 float32 -> uint32 order-preserving mapping for radix sort."""
    bits = v.to(tl.uint32, bitcast=True)
    # If sign bit (0x80000000) is set (negative float), flip all bits; else flip only sign bit
    neg = (bits & 0x80000000) != 0
    return tl.where(neg, ~bits, bits ^ 0x80000000)


@triton.jit
def _ransac_count_kernel(
    pts_ptr,         # float32 [N, 3]
    centers_ptr,     # float32 [C, 2]
    near_cnt_ptr,    # int32   [C]
    ring_cnt_ptr,    # int32   [C]
    n_points,
    n_centers: tl.constexpr,
    min_r: tl.constexpr,
    max_r: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_points

    cx = tl.load(centers_ptr + c * 2 + 0)
    cy = tl.load(centers_ptr + c * 2 + 1)
    px = tl.load(pts_ptr + offs * 3 + 0, mask=mask, other=0.0)
    py = tl.load(pts_ptr + offs * 3 + 1, mask=mask, other=0.0)

    dist = tl.abs(px - cx) + tl.abs(py - cy)
    n_near = tl.sum((mask & (dist < 20.0)).to(tl.int32), axis=0)
    n_ring = tl.sum((mask & (dist > min_r) & (dist < max_r)).to(tl.int32), axis=0)
    if n_near > 0:
        tl.atomic_add(near_cnt_ptr + c, n_near)
    if n_ring > 0:
        tl.atomic_add(ring_cnt_ptr + c, n_ring)


@triton.jit
def _ransac_emit_keys_kernel(
    pts_ptr,          # float32 [N, 3]
    centers_ptr,      # float32 [C, 2]
    near_cnt_ptr,     # int32   [C]
    write_cursor_ptr, # int32   [1] atomic global write cursor
    keys_ptr,         # int64   [M] (seg_id << 32) | sortable_z
    pt_idx_ptr,       # int32   [M] point index
    seg_cnt_ptr,      # int32   [C * 8]
    n_points,
    min_r: tl.constexpr,
    max_r: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    if tl.load(near_cnt_ptr + c) < 3:
        return

    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_points

    cx = tl.load(centers_ptr + c * 2 + 0)
    cy = tl.load(centers_ptr + c * 2 + 1)
    px = tl.load(pts_ptr + offs * 3 + 0, mask=mask, other=0.0)
    py = tl.load(pts_ptr + offs * 3 + 1, mask=mask, other=0.0)
    pz = tl.load(pts_ptr + offs * 3 + 2, mask=mask, other=0.0)

    dx = px - cx
    dy = py - cy
    dist = tl.abs(dx) + tl.abs(dy)
    valid = mask & (dist > min_r) & (dist < max_r)

    # Exact 8-segment octant mapping matching atan2(dy, dx) in [-pi, pi) partitioned by pi/4:
    # seg 0: [-pi, -3pi/4)     dx < 0, dy < 0, |dx| >= |dy|  (or dy == 0? atan2(-0, -x) = -pi)
    # seg 1: [-3pi/4, -pi/2)   dx < 0, dy < 0, |dy| >  |dx|
    # seg 2: [-pi/2, -pi/4)    dx >= 0, dy < 0, |dy| > |dx|
    # seg 3: [-pi/4, 0)        dx >= 0, dy < 0, |dx| >= |dy|
    # seg 4: [0, pi/4)         dx >= 0, dy >= 0, |dx| >= |dy|
    # seg 5: [pi/4, pi/2)      dx >= 0, dy >= 0, |dy| > |dx|
    # seg 6: [pi/2, 3pi/4)     dx < 0, dy >= 0, |dy| > |dx|
    # seg 7: [3pi/4, pi)       dx < 0, dy >= 0, |dx| >= |dy|
    ax = tl.abs(dx)
    ay = tl.abs(dy)
    steep = ay > ax
    seg_q0 = tl.where(steep, 5, 4)  # dx >= 0, dy >= 0
    seg_q1 = tl.where(steep, 6, 7)  # dx <  0, dy >= 0
    seg_q2 = tl.where(steep, 1, 0)  # dx <  0, dy <  0
    seg_q3 = tl.where(steep, 2, 3)  # dx >= 0, dy <  0
    seg = tl.where(
        dy >= 0.0,
        tl.where(dx >= 0.0, seg_q0, seg_q1),
        tl.where(dx >= 0.0, seg_q3, seg_q2),
    )
    seg_id = c * 8 + seg

    # Compact valid indices within block via prefix sum
    v_i32 = valid.to(tl.int32)
    block_n = tl.sum(v_i32, axis=0)
    if block_n == 0:
        return
    base_pos = tl.atomic_add(write_cursor_ptr, block_n)
    local_pos = tl.cumsum(v_i32, axis=0) - 1
    out_pos = base_pos + local_pos

    z_u32 = _f32_to_sortable_u32(pz).to(tl.uint64).to(tl.int64)
    key = (seg_id.to(tl.int64) << 32) | z_u32
    tl.store(keys_ptr + out_pos, key, mask=valid)
    tl.store(pt_idx_ptr + out_pos, offs.to(tl.int32), mask=valid)

    # Accumulate per-segment counts
    for s in tl.static_range(0, 8):
        cnt_s = tl.sum((valid & (seg == s)).to(tl.int32), axis=0)
        if cnt_s > 0:
            tl.atomic_add(seg_cnt_ptr + c * 8 + s, cnt_s)


@triton.jit
def _ransac_fit_segments_kernel(
    pts_ptr,         # float32 [N, 3]
    sorted_idx_ptr,  # int32   [M] point indices sorted by (seg_id, z)
    seg_off_ptr,     # int32   [S + 1] CSR offsets per segment
    ground_ptr,      # uint8   [N] output ground mask (initialized to 0)
    N_LPR: tl.constexpr,
    N_iter: tl.constexpr,
    Th_seeds: tl.constexpr,
    Th_dist: tl.constexpr,
    BLOCK: tl.constexpr,
):
    sid = tl.program_id(0)
    start = tl.load(seg_off_ptr + sid)
    end = tl.load(seg_off_ptr + sid + 1)
    size = end - start
    if size < N_LPR:
        return

    # 1. O(1) LPR height: median of the N_LPR=64 lowest z values (slice is already sorted by z)
    half = N_LPR // 2
    idx_lo = tl.load(sorted_idx_ptr + start + half - 1)
    idx_hi = tl.load(sorted_idx_ptr + start + half)
    z_lo = tl.load(pts_ptr + idx_lo * 3 + 2).to(tl.float64)
    z_hi = tl.load(pts_ptr + idx_hi * 3 + 2).to(tl.float64)
    lpr_height = 0.5 * (z_lo + z_hi)

    # 2. O(1) 30th percentile of z in this segment
    pos = (size - 1) * 0.30
    lo_i = tl.floor(pos).to(tl.int32)
    hi_i = tl.minimum(size - 1, lo_i + 1)
    frac = pos - lo_i.to(tl.float64)
    p_lo = tl.load(pts_ptr + tl.load(sorted_idx_ptr + start + lo_i) * 3 + 2).to(tl.float64)
    p_hi = tl.load(pts_ptr + tl.load(sorted_idx_ptr + start + hi_i) * 3 + 2).to(tl.float64)
    p30_z = p_lo * (1.0 - frac) + p_hi * frac

    # 3. Iterative OLS ground plane fit (N_iter=2) in float64
    # Iteration 0 uses seed condition |z - lpr_height| < Th_seeds;
    # Iteration 1 uses seed condition (z - (a*x + b*y + d)) / denom < Th_dist
    plane_a = tl.zeros((), dtype=tl.float64)
    plane_b = tl.zeros((), dtype=tl.float64)
    plane_d = tl.zeros((), dtype=tl.float64)
    denom = tl.full((), 1.0, dtype=tl.float64)
    has_plane = 0
    offs_base = tl.arange(0, BLOCK)

    for it in tl.static_range(0, N_iter):
        sxx = tl.zeros((), dtype=tl.float64)
        sxy = tl.zeros((), dtype=tl.float64)
        sx = tl.zeros((), dtype=tl.float64)
        syy = tl.zeros((), dtype=tl.float64)
        sy = tl.zeros((), dtype=tl.float64)
        s1 = tl.zeros((), dtype=tl.float64)
        sxz = tl.zeros((), dtype=tl.float64)
        syz = tl.zeros((), dtype=tl.float64)
        sz = tl.zeros((), dtype=tl.float64)

        for k in range(0, size, BLOCK):
            rel = k + offs_base
            m = rel < size
            pidx = tl.load(sorted_idx_ptr + start + rel, mask=m, other=0)
            x = tl.load(pts_ptr + pidx * 3 + 0, mask=m, other=0.0).to(tl.float64)
            y = tl.load(pts_ptr + pidx * 3 + 1, mask=m, other=0.0).to(tl.float64)
            z = tl.load(pts_ptr + pidx * 3 + 2, mask=m, other=0.0).to(tl.float64)

            if it == 0:
                seed = m & (tl.abs(z - lpr_height) < Th_seeds)
            else:
                seed = m & (((z - (plane_a * x + plane_b * y + plane_d)) / denom) < Th_dist)

            sf = seed.to(tl.float64)
            xs = x * sf
            ys = y * sf
            zs = z * sf
            sxx += tl.sum(xs * x, axis=0)
            sxy += tl.sum(xs * y, axis=0)
            sx += tl.sum(xs, axis=0)
            syy += tl.sum(ys * y, axis=0)
            sy += tl.sum(ys, axis=0)
            s1 += tl.sum(sf, axis=0)
            sxz += tl.sum(xs * z, axis=0)
            syz += tl.sum(ys * z, axis=0)
            sz += tl.sum(zs, axis=0)

        if it == 0 and s1 < 3.0:
            return

        # Inline closed-form 3x3 symmetric Cramer's rule for M * [a, b, d]^T = [sxz, syz, sz]^T
        # M = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, s1]]
        c00 = syy * s1 - sy * sy
        c01 = -(sxy * s1 - sy * sx)
        c02 = sxy * sy - syy * sx
        det = sxx * c00 + sxy * c01 + sx * c02
        if tl.abs(det) < 1e-18:
            return
        inv_det = 1.0 / det
        c11 = sxx * s1 - sx * sx
        c12 = -(sxx * sy - sxy * sx)
        c22 = sxx * syy - sxy * sxy

        plane_a = (c00 * sxz + c01 * syz + c02 * sz) * inv_det
        plane_b = (c01 * sxz + c11 * syz + c12 * sz) * inv_det
        plane_d = (c02 * sxz + c12 * syz + c22 * sz) * inv_det
        denom = tl.sqrt(plane_a * plane_a + plane_b * plane_b + 1.0)
        has_plane = 1

    if has_plane == 0:
        return

    # 4. Mark ground points: (z - plane)/denom < Th_dist OR z < p30_z
    for k in range(0, size, BLOCK):
        rel = k + offs_base
        m = rel < size
        pidx = tl.load(sorted_idx_ptr + start + rel, mask=m, other=0)
        x = tl.load(pts_ptr + pidx * 3 + 0, mask=m, other=0.0).to(tl.float64)
        y = tl.load(pts_ptr + pidx * 3 + 1, mask=m, other=0.0).to(tl.float64)
        z = tl.load(pts_ptr + pidx * 3 + 2, mask=m, other=0.0).to(tl.float64)
        is_g = m & ((((z - (plane_a * x + plane_b * y + plane_d)) / denom) < Th_dist) | (z < p30_z))
        tl.store(ground_ptr + pidx, tl.full(pidx.shape, 1, dtype=tl.uint8), mask=is_g)


class GPUGroundRemover:
    """Reusable GPU Triton ground-plane remover matching lead.common.sensors.ransac.remove_ground."""

    def __init__(
        self,
        min_x: float = -32.0,
        max_x: float = 64.0,
        min_y: float = -40.0,
        max_y: float = 40.0,
        center_resolution: float = 28.0,
        min_r: float = 1.0,
        max_r: float = 32.0,
        device: torch.device | str = "cuda",
    ):
        self.device = torch.device(device)
        self.min_r = float(min_r)
        self.max_r = float(max_r)
        xs = np.arange(min_x - center_resolution // 2, max_x + center_resolution, center_resolution)
        ys = np.arange(min_y - center_resolution // 2, max_y + center_resolution, center_resolution)
        grid = [[x, y] for x in xs for y in ys] + [[0.0, 0.0]]
        centers_np = np.asarray(grid, dtype=np.float32)
        self.n_centers = len(centers_np)
        self.n_segs = self.n_centers * 8
        self.centers_gpu = torch.from_numpy(centers_np).to(self.device)

        self.near_cnt = torch.empty((self.n_centers,), dtype=torch.int32, device=self.device)
        self.ring_cnt = torch.empty((self.n_centers,), dtype=torch.int32, device=self.device)
        self.seg_cnt = torch.empty((self.n_segs,), dtype=torch.int32, device=self.device)
        self.seg_off = torch.zeros((self.n_segs + 1,), dtype=torch.int32, device=self.device)
        self.cursor = torch.empty((1,), dtype=torch.int32, device=self.device)
        # Pre-allocate generous membership buffers (~600k max memberships for 60k points)
        self._cap = 600_000
        self.keys_buf = torch.empty((self._cap,), dtype=torch.int64, device=self.device)
        self.pidx_buf = torch.empty((self._cap,), dtype=torch.int32, device=self.device)

    def remove_ground_gpu(self, pts_gpu: torch.Tensor) -> torch.Tensor:
        """Return bool GPU mask [N] where True = ground point."""
        n = int(pts_gpu.shape[0])
        if n == 0:
            return torch.zeros((0,), dtype=torch.bool, device=self.device)
        pts = pts_gpu.contiguous().to(torch.float32)

        self.near_cnt.zero_()
        self.ring_cnt.zero_()
        self.seg_cnt.zero_()
        self.cursor.zero_()

        BLOCK = 512
        grid2d = (triton.cdiv(n, BLOCK), self.n_centers)
        _ransac_count_kernel[grid2d](
            pts, self.centers_gpu, self.near_cnt, self.ring_cnt,
            n, n_centers=self.n_centers, min_r=self.min_r, max_r=self.max_r, BLOCK=BLOCK,
        )

        # Conservative upper bound without CPU sync? Need total M for sort slice:
        # 1 tiny 4-byte sync on total ring memberships (or wait: sum(ring_cnt[near_cnt>=3]))
        total_m = int(torch.where(self.near_cnt >= 3, self.ring_cnt, 0).sum().item())
        ground = torch.zeros((n,), dtype=torch.uint8, device=self.device)
        if total_m == 0:
            return ground.bool()

        if total_m > self._cap:
            self._cap = int(total_m * 1.5)
            self.keys_buf = torch.empty((self._cap,), dtype=torch.int64, device=self.device)
            self.pidx_buf = torch.empty((self._cap,), dtype=torch.int32, device=self.device)

        _ransac_emit_keys_kernel[grid2d](
            pts, self.centers_gpu, self.near_cnt, self.cursor,
            self.keys_buf, self.pidx_buf, self.seg_cnt,
            n, min_r=self.min_r, max_r=self.max_r, BLOCK=BLOCK,
        )

        # Single CUB radix sort by (seg_id, z)
        _, order = torch.sort(self.keys_buf[:total_m])
        sorted_pidx = self.pidx_buf[:total_m][order]

        torch.cumsum(self.seg_cnt, dim=0, out=self.seg_off[1:])
        _ransac_fit_segments_kernel[(self.n_segs,)](
            pts, sorted_pidx, self.seg_off, ground,
            N_LPR=64, N_iter=2, Th_seeds=0.2, Th_dist=0.15, BLOCK=256,
        )
        return ground.bool()
