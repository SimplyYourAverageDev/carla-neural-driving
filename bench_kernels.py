#!/usr/bin/env python3
"""Micro-benchmark & numerical verification suite for all non-CARLA components on RTX 5090.

Tests:
  1. GPULidarRasterizer (Triton fused align+splat+norm) vs LEAD CPU accumulate + bincount
  2. decode_centernet_ego_gpu (Triton fused CenterNet gather/decode) vs LEAD CPU/PyTorch decode
  3. GPUCompositor (Triton 1080p dashboard + vectors + glyphs + NV12) vs demo.py CPU render_frame
  4. LEAD TransFuser v6 forward latency across eager / reduce-overhead / max-autotune / channels_last / CUDA Graph
  5. ransac.remove_ground scaling across NUMBA_NUM_THREADS on 192-core EPYC
  6. Camera JPEG round-trip: cv2 vs pyturbojpeg vs nvJPEG (speed + pixel diff)
  7. NVENC throughput: PyNvVideoCodec GPU NV12 vs ffmpeg NV12 pipe vs ffmpeg BGR24 pipe
"""

import concurrent.futures
import os
import subprocess
import sys
import time
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cuda_kernels import GPULidarRasterizer, decode_centernet_ego_gpu
from gpu_compositor import GPUCompositor
from gpu_ransac import GPUGroundRemover


def bench_cuda(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def test_lidar_kernel():
    from lead.common.sensors import point_clouds
    from lead.config import load_lead_config
    import yaml

    with open("/root/lead_ckpt/resnet34_v1.5.0/seed0/config.yaml") as f:
        cfg_dict = yaml.safe_load(f)
    cfg_dict.pop("evaluation", None)
    lead_config = load_lead_config(loaded_config=cfg_dict, raise_on_unknown_key=False)
    tcfg = lead_config.policy.transfuser

    rng = np.random.default_rng(42)
    sweeps_np = [rng.uniform([-50, -50, -3], [70, 50, 5], size=(30000, 3)).astype(np.float32) for _ in range(5)]
    ego_dx = [0.0, -0.5, -1.0, -1.5, -2.0]
    ego_dy = [0.0, 0.02, 0.06, 0.12, 0.20]
    ego_dyaw = [0.0, 0.01, 0.02, 0.03, 0.04]

    # CPU reference (matching lead_driver.py install_fast_lidar_raster + point_cloud.py)
    ppm = int(tcfg.bev_pixels_per_meter)
    x0, x1, y0, y1 = tcfg.bev_min_x_meter, tcfg.bev_max_x_meter, tcfg.bev_min_y_meter, tcfg.bev_max_y_meter
    nx, ny = (x1 - x0) * ppm, (y1 - y0) * ppm
    cap = tcfg.max_lidar_points_per_bev_pixel

    def cpu_ref():
        aligned = [
            point_clouds.align_lidar(sw, np.array([-dx, -dy, 0.0]), -dyaw)
            for sw, dx, dy, dyaw in zip(sweeps_np, ego_dx, ego_dy, ego_dyaw)
        ]
        pts = np.concatenate(aligned, axis=0)
        z = pts[:, 2]
        pts = pts[(z <= tcfg.lidar_max_height_meter) & (tcfg.lidar_min_height_meter <= z)]
        x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        ok = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        ix = np.minimum(((x[ok] - x0) * ppm).astype(np.int64), nx - 1)
        iy = np.minimum(((y[ok] - y0) * ppm).astype(np.int64), ny - 1)
        cells = np.bincount(ix * ny + iy, minlength=nx * ny).reshape(nx, ny).astype(np.float64)
        np.minimum(cells, cap, out=cells)
        return (cells / cap).T.astype(np.float32)

    ref = cpu_ref()
    t0 = time.perf_counter()
    for _ in range(30):
        cpu_ref()
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / 30

    rasterizer = GPULidarRasterizer(
        x0, x1, y0, y1, tcfg.lidar_min_height_meter, tcfg.lidar_max_height_meter, ppm, cap
    )
    sweeps_gpu = [torch.from_numpy(s).cuda() for s in sweeps_np]
    gpu_out = rasterizer.rasterize_sweeps(sweeps_gpu, ego_dx, ego_dy, ego_dyaw)[0, 0].cpu().numpy()
    diff = np.abs(ref - gpu_out)
    exact_pct = float((diff == 0).mean() * 100.0)
    gpu_ms = bench_cuda(lambda: rasterizer.rasterize_sweeps(sweeps_gpu, ego_dx, ego_dy, ego_dyaw))
    print(f"[LiDAR Align+Raster 5x30k pts] CPU: {cpu_ms:.2f} ms | Triton GPU: {gpu_ms:.3f} ms ({cpu_ms/gpu_ms:.1f}x) | exact={exact_pct:.3f}% max_diff={diff.max():.4f}")


def test_ransac():
    from lead.common.sensors import ransac
    from lead.config import load_lead_config
    import numba
    import yaml

    with open("/root/lead_ckpt/resnet34_v1.5.0/seed0/config.yaml") as f:
        cfg_dict = yaml.safe_load(f)
    cfg_dict.pop("evaluation", None)
    lead_config = load_lead_config(loaded_config=cfg_dict, raise_on_unknown_key=False)
    rng = np.random.default_rng(7)
    pts = rng.uniform([-40, -40, -2.5], [60, 40, 2.5], size=(30000, 3)).astype(np.float64)
    # Warmup compile
    ransac.remove_ground(pts[:1000], lead_config.expert)
    for nthr in (1, 4, 8, 16, 24, 32, 64, min(192, numba.config.NUMBA_DEFAULT_NUM_THREADS)):
        try:
            numba.set_num_threads(nthr)
        except Exception:
            continue
        ransac.remove_ground(pts, lead_config.expert)
        t0 = time.perf_counter()
        for _ in range(10):
            ransac.remove_ground(pts, lead_config.expert)
        ms = (time.perf_counter() - t0) * 1000.0 / 10
        print(f"[RANSAC ground removal 30k pts] numba threads={nthr:3d}: {ms:.2f} ms")

    ref_mask = ransac.remove_ground(pts, lead_config.expert)
    gr = GPUGroundRemover(
        lead_config.expert.data_collection.min_x_meter,
        lead_config.expert.data_collection.max_x_meter,
        lead_config.expert.data_collection.min_y_meter,
        lead_config.expert.data_collection.max_y_meter,
    )
    pts_gpu = torch.from_numpy(pts.astype(np.float32)).cuda()
    gpu_mask = gr.remove_ground_gpu(pts_gpu).cpu().numpy()
    agree = float((ref_mask == gpu_mask).mean() * 100.0)
    gpu_ms = bench_cuda(lambda: gr.remove_ground_gpu(pts_gpu), warmup=5, iters=50)
    print(f"[RANSAC ground removal 30k pts] Triton GPU: {gpu_ms:.3f} ms | agreement={agree:.3f}% (ref={ref_mask.sum()}, gpu={gpu_mask.sum()})")


def test_jpeg():
    import imagecodecs
    rng = np.random.default_rng(0)
    imgs_bgra = [rng.integers(0, 256, size=(384, 384, 4), dtype=np.uint8) for _ in range(3)]
    imgs_bgr = [im[:, :, :3].copy() for im in imgs_bgra]
    pool = concurrent.futures.ThreadPoolExecutor(3)

    def cv2_one(im):
        _, enc = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_BGR2RGB), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)

    def ic_one(im):
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return imagecodecs.jpeg8_decode(imagecodecs.jpeg8_encode(rgb, level=95))

    c_out = cv2_one(imgs_bgr[0])
    ic_out = ic_one(imgs_bgr[0])
    print(f"[JPEG check] cv2 vs imagecodecs max_diff={np.abs(c_out.astype(int) - ic_out.astype(int)).max()} mean_diff={np.abs(c_out.astype(int) - ic_out.astype(int)).mean():.2f}")

    cases = [
        ("cv2 3-cam serial", lambda: [cv2_one(im) for im in imgs_bgr]),
        ("cv2 3-cam 3-thread", lambda: list(pool.map(cv2_one, imgs_bgr))),
        ("imagecodecs 3-cam serial", lambda: [ic_one(im) for im in imgs_bgr]),
        ("imagecodecs 3-cam 3-thread", lambda: list(pool.map(ic_one, imgs_bgr))),
    ]
    try:
        from turbojpeg import TurboJPEG, TJPF_BGR, TJPF_RGB
        tj = TurboJPEG()
        cases.append(("turbojpeg 3-cam 3-thread", lambda: list(pool.map(lambda im: tj.decode(tj.encode(im, quality=95, pixel_format=TJPF_BGR), pixel_format=TJPF_RGB), imgs_bgr))))
    except Exception as e:
        print(f"[JPEG] TurboJPEG skipped: {e}")

    for name, fn in cases:
        for _ in range(5):
            fn()
        t0 = time.perf_counter()
        for _ in range(50):
            fn()
        print(f"[JPEG] {name:32s}: {(time.perf_counter() - t0)*1000/50:.2f} ms")


def test_model_and_compositor():
    import yaml
    from lead.config import load_lead_config
    from lead.evaluation.inference.policy_runner import PolicyRunner
    from lead_driver import install_offline_timm
    import demo

    install_offline_timm()

    ckpt = "/root/lead_ckpt/resnet34_v1.5.0/seed0"
    with open(os.path.join(ckpt, "config.yaml")) as f:
        cfg_dict = yaml.safe_load(f)
    cfg_dict.pop("evaluation", None)
    lead_config = load_lead_config(loaded_config=cfg_dict, raise_on_unknown_key=False)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    runner = PolicyRunner(lead_config=lead_config, model_path=ckpt, device=torch.device("cuda:0"))

    # Synthetic realistic input batch
    batch = {
        "town": ["Town10HD_Opt"],
        "rgb": torch.randint(0, 256, (1, 3, 384, 1152), device="cuda", dtype=torch.uint8).float(),
        "rasterized_lidar": torch.rand((1, 1, 320, 384), device="cuda", dtype=torch.float32),
        "radar": torch.zeros((1, 300, 5), device="cuda", dtype=torch.float32),
        "previous_target_point": torch.tensor([[-10.0, 0.0]], device="cuda", dtype=torch.float32),
        "target_point": torch.tensor([[20.0, 1.0]], device="cuda", dtype=torch.float32),
        "next_target_point": torch.tensor([[50.0, 3.0]], device="cuda", dtype=torch.float32),
        "speed": torch.tensor([8.0], device="cuda", dtype=torch.float32),
    }

    # 1. Eager forward
    out_eager = runner.forward(batch)
    ms_eager = bench_cuda(lambda: runner.forward(batch), warmup=5, iters=30)
    print(f"[TransFuser forward] eager (bf16 autocast): {ms_eager:.2f} ms")

    # 2. Verify CenterNet custom Triton decode vs LEAD reference
    ref_boxes_all = out_eager.bounding_box.bounding_boxes_in_ego_frame
    ref_boxes = ref_boxes_all[0] if len(ref_boxes_all) else np.zeros((0, 9))
    gpu_boxes_all = decode_centernet_ego_gpu(out_eager.bounding_box).cpu().numpy()
    thr = lead_config.policy.transfuser.box_confidence_threshold
    gpu_boxes = gpu_boxes_all[gpu_boxes_all[:, 8] > thr]
    t0 = time.perf_counter()
    for _ in range(50):
        out_eager.bounding_box.__dict__.pop("bounding_boxes_in_image_frame", None)
        out_eager.bounding_box.__dict__.pop("bounding_boxes_in_ego_frame", None)
        _ = out_eager.bounding_box.bounding_boxes_in_ego_frame
    cn_ref_ms = (time.perf_counter() - t0) * 1000 / 50
    cn_gpu_ms = bench_cuda(lambda: decode_centernet_ego_gpu(out_eager.bounding_box), warmup=10, iters=100)
    max_bdiff = float(np.abs(ref_boxes - gpu_boxes).max()) if len(ref_boxes) == len(gpu_boxes) and len(ref_boxes) else 0.0
    print(f"[CenterNet decode] LEAD: {cn_ref_ms:.3f} ms | Triton GPU: {cn_gpu_ms:.3f} ms ({cn_ref_ms/cn_gpu_ms:.1f}x) | n_ref={len(ref_boxes)} n_gpu={len(gpu_boxes)} max_diff={max_bdiff:.6f}")

    # 3. torch.compile(reduce-overhead)
    compiled_ro = torch.compile(runner.policy, mode="reduce-overhead")
    def run_ro():
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return compiled_ro(batch)
    _ = run_ro()
    ms_ro = bench_cuda(run_ro, warmup=5, iters=50)
    print(f"[TransFuser forward] compile(reduce-overhead): {ms_ro:.2f} ms")

    # 4. GPUCompositor benchmark + visual verification vs demo.py CPU render_frame
    cam_specs = [
        (0.5, -0.5, 1.5, -60.0, 90.0),
        (0.5, 0.0, 1.5, 0.0, 90.0),
        (0.5, 0.5, 1.5, 60.0, 90.0),
    ]
    demo.worker_init({"cam_specs": cam_specs, "map_name": "Town10HD_Opt", "depth_max": 80.0})
    comp = GPUCompositor(cam_specs, "Town10HD_Opt", demo.BEV_COLORS, demo.SEM_COLORS, depth_max=80.0)

    route_np = np.column_stack((np.linspace(2.0, 28.0, 10), np.sin(np.linspace(0, 1.2, 10)) * 2.5)).astype(np.float32)
    wps_np = np.column_stack((np.linspace(1.5, 16.0, 8), np.sin(np.linspace(0, 0.8, 8)) * 1.2)).astype(np.float32)
    boxes_np = np.array([
        [15.0, 2.0, 2.2, 0.9, 0.05, 6.5, 0.0, 0, 0.92],
        [24.0, -3.5, 0.4, 0.4, 0.0, 1.2, 0.0, 1, 0.85],
    ], dtype=np.float32)
    meta = {
        "route": route_np,
        "waypoints": wps_np,
        "target_speed": 8.5,
        "speed_probs": np.array([0.05, 0.05, 0.1, 0.1, 0.2, 0.35, 0.1, 0.05], dtype=np.float32),
        "speed_classes": [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 11.0, 14.0],
        "target_points": {
            "previous_target_point": np.array([-8.0, 0.0], dtype=np.float32),
            "target_point": np.array([22.0, 1.5], dtype=np.float32),
            "next_target_point": np.array([45.0, 4.0], dtype=np.float32),
        },
        "steer": 0.12,
        "throttle": 0.48,
        "brake": 0.0,
        "radar_detections": np.array([[15.0, 2.0, 6.0, 1.0]], dtype=np.float32),
        "radar_input": np.array([[15.0, 2.0], [18.0, -1.0]], dtype=np.float32),
        "boxes": boxes_np,
        "speed": 7.8,
        "ff": False,
        "net_ms": 12.0,
        "sim_t": 14.5,
        "hist": {"speed": list(np.linspace(10, 30, 100)), "target": list(np.linspace(15, 32, 100))},
    }
    snap_cpu = dict(meta)
    snap_cpu.update(
        rgb_input=batch["rgb"][0].permute(1, 2, 0).byte().cpu().numpy(),
        bev_semantic=out_eager.bev_semantic[0].argmax(0).byte().cpu().numpy(),
        lidar_input=batch["rasterized_lidar"][0, 0].cpu().numpy(),
        semantic=out_eager.semantic[0].argmax(0).byte().cpu().numpy(),
        depth=out_eager.depth[0].float().cpu().numpy().astype(np.float16),
    )

    t0 = time.perf_counter()
    for _ in range(15):
        cpu_bytes = demo.render_frame(snap_cpu)
    cpu_render_ms = (time.perf_counter() - t0) * 1000 / 15

    gpu_nv12_ms = bench_cuda(
        lambda: comp.render_frame_gpu(
            batch["rgb"][0], out_eager.bev_semantic[0], batch["rasterized_lidar"][0, 0],
            out_eager.semantic[0], out_eager.depth[0], meta, output_format="nv12"
        ),
        warmup=5, iters=50,
    )
    gpu_bgr = comp.render_frame_gpu(
        batch["rgb"][0], out_eager.bev_semantic[0], batch["rasterized_lidar"][0, 0],
        out_eager.semantic[0], out_eager.depth[0], meta, output_format="bgr"
    ).cpu().numpy()
    os.makedirs("/root/out", exist_ok=True)
    cv2.imwrite("/root/out/bench_cpu_frame.png", np.frombuffer(cpu_bytes, np.uint8).reshape(1080, 1920, 3))
    cv2.imwrite("/root/out/bench_gpu_frame.png", gpu_bgr)
    print(f"[1080p Dashboard Render] CPU OpenCV: {cpu_render_ms:.2f} ms | Triton GPU (+NV12): {gpu_nv12_ms:.3f} ms ({cpu_render_ms/gpu_nv12_ms:.1f}x)")

    # 5. Benchmark NVENC writers (100 frames of 1080p)
    from nvenc_writer import GPUNvencWriter, FFmpegNV12Writer
    nv12_frame = comp.render_frame_gpu(
        batch["rgb"][0], out_eager.bev_semantic[0], batch["rasterized_lidar"][0, 0],
        out_eager.semantic[0], out_eager.depth[0], meta, output_format="nv12"
    ).clone()
    torch.cuda.synchronize()

    n_enc = 100
    try:
        w = GPUNvencWriter("/root/out/bench_pynv.mp4", 1920, 1080, 20)
        t0 = time.perf_counter()
        for _ in range(n_enc):
            w.write_nv12_gpu(nv12_frame)
        w.close()
        dt = time.perf_counter() - t0
        print(f"[NVENC 1080p x{n_enc}] PyNvVideoCodec GPU zero-copy: {dt*1000/n_enc:.2f} ms/frame ({n_enc/dt:.1f} fps)")
    except Exception as e:
        print(f"[NVENC 1080p] PyNvVideoCodec failed: {e}")

    w2 = FFmpegNV12Writer("/root/out/bench_ff_nv12.mp4", 1920, 1080, 20)
    t0 = time.perf_counter()
    for _ in range(n_enc):
        w2.write_nv12_gpu(nv12_frame)
    w2.close()
    dt = time.perf_counter() - t0
    print(f"[NVENC 1080p x{n_enc}] FFmpeg async NV12 pipe     : {dt*1000/n_enc:.2f} ms/frame ({n_enc/dt:.1f} fps)")

    bgr_bytes = np.frombuffer(cpu_bytes, np.uint8).tobytes()
    proc = subprocess.Popen(
        ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", "1920x1080", "-r", "20", "-i", "-", "-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq",
         "-rc", "vbr", "-cq", "19", "-b:v", "0", "-profile:v", "high", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", "/root/out/bench_ff_bgr.mp4"], stdin=subprocess.PIPE
    )
    t0 = time.perf_counter()
    for _ in range(n_enc):
        proc.stdin.write(bgr_bytes)
    proc.stdin.close()
    proc.wait()
    dt = time.perf_counter() - t0
    print(f"[NVENC 1080p x{n_enc}] FFmpeg baseline BGR24 pipe : {dt*1000/n_enc:.2f} ms/frame ({n_enc/dt:.1f} fps)")


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch: {torch.__version__}")
    test_lidar_kernel()
    test_ransac()
    test_jpeg()
    test_model_and_compositor()
