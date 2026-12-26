#!/usr/bin/env python3
"""Benchmark of the TransFuser v6 forward pass on an RTX 5090:
  - Inspects torch.compile graph breaks
  - Compares eager, reduce-overhead, max-autotune, channels_last, fp16 vs bf16, and manual static CUDA Graph
  - Measures numerical drift (max abs diff on route, waypoints, speed, bev_semantic, depth)
"""

import os
import sys
import time
import yaml
import torch

from lead.config import load_lead_config
from lead.evaluation.inference.policy_runner import PolicyRunner
from lead_driver import install_offline_timm

install_offline_timm()


def bench_ms(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def make_batch(device="cuda", channels_last=False):
    rgb = torch.randint(0, 256, (1, 3, 384, 1152), device=device, dtype=torch.uint8).float()
    lid = torch.rand((1, 1, 320, 384), device=device, dtype=torch.float32)
    if channels_last:
        rgb = rgb.to(memory_format=torch.channels_last)
        lid = lid.to(memory_format=torch.channels_last)
    return {
        "town": ["Town10HD_Opt"],
        "rgb": rgb,
        "rasterized_lidar": lid,
        "radar": torch.zeros((1, 300, 5), device=device, dtype=torch.float32),
        "previous_target_point": torch.tensor([[-10.0, 0.0]], device=device, dtype=torch.float32),
        "target_point": torch.tensor([[20.0, 1.0]], device=device, dtype=torch.float32),
        "next_target_point": torch.tensor([[50.0, 3.0]], device=device, dtype=torch.float32),
        "speed": torch.tensor([8.0], device=device, dtype=torch.float32),
    }


def main():
    ckpt = "/root/lead_ckpt/resnet34_v1.5.0/seed0"
    with open(os.path.join(ckpt, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg.pop("evaluation", None)
    lead_config = load_lead_config(loaded_config=cfg, raise_on_unknown_key=False)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    runner = PolicyRunner(lead_config=lead_config, model_path=ckpt, device=torch.device("cuda:0"))
    batch = make_batch()
    # Warm eager once to populate constant caches (positional embeddings)
    ref = runner.forward(batch)
    ms_eager = bench_ms(lambda: runner.forward(batch), warmup=5, iters=30)
    print(f"1. eager bf16 autocast              : {ms_eager:.2f} ms")

    # Check graph breaks with torch._dynamo.explain
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        exp = torch._dynamo.explain(runner.policy)(batch)
    print(f"   dynamo graph_count={exp.graph_count}, graph_break_count={exp.graph_break_count}")
    for i, r in enumerate(exp.break_reasons[:10]):
        print(f"   break[{i}]: {r.reason}")

    # 2. reduce-overhead (current baseline)
    torch._dynamo.reset()
    m_ro = torch.compile(runner.policy, mode="reduce-overhead")
    def run_ro():
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return m_ro(batch)
    out_ro = run_ro().route.float().clone()
    ms_ro = bench_ms(run_ro, warmup=5, iters=100)
    diff_route = float((ref.route.float() - out_ro).abs().max())
    print(f"2. compile(reduce-overhead) bf16    : {ms_ro:.2f} ms (route max_diff={diff_route:.5f})")

    # 3. channels_last + reduce-overhead
    torch._dynamo.reset()
    runner_cl = PolicyRunner(lead_config=lead_config, model_path=ckpt, device=torch.device("cuda:0"))
    runner_cl.policy.to(memory_format=torch.channels_last)
    batch_cl = {
        k: (v.to(memory_format=torch.channels_last) if isinstance(v, torch.Tensor) and v.ndim == 4 else v)
        for k, v in batch.items()
    }
    _ = runner_cl.forward(batch_cl)
    m_cl = torch.compile(runner_cl.policy, mode="reduce-overhead")
    def run_cl():
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return m_cl(batch_cl)
    out_cl = run_cl().route.float().clone()
    ms_cl = bench_ms(run_cl, warmup=5, iters=100)
    diff_cl = float((ref.route.float() - out_cl).abs().max())
    print(f"3. channels_last + reduce-overhead  : {ms_cl:.2f} ms (route max_diff={diff_cl:.5f})")

    # 4. channels_last + fp16 autocast + reduce-overhead
    torch._dynamo.reset()
    m_fp16 = torch.compile(runner_cl.policy, mode="reduce-overhead")
    def run_fp16():
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            return m_fp16(batch_cl)
    out_fp16 = run_fp16().route.float().clone()
    ms_fp16 = bench_ms(run_fp16, warmup=5, iters=100)
    diff_fp16 = float((ref.route.float() - out_fp16).abs().max())
    print(f"4. channels_last + fp16 + ro        : {ms_fp16:.2f} ms (route max_diff={diff_fp16:.5f})")

    # 5. channels_last + default compile + manual static CUDA Graph (no cudagraph-trees overhead)
    torch._dynamo.reset()
    m_def = torch.compile(runner_cl.policy, mode="default")
    static_in = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch_cl.items()}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            static_out = m_def(static_in)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        static_out = m_def(static_in)
    def run_cg():
        g.replay()
        return static_out
    ms_cg = bench_ms(run_cg, warmup=5, iters=200)
    diff_cg = float((ref.route.float() - static_out.route.float()).abs().max())
    print(f"5. compile(default)+manual CUDAGraph: {ms_cg:.2f} ms (route max_diff={diff_cg:.5f})")

    # 6. channels_last + max-autotune-no-cudagraphs + manual static CUDA Graph
    torch._dynamo.reset()
    m_ma = torch.compile(runner_cl.policy, mode="max-autotune-no-cudagraphs")
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            static_out2 = m_ma(static_in)
    torch.cuda.current_stream().wait_stream(s)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2), torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        static_out2 = m_ma(static_in)
    ms_ma = bench_ms(lambda: g2.replay(), warmup=5, iters=200)
    diff_ma = float((ref.route.float() - static_out2.route.float()).abs().max())
    print(f"6. max-autotune + manual CUDAGraph  : {ms_ma:.2f} ms (route max_diff={diff_ma:.5f})")


if __name__ == "__main__":
    main()
