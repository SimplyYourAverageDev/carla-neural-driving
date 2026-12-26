"""Zero-copy GPU NVENC video writer (PyNvVideoCodec -> MP4) with NV12 ffmpeg fallback.

Eliminates demo.py's 6.2 MB/frame BGR24 CPU pipe + swscale YUV conversion:
  - Mode 1 (preferred): PyNvVideoCodec encodes GPU NV12 tensor directly on NVENC hardware
    (pixels never leave the GPU), piping only ~40 KB/frame H.264 Annex-B packets to
    `ffmpeg -c:v copy` for faststart MP4 muxing.
  - Mode 2 (fallback): Pipes GPU-converted NV12 (3.1 MB/frame, 2x smaller than BGR24,
    zero CPU swscale) from pinned host memory asynchronously to `/usr/bin/ffmpeg h264_nvenc`.
"""

import queue
import subprocess
import threading
import torch


class _NV12CudaFrame:
    """CUDA Array Interface wrapper for a contiguous [H + H//2, W] uint8 NV12 GPU tensor."""

    def __init__(self, nv12_gpu: torch.Tensor, width: int, height: int):
        assert nv12_gpu.is_cuda and nv12_gpu.dtype == torch.uint8 and nv12_gpu.is_contiguous()
        self._buf = nv12_gpu
        self._y = nv12_gpu[:height]
        self._uv = nv12_gpu[height:]
        self._y_cai = _PlaneCAI(self._y)
        self._uv_cai = _PlaneCAI(self._uv)

    def cuda(self):
        return [self._y_cai, self._uv_cai]


class _PlaneCAI:
    def __init__(self, tensor: torch.Tensor):
        self._t = tensor
        self.__cuda_array_interface__ = tensor.__cuda_array_interface__


class GPUNvencWriter:
    """Zero-copy GPU NV12 -> PyNvVideoCodec H.264 NVENC -> MP4 remuxer."""

    def __init__(
        self,
        out_path: str,
        width: int = 1920,
        height: int = 1080,
        fps: int = 20,
        preset: str = "p6",
        cq: int = 19,
        bitrate: int = 12_000_000,
    ):
        if not _nvenc_available():
            raise RuntimeError("h264_nvenc unavailable in this container (skipping PyNvVideoCodec)")
        import PyNvVideoCodec as nvc

        self.width = width
        self.height = height
        self.fps = fps
        self.out_path = out_path

        # Create GPU-input H.264 NVENC encoder (zero D2H of raw frames)
        # Note: PyNvVideoCodec 2.x uses constqp/vbr + tuning_info
        self.enc = nvc.CreateEncoder(
            width=width,
            height=height,
            fmt="NV12",
            usecpuinputbuffer=False,
            codec="h264",
            preset=preset,
            tuning_info="high_quality",
            rc="vbr",
            bitrate=bitrate,
            maxbitrate=bitrate * 2,
            fps=fps,
            gop=fps * 2,
        )

        # Lightweight pure stream-copy remuxer: 0% GPU, ~0.1% CPU
        self.mux = subprocess.Popen(
            [
                "/usr/bin/ffmpeg", "-y", "-loglevel", "error",
                "-f", "h264", "-r", str(fps), "-i", "-",
                "-c:v", "copy", "-movflags", "+faststart", out_path,
            ],
            stdin=subprocess.PIPE,
        )
        self._q: queue.Queue = queue.Queue(maxsize=64)
        self._frames = 0
        self._err: BaseException | None = None
        self._writer = threading.Thread(target=self._mux_loop, daemon=True)
        self._writer.start()

    @property
    def frames_written(self) -> int:
        return self._frames

    def _mux_loop(self):
        try:
            while True:
                pkt = self._q.get()
                if pkt is None:
                    break
                if pkt:
                    self.mux.stdin.write(pkt)
        except BaseException as e:
            self._err = e

    @staticmethod
    def _extract_bytes(res) -> bytes:
        if not res:
            return b""
        if isinstance(res, (bytes, bytearray, memoryview)):
            return bytes(res)
        # PyNvVideoCodec 2.2+ may return list of packet dicts or bytearray
        if isinstance(res, list):
            parts = []
            for item in res:
                if isinstance(item, dict) and "data" in item:
                    parts.append(bytes(item["data"]))
                elif isinstance(item, (bytes, bytearray, memoryview)):
                    parts.append(bytes(item))
            return b"".join(parts)
        return bytes(res)

    def write_nv12_gpu(self, nv12_gpu: torch.Tensor) -> None:
        """Encode one GPU NV12 tensor [H + H//2, W] uint8 directly on NVENC."""
        if self._err is not None:
            raise self._err
        # PyNvVideoCodec accepts either the CAI frame wrapper or tensor directly depending on minor version
        frame = _NV12CudaFrame(nv12_gpu, self.width, self.height)
        try:
            pkt = self.enc.Encode(frame)
        except TypeError:
            pkt = self.enc.Encode(nv12_gpu)
        data = self._extract_bytes(pkt)
        if data:
            self._q.put(data)
        self._frames += 1

    def close(self) -> None:
        try:
            tail = self._extract_bytes(self.enc.EndEncode())
            if tail:
                self._q.put(tail)
        finally:
            self._q.put(None)
            self._writer.join()
            if self.mux.stdin:
                self.mux.stdin.close()
            self.mux.wait()


def _nvenc_available() -> bool:
    """Fast probe for whether /usr/bin/ffmpeg can open an h264_nvenc session."""
    r = subprocess.run(
        ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.05",
         "-c:v", "h264_nvenc", "-f", "null", "-"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return r.returncode == 0


class FFmpegNV12Writer:
    """Async pinned-memory NV12 pipe writer to `/usr/bin/ffmpeg` (h264_nvenc, with libx264 fallback)."""

    def __init__(
        self,
        out_path: str,
        width: int = 1920,
        height: int = 1080,
        fps: int = 20,
        preset: str = "p6",
        cq: int = 19,
        num_slots: int = 4,
    ):
        self.width = width
        self.height = height
        self.using_nvenc = _nvenc_available()
        if self.using_nvenc:
            enc_args = [
                "-c:v", "h264_nvenc", "-preset", preset, "-tune", "hq",
                "-rc", "vbr", "-cq", str(cq), "-b:v", "0", "-profile:v", "high", "-pix_fmt", "yuv420p",
            ]
        else:
            enc_args = [
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(cq),
                "-profile:v", "high", "-pix_fmt", "yuv420p",
            ]
        self.proc = subprocess.Popen(
            [
                "/usr/bin/ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                *enc_args,
                "-movflags", "+faststart", out_path,
            ],
            stdin=subprocess.PIPE,
        )
        # Double/quad-buffered pinned host slots + CUDA events so D2H never stalls the main loop
        self._slots = [torch.empty((height + height // 2, width), dtype=torch.uint8, pin_memory=True) for _ in range(num_slots)]
        self._free: queue.Queue = queue.Queue()
        for i in range(num_slots):
            self._free.put(i)
        self._pending: queue.Queue = queue.Queue()
        self._d2h_stream = torch.cuda.Stream()
        self._last_copy_ev: dict[int, torch.cuda.Event] = {}
        self._frames = 0
        self._err: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def frames_written(self) -> int:
        return self._frames

    def _loop(self):
        try:
            while True:
                item = self._pending.get()
                if item is None:
                    break
                slot_idx, ev = item
                ev.synchronize()
                self.proc.stdin.write(memoryview(self._slots[slot_idx].numpy()))
                self._frames += 1
                self._free.put(slot_idx)
        except BaseException as e:
            self._err = e

    def write_nv12_gpu(self, nv12_gpu: torch.Tensor) -> None:
        if self._err is not None:
            raise self._err
        buf_id = nv12_gpu.data_ptr()
        prev_ev = self._last_copy_ev.get(buf_id)
        if prev_ev is not None:
            torch.cuda.current_stream().wait_event(prev_ev)
        slot_idx = self._free.get()
        ready_ev = torch.cuda.Event()
        ready_ev.record(torch.cuda.current_stream())
        with torch.cuda.stream(self._d2h_stream):
            self._d2h_stream.wait_event(ready_ev)
            self._slots[slot_idx].copy_(nv12_gpu, non_blocking=True)
            done_ev = torch.cuda.Event()
            done_ev.record(self._d2h_stream)
        self._last_copy_ev[buf_id] = done_ev
        self._pending.put((slot_idx, done_ev))

    def close(self) -> None:
        self._pending.put(None)
        self._thread.join()
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait()
