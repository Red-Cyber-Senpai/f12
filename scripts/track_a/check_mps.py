#!/usr/bin/env python3
"""MPS smoke test for Chronos-Bolt on Apple Silicon."""

import os
import resource
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from chronos import BaseChronosPipeline


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def main() -> int:
    mps_available = torch.backends.mps.is_available()
    device = "mps" if mps_available else "cpu"
    print(f"PyTorch version: {torch.__version__}")
    print(f"MPS available: {mps_available} (using device: {device})")

    t0 = time.perf_counter()
    pipeline = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-small",
        device_map=device,
        torch_dtype=torch.float32,
    )
    t_load = time.perf_counter() - t0

    torch.manual_seed(42)
    context = torch.rand(64, 512, dtype=torch.float32)

    t1 = time.perf_counter()
    forecast = pipeline.predict(context=context, prediction_length=28)
    if mps_available:
        torch.mps.synchronize()
    t_infer = time.perf_counter() - t1

    print(f"Forecast shape: {tuple(forecast.shape)}")
    print(f"Model load time: {t_load:.2f}s")
    print(f"Inference time (64 series x 28 steps): {t_infer:.2f}s")
    print(f"Total wall time: {time.perf_counter() - t0:.2f}s")
    print(f"Peak RSS: {peak_rss_mb():.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
