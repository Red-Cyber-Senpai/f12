#!/usr/bin/env python3
"""MPS smoke test for Chronos-Bolt on Apple Silicon."""

import os
import sys
import time
import resource

# Set env for MPS fallback before any torch import
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch

def main():
    print(f"PyTorch version: {torch.__version__}")
    print(f"MPS available: {torch.backends.mps.is_available()}")

    if not torch.backends.mps.is_available():
        print("WARNING: MPS not available - test will fail")
        return 1

    from transformers import AutoModelForSequenceClassification
    from chronos_forecasting import ChronosForecasting

    model_name = "amazon/chronos-bolt-small"
    print(f"\nLoading {model_name}...")
    start_time = time.time()

    model = ChronosForecasting.from_pretrained(model_name)
    load_time = time.time() - start_time
    print(f"Model loaded in {load_time:.2f}s")

    # Generate random series for forecasting
    n_series = 64
    horizon = 28
    n_timepoints = 365

    print(f"\nGenerating {n_series} random series with {n_timepoints} timepoints...")
    X = torch.randn(n_series, n_timepoints)
    y = torch.randn(n_series, horizon)

    # Run forecasting on MPS
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\nForecasting on {device} device...")

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    model = ChronosForecasting.from_pretrained(model_name, device_type=device)

    start = time.time()
    pred = model.forecast(X[:1], 28)  # Use first series for speed
    forecast_time = time.time() - start

    end = time.time()

    print(f"\n=== Results ===")
    print(f"Forecast shape: {pred.shape}")
    print(f"Wall time: {end - start:.2f}s")

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Convert to MB
    print(f"Peak RSS: {peak_rss:.2f} MB")

    if forecast_time < 60:
        print("SUCCESS: MPS smoke test passed (< 60s)")
        return 0
    else:
        print(f"FAILURE: Took too long ({forecast_time:.2f}s)")
        return 1

if __name__ == "__main__":
    sys.exit(main())
