#!/usr/bin/env python3
"""
DX-M1 M.2 Module — CPU reference-inference harness.

No DEEPX NPU hardware is present in this environment, so this script runs the
*same* ONNX graphs that were compiled to .dxnn for the DX-M1 target through
ONNX Runtime on CPU. It captures per-model latency statistics and output
tensor signatures. These serve as the functional/accuracy reference that a
DX-M1 deployment would be validated against (DX ModelZoo compares INT8 NPU
output to FP32 CPU output the same way).

Usage:
    python3 reference_inference.py --onnx-dir <dir> --runs 30 --out <results.json>
"""
import argparse
import glob
import json
import os
import statistics
import time

import numpy as np
import onnxruntime as ort


def make_input(shape, dtype):
    # Replace dynamic/batch dims with 1 so we get a concrete tensor.
    concrete = [1 if (not isinstance(d, int) or d <= 0) else d for d in shape]
    if "float" in dtype:
        return np.random.rand(*concrete).astype(np.float32)
    return np.random.randint(0, 255, size=concrete).astype(np.int64)


def bench_model(onnx_path, runs, warmup):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()

    feed = {i.name: make_input(i.shape, i.type) for i in inputs}

    for _ in range(warmup):
        sess.run(None, feed)

    lat = []
    last = None
    for _ in range(runs):
        t0 = time.perf_counter()
        last = sess.run(None, feed)
        lat.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model": os.path.basename(onnx_path),
        "provider": "CPUExecutionProvider",
        "input_specs": [{"name": i.name, "shape": [str(d) for d in i.shape], "type": i.type} for i in inputs],
        "output_specs": [{"name": o.name, "shape": [str(d) for d in o.shape], "type": o.type} for o in outputs],
        "runs": runs,
        "warmup": warmup,
        "latency_ms": {
            "min": round(min(lat), 3),
            "mean": round(statistics.mean(lat), 3),
            "median": round(statistics.median(lat), 3),
            "p95": round(sorted(lat)[int(len(lat) * 0.95) - 1], 3),
            "max": round(max(lat), 3),
            "stdev": round(statistics.stdev(lat), 3) if len(lat) > 1 else 0.0,
        },
        "throughput_fps_cpu": round(1000.0 / statistics.mean(lat), 2),
        "output_signature": [
            {"name": o.name, "shape": list(np.asarray(v).shape), "mean": round(float(np.asarray(v).mean()), 6)}
            for o, v in zip(outputs, last)
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", required=True)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print(f"onnxruntime version: {ort.__version__}")
    print(f"available providers: {ort.get_available_providers()}")

    results = []
    for onnx_path in sorted(glob.glob(os.path.join(args.onnx_dir, "*.onnx"))):
        print(f"\n=== Benchmarking {os.path.basename(onnx_path)} ===")
        try:
            r = bench_model(onnx_path, args.runs, args.warmup)
            results.append(r)
            print(json.dumps(r["latency_ms"], indent=2))
            print(f"CPU throughput: {r['throughput_fps_cpu']} fps")
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] {onnx_path}: {e}")
            results.append({"model": os.path.basename(onnx_path), "error": str(e)})

    report = {
        "harness": "dx-m1-cpu-reference-inference",
        "onnxruntime_version": ort.__version__,
        "note": "CPU reference outputs; DX-M1 NPU would run the compiled .dxnn equivalents.",
        "models": results,
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
