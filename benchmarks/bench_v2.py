import argparse
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import psutil
import torch

from embedding.config import MODEL_ID, MODEL_REVISION
from embedding.embedding_service import EmbeddingService
from embedding.model_loader import load_model
from optimization.onnx_service import OnnxEmbeddingService, load_onnx_int8_model


RESULTS_DIR = Path("benchmarks/results")

INPUT_PROFILES = {
    "short": "What is dynamic quantization?",

    "medium": (
        "Retrieval-augmented generation combines dense vector search with "
        "language model generation so answers stay grounded in external documents. "
        "In local CPU deployments, embedding latency, memory footprint, and "
        "numerical stability after quantization determine whether the pipeline "
        "meets interactive latency budgets without relying on hosted APIs."
    ),

    "long": (
        "Transformer-based embedding models convert variable-length token sequences "
        "into fixed-size dense vectors through multi-head self-attention and "
        "feed-forward layers. Self-attention scales quadratically with sequence "
        "length, which means unbucketed batches containing both short queries and "
        "long passages pay compute and memory bandwidth costs on padding tokens. "
        "When exporting a PyTorch FP32 model to ONNX Runtime with INT8 dynamic "
        "quantization using AVX2 kernels, weights are quantized offline while "
        "activations are quantized dynamically per inference call. On hybrid-core "
        "desktop and laptop CPUs containing both performance and efficiency cores, "
        "default thread-pool settings can introduce synchronization overhead and "
        "cache contention as batch size grows. Profiling operator latencies, "
        "measuring repeated runs across multiple input lengths, and tracking "
        "power mode alongside library versions makes it possible to distinguish "
        "real systems bottlenecks from measurement noise."
    ),
}


# --------------------------------------------------
# SYSTEM INFORMATION
# --------------------------------------------------

def get_windows_power_scheme() -> str:
    try:
        out = subprocess.check_output(
            ["powercfg", "/getactivescheme"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()

        return out

    except Exception:
        return "unknown"


def get_cpu_frequency() -> dict:
    try:
        freq = psutil.cpu_freq()

        if freq is None:
            return {}

        return {
            "current_mhz": round(freq.current, 2),
            "min_mhz": round(freq.min, 2),
            "max_mhz": round(freq.max, 2),
        }

    except Exception:
        return {}


def get_cpu_temperature() -> dict:
    """
    Temperature sensors are not exposed by every OS/hardware combination.
    Return an empty dictionary when unavailable.
    """

    try:
        sensors = psutil.sensors_temperatures()

        if not sensors:
            return {}

        result = {}

        for name, entries in sensors.items():
            result[name] = [
                {
                    "label": entry.label,
                    "current_celsius": entry.current,
                }
                for entry in entries
            ]

        return result

    except (AttributeError, OSError):
        return {}


def collect_metadata(
    backend: str,
    samples: int,
    runs: int,
    warmup: int,
    cooldown: int,
) -> dict:

    pkgs = [
        "torch",
        "sentence-transformers",
        "onnxruntime",
        "optimum",
        "numpy",
        "psutil",
    ]

    versions = {
        package: version(package)
        for package in pkgs
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),

        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,

        "backend": backend,

        "samples_per_profile": samples,
        "num_runs": runs,
        "warmup_samples_per_profile": warmup,

        "cooldown_seconds": cooldown,

        "platform": platform.platform(),
        "python_version": platform.python_version(),

        "logical_cpus": psutil.cpu_count(logical=True),
        "physical_cpus": psutil.cpu_count(logical=False),

        "ram_gb": round(
            psutil.virtual_memory().total / (1024 ** 3),
            2,
        ),

        "torch_num_threads": torch.get_num_threads(),
        "omp_num_threads": os.environ.get(
            "OMP_NUM_THREADS",
            "unset",
        ),

        "power_scheme": get_windows_power_scheme(),

        "initial_cpu_frequency": get_cpu_frequency(),
        "initial_cpu_temperature": get_cpu_temperature(),

        "versions": versions,
    }


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

def load_service(backend: str):

    if backend == "fp32":
        return EmbeddingService(load_model())

    if backend == "onnx_int8":
        return OnnxEmbeddingService(
            load_onnx_int8_model()
        )

    raise ValueError(f"Unsupported backend: {backend}")


# --------------------------------------------------
# LATENCY MEASUREMENT
# --------------------------------------------------

def measure_latency(
    service,
    text: str,
    num_samples: int,
    warmup: int,
) -> dict:

    # Warm-up phase: excluded from measurements.
    for _ in range(warmup):
        service.embed(
            [text],
            is_query=True,
        )

    latencies_ms = []

    # Actual measurement phase.
    for _ in range(num_samples):

        t0 = time.perf_counter()

        service.embed(
            [text],
            is_query=True,
        )

        t1 = time.perf_counter()

        latencies_ms.append(
            (t1 - t0) * 1000.0
        )

    arr = np.asarray(
        latencies_ms,
        dtype=np.float64,
    )

    return {
        "min_ms": round(float(np.min(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "std_ms": round(float(np.std(arr)), 2),

        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),

        "max_ms": round(float(np.max(arr)), 2),
    }


# --------------------------------------------------
# STATISTICAL SUMMARY
# --------------------------------------------------

def calculate_cv(values: list[float]) -> float:

    mean = float(np.mean(values))
    std = float(np.std(values))

    if mean == 0:
        return 0.0

    return round(
        (std / mean) * 100.0,
        2,
    )


def summarize_runs(runs_data: list[dict]) -> dict:

    summary = {}

    for profile in INPUT_PROFILES:

        p50s = [
            run[profile]["p50_ms"]
            for run in runs_data
        ]

        p95s = [
            run[profile]["p95_ms"]
            for run in runs_data
        ]

        p99s = [
            run[profile]["p99_ms"]
            for run in runs_data
        ]

        summary[profile] = {

            "p50_mean_ms": round(
                float(np.mean(p50s)), 2
            ),

            "p50_std_ms": round(
                float(np.std(p50s)), 2
            ),

            "p50_cv_percent": calculate_cv(p50s),

            "p95_mean_ms": round(
                float(np.mean(p95s)), 2
            ),

            "p95_std_ms": round(
                float(np.std(p95s)), 2
            ),

            "p95_cv_percent": calculate_cv(p95s),

            "p99_mean_ms": round(
                float(np.mean(p99s)), 2
            ),

            "p99_std_ms": round(
                float(np.std(p99s)), 2
            ),

            "p99_cv_percent": calculate_cv(p99s),
        }

    return summary


# --------------------------------------------------
# BENCHMARK EXECUTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Phase 1 reproducible embedding benchmark."
    )

    parser.add_argument(
        "--backend",
        choices=["fp32", "onnx_int8"],
        required=True,
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--cooldown",
        type=int,
        default=15,
    )

    args = parser.parse_args()

    if args.samples <= 0 or args.runs <= 0 or args.warmup < 0:
        parser.error("Samples/runs must be positive and warmup non-negative.")

    if args.cooldown < 0:
        parser.error("Cooldown cannot be negative.")

    # Collect system metadata.
    metadata = collect_metadata(
        backend=args.backend,
        samples=args.samples,
        runs=args.runs,
        warmup=args.warmup,
        cooldown=args.cooldown,
    )

    # Load model once.
    print("\nLoading inference service...")

    service = load_service(args.backend)

    print("Inference service loaded.")

    print(
        f"\nBenchmarking backend={args.backend} "
        f"| samples={args.samples} "
        f"| runs={args.runs}"
    )

    print(f"Power scheme: {metadata['power_scheme']}")

    print(
        f"CPU frequency: "
        f"{metadata['initial_cpu_frequency']}"
    )

    print(
        f"torch_num_threads={metadata['torch_num_threads']} "
        f"| OMP_NUM_THREADS={metadata['omp_num_threads']}"
    )

    runs_data = []

    profile_names = list(INPUT_PROFILES.keys())

    # Rotate profile order between runs to reduce fixed-order bias.
    for run_idx in range(1, args.runs + 1):

        print(f"\n--- Run {run_idx}/{args.runs} ---")

        run_result = {}

        profile_order = (
            profile_names[run_idx - 1:] +
            profile_names[:run_idx - 1]
        )

        print(f"Profile order: {profile_order}")

        run_start_frequency = get_cpu_frequency()
        run_start_temperature = get_cpu_temperature()

        for profile in profile_order:

            text = INPUT_PROFILES[profile]

            print(f"\nMeasuring {profile}...")

            metrics = measure_latency(
                service=service,
                text=text,
                num_samples=args.samples,
                warmup=args.warmup,
            )

            run_result[profile] = metrics

            print(
                f"  {profile:<6} | "
                f"p50={metrics['p50_ms']:>7.2f} ms | "
                f"p95={metrics['p95_ms']:>7.2f} ms | "
                f"p99={metrics['p99_ms']:>7.2f} ms"
            )

        run_end_frequency = get_cpu_frequency()
        run_end_temperature = get_cpu_temperature()

        run_result["_system"] = {
            "cpu_frequency_start": run_start_frequency,
            "cpu_frequency_end": run_end_frequency,

            "cpu_temperature_start": run_start_temperature,
            "cpu_temperature_end": run_end_temperature,
        }

        runs_data.append(run_result)

        # Cooldown between runs.
        if run_idx < args.runs:

            print(
                f"\nCooling down for "
                f"{args.cooldown} seconds..."
            )

            time.sleep(args.cooldown)

    # Statistical summary.
    summary = summarize_runs(runs_data)

    report = {

        "metadata": metadata,

        "final_cpu_frequency": get_cpu_frequency(),

        "final_cpu_temperature": get_cpu_temperature(),

        "summary": summary,

        "runs": runs_data,
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    out_path = RESULTS_DIR / f"v2_{args.backend}.json"

    out_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n--- Benchmark Summary ---")

    for profile, metrics in summary.items():

        print(f"\n{profile.upper()}")

        print(
            f"p50: {metrics['p50_mean_ms']} ms "
            f"(CV: {metrics['p50_cv_percent']}%)"
        )

        print(
            f"p95: {metrics['p95_mean_ms']} ms "
            f"(CV: {metrics['p95_cv_percent']}%)"
        )

        print(
            f"p99: {metrics['p99_mean_ms']} ms "
            f"(CV: {metrics['p99_cv_percent']}%)"
        )

    print(f"\nSaved report to: {out_path}")


if __name__ == "__main__":
    main()
