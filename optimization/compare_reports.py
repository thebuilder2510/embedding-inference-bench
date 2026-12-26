import json
import time
from datetime import datetime, timezone
from pathlib import Path
import psutil

from benchmarks.bench_latency import benchmark_latency_and_throughput
from benchmarks.bench_resources import benchmark_resources
from embedding.config import MODEL_ID
from optimization.onnx_service import OnnxEmbeddingService, load_onnx_int8_model


BASELINE_PATH = Path("benchmarks/results/baseline.json")
OPTIMIZED_PATH = Path("benchmarks/results/onnx_int8.json")


def benchmark_onnx_loading() -> tuple[dict, object]:
    """Measure cold-start loading time and RSS delta for the ONNX INT8 model."""
    process = psutil.Process()
    rss_before_mb = process.memory_info().rss / (1024 * 1024)

    t0 = time.perf_counter()
    model = load_onnx_int8_model()
    t1 = time.perf_counter()

    rss_after_mb = process.memory_info().rss / (1024 * 1024)

    return (
        {
            "load_time_s": round(t1 - t0, 4),
            "rss_before_mb": round(rss_before_mb, 2),
            "rss_after_mb": round(rss_after_mb, 2),
            "model_rss_delta_mb": round(rss_after_mb - rss_before_mb, 2),
        },
        model,
    )


def _peak_batch(report: dict) -> dict:
    return max(report["batch_scaling"], key=lambda r: r["throughput_texts_per_s"])


def print_comparison(baseline: dict, optimized: dict) -> None:
    b_load = baseline["model_loading"]
    o_load = optimized["model_loading"]

    b_q = baseline["single_query_latency"]
    o_q = optimized["single_query_latency"]

    b_peak = _peak_batch(baseline)
    o_peak = _peak_batch(optimized)

    b_res = baseline["resources"]
    o_res = optimized["resources"]

    print("\n=== Baseline (PyTorch FP32) vs. Optimized (ONNX INT8) ===")
    print(f"{'Metric':<30} | {'Baseline':>12} | {'ONNX INT8':>12} | {'Change':>12}")
    print("-" * 76)

    def row(label: str, b_val: float, o_val: float, unit: str = "", higher_is_better: bool = False) -> None:
        if higher_is_better:
            ratio = o_val / b_val if b_val else 0.0
            delta_str = f"{ratio:.2f}x"
        else:
            pct = ((o_val - b_val) / b_val * 100.0) if b_val else 0.0
            delta_str = f"{pct:+.1f}%"
        print(f"{label:<30} | {b_val:>10.2f}{unit:>2} | {o_val:>10.2f}{unit:>2} | {delta_str:>12}")

    row("Load time", b_load["load_time_s"], o_load["load_time_s"], " s")
    row("Model RSS delta", b_load["model_rss_delta_mb"], o_load["model_rss_delta_mb"], "MB")
    row("Single-query p50", b_q["p50_ms"], o_q["p50_ms"], "ms")
    row("Single-query p95", b_q["p95_ms"], o_q["p95_ms"], "ms")
    row("Single-query p99", b_q["p99_ms"], o_q["p99_ms"], "ms")
    row(
        f"Peak throughput (bs={b_peak['batch_size']}/{o_peak['batch_size']})",
        b_peak["throughput_texts_per_s"],
        o_peak["throughput_texts_per_s"],
        "t/s",
        higher_is_better=True,
    )
    row("Inference peak RSS", o_res["peak_rss_mb"] if False else b_res["peak_rss_mb"], o_res["peak_rss_mb"], "MB")
    row("Avg CPU util (normalized)", b_res["avg_cpu_percent_normalized"], o_res["avg_cpu_percent_normalized"], " %")


def main() -> None:
    print(f"Running full benchmark suite on ONNX INT8 ({MODEL_ID})...\n")

    loading_metrics, model = benchmark_onnx_loading()
    service = OnnxEmbeddingService(model)

    latency_metrics = benchmark_latency_and_throughput(service)
    resource_metrics = benchmark_resources(service, batch_size=16)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "backend": "onnx_int8_avx2",
        "device": "cpu",
        "model_loading": loading_metrics,
        **latency_metrics,
        "resources": resource_metrics,
    }

    OPTIMIZED_PATH.parent.mkdir(parents=True, exist_ok=True)
    OPTIMIZED_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved ONNX INT8 report to: {OPTIMIZED_PATH}")

    if BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        print_comparison(baseline, report)
    else:
        print(f"Baseline report not found at {BASELINE_PATH}; skipping comparison.")


if __name__ == "__main__":
    main()