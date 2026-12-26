import json
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.bench_latency import benchmark_latency_and_throughput
from benchmarks.bench_loading import benchmark_model_loading
from benchmarks.bench_resources import benchmark_resources
from embedding import EmbeddingService
from embedding.config import DEVICE, MODEL_ID


def main() -> None:
    print(f"Running full embedding inference benchmark suite for {MODEL_ID} ({DEVICE})...\n")

    # 1. Model loading (must run first, before warmup/inference)
    loading_metrics, model = benchmark_model_loading()
    service = EmbeddingService(model)

    # 2. Latency, throughput, and batch scaling
    latency_metrics = benchmark_latency_and_throughput(service)

    # 3. Memory and CPU utilisation (using optimal batch_size=16 from our sweep)
    resource_metrics = benchmark_resources(service, batch_size=16)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "device": DEVICE,
        "model_loading": loading_metrics,
        **latency_metrics,
        "resources": resource_metrics,
    }

    output_dir = Path("benchmarks/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "baseline.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Benchmark Complete ===")
    print(f"Saved report to: {output_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()