import time
import numpy as np
from benchmarks.dataset import BENCHMARK_PASSAGES, BENCHMARK_QUERIES
from embedding import EmbeddingService, load_model


def _percentiles_ms(times_s: list[float]) -> dict:
    arr = np.array(times_s, dtype=np.float64) * 1000.0
    return {
        "min_ms": round(float(np.min(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def benchmark_latency_and_throughput(
    service: EmbeddingService,
    warmup_runs: int = 3,
    query_repeats: int = 3,
    batch_sizes: list[int] | None = None,
) -> dict:
    if batch_sizes is None:
        batch_sizes = [1, 4, 8, 16, 32]

    # 1. Warmup (unmeasured)
    for _ in range(warmup_runs):
        service.embed(BENCHMARK_QUERIES[:2], is_query=True)

    # 2. Single-query latency (batch_size=1)
    query_times: list[float] = []
    for _ in range(query_repeats):
        for q in BENCHMARK_QUERIES:
            t0 = time.perf_counter()
            service.embed([q], is_query=True)
            t1 = time.perf_counter()
            query_times.append(t1 - t0)

    single_query_metrics = {
        "num_requests": len(query_times),
        **_percentiles_ms(query_times),
    }

    # 3. Batch scaling & throughput across 64 passages
    batch_results: list[dict] = []
    for bs in batch_sizes:
        # Warmup for this batch size
        service.embed(BENCHMARK_PASSAGES[:bs], is_query=False)

        t0 = time.perf_counter()
        for i in range(0, len(BENCHMARK_PASSAGES), bs):
            batch = BENCHMARK_PASSAGES[i : i + bs]
            service.embed(batch, is_query=False)
        t1 = time.perf_counter()

        total_s = t1 - t0
        n_texts = len(BENCHMARK_PASSAGES)
        throughput = n_texts / total_s
        ms_per_text = (total_s / n_texts) * 1000.0

        batch_results.append(
            {
                "batch_size": bs,
                "num_texts": n_texts,
                "total_time_s": round(total_s, 4),
                "ms_per_text": round(ms_per_text, 2),
                "throughput_texts_per_s": round(throughput, 2),
            }
        )

    return {
        "single_query_latency": single_query_metrics,
        "batch_scaling": batch_results,
    }


if __name__ == "__main__":
    model = load_model()
    service = EmbeddingService(model)
    results = benchmark_latency_and_throughput(service)

    print("\n--- Single-Query Latency (batch_size=1) ---")
    for k, v in results["single_query_latency"].items():
        print(f"  {k}: {v}")

    print("\n--- Batch Scaling & Throughput (64 passages) ---")
    print(f"  {'batch':>5} | {'total_s':>8} | {'ms/text':>8} | {'texts/s':>8}")
    print("  " + "-" * 38)
    for row in results["batch_scaling"]:
        print(
            f"  {row['batch_size']:>5} | {row['total_time_s']:>8.4f} | "
            f"{row['ms_per_text']:>8.2f} | {row['throughput_texts_per_s']:>8.2f}"
        )