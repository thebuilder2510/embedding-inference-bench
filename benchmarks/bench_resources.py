import threading
import time
import psutil
from benchmarks.dataset import BENCHMARK_PASSAGES
from embedding import EmbeddingService, load_model


def benchmark_resources(
    service: EmbeddingService,
    batch_size: int = 16,
    poll_interval_s: float = 0.05,
) -> dict:
    """Measure RSS memory and CPU utilisation during active batch inference."""
    process = psutil.Process()
    num_cpus = psutil.cpu_count(logical=True) or 1

    # Baseline before active inference
    rss_before_mb = process.memory_info().rss / (1024 * 1024)
    # Prime psutil CPU counter (first call always returns 0.0)
    process.cpu_percent(interval=None)

    cpu_samples: list[float] = []
    rss_samples: list[float] = [rss_before_mb]
    stop_event = threading.Event()

    def _poll() -> None:
        while not stop_event.is_set():
            cpu_samples.append(process.cpu_percent(interval=None))
            rss_samples.append(process.memory_info().rss / (1024 * 1024))
            time.sleep(poll_interval_s)

    poller = threading.Thread(target=_poll, daemon=True)
    poller.start()

    try:
        # Run two passes over the 64 passages so polling collects steady samples
        for _ in range(2):
            for i in range(0, len(BENCHMARK_PASSAGES), batch_size):
                service.embed(BENCHMARK_PASSAGES[i : i + batch_size], is_query=False)
    finally:
        stop_event.set()
        poller.join()

    rss_after_mb = process.memory_info().rss / (1024 * 1024)
    peak_rss_mb = max(rss_samples)
    avg_cpu_raw = sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0.0
    max_cpu_raw = max(cpu_samples) if cpu_samples else 0.0

    return {
        "batch_size": batch_size,
        "rss_before_mb": round(rss_before_mb, 2),
        "rss_after_mb": round(rss_after_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "inference_rss_delta_mb": round(peak_rss_mb - rss_before_mb, 2),
        "num_logical_cpus": num_cpus,
        # psutil reports per-process CPU% where 100% == 1 full core
        "avg_cpu_percent_raw": round(avg_cpu_raw, 1),
        "max_cpu_percent_raw": round(max_cpu_raw, 1),
        "avg_cpu_percent_normalized": round(avg_cpu_raw / num_cpus, 1),
        "gpu_utilisation": "not_applicable (CPU-only)",
    }


if __name__ == "__main__":
    model = load_model()
    service = EmbeddingService(model)
    metrics = benchmark_resources(service)

    print("\n--- Resource Utilisation Benchmark ---")
    for k, v in metrics.items():
        print(f"  {k}: {v}")