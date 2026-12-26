import time
import psutil
from embedding import load_model


def benchmark_model_loading() -> tuple[dict, object]:
    """Measure cold-start model loading time and process RSS memory delta."""
    process = psutil.Process()
    rss_before_mb = process.memory_info().rss / (1024 * 1024)

    t0 = time.perf_counter()
    model = load_model()
    t1 = time.perf_counter()

    rss_after_mb = process.memory_info().rss / (1024 * 1024)

    results = {
        "load_time_s": round(t1 - t0, 4),
        "rss_before_mb": round(rss_before_mb, 2),
        "rss_after_mb": round(rss_after_mb, 2),
        "model_rss_delta_mb": round(rss_after_mb - rss_before_mb, 2),
    }
    return results, model


if __name__ == "__main__":
    metrics, _ = benchmark_model_loading()
    print("\n--- Model Loading Benchmark ---")
    for key, value in metrics.items():
        print(f"  {key}: {value}")