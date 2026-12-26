import numpy as np
from benchmarks.dataset import BENCHMARK_PASSAGES, BENCHMARK_QUERIES
from embedding import EmbeddingService, load_model
from optimization.onnx_service import OnnxEmbeddingService, load_onnx_int8_model


def compare_embeddings(
    baseline_vecs: np.ndarray,
    optimized_vecs: np.ndarray,
    label: str,
) -> dict:
    # Both arrays are L2-normalized, so row-wise dot product == cosine similarity
    cos_sims = np.sum(baseline_vecs * optimized_vecs, axis=1)
    max_abs_diff = np.max(np.abs(baseline_vecs - optimized_vecs))

    metrics = {
        "count": int(len(cos_sims)),
        "min_cosine_sim": round(float(np.min(cos_sims)), 6),
        "mean_cosine_sim": round(float(np.mean(cos_sims)), 6),
        "max_cosine_sim": round(float(np.max(cos_sims)), 6),
        "max_abs_diff": round(float(max_abs_diff), 6),
    }

    print(f"\n--- {label} Consistency ({metrics['count']} texts) ---")
    print(f"  min cosine similarity:  {metrics['min_cosine_sim']:.6f}")
    print(f"  mean cosine similarity: {metrics['mean_cosine_sim']:.6f}")
    print(f"  max cosine similarity:  {metrics['max_cosine_sim']:.6f}")
    print(f"  max abs element diff:   {metrics['max_abs_diff']:.6f}")
    return metrics


def main() -> None:
    print("Loading baseline PyTorch FP32 model...")
    fp32_service = EmbeddingService(load_model())

    print("\nLoading optimized ONNX INT8 model...")
    int8_service = OnnxEmbeddingService(load_onnx_int8_model())

    # 1. Compare queries (is_query=True)
    base_q = fp32_service.embed(BENCHMARK_QUERIES, is_query=True)
    opt_q = int8_service.embed(BENCHMARK_QUERIES, is_query=True)
    q_metrics = compare_embeddings(base_q, opt_q, "Queries")

    # 2. Compare passages (is_query=False)
    base_p = fp32_service.embed(BENCHMARK_PASSAGES, is_query=False)
    opt_p = int8_service.embed(BENCHMARK_PASSAGES, is_query=False)
    p_metrics = compare_embeddings(base_p, opt_p, "Passages")

    overall_min = min(q_metrics["min_cosine_sim"], p_metrics["min_cosine_sim"])
    status = "PASS" if overall_min >= 0.95 else "WARNING - check quantization drift"
    print(f"\nOverall consistency verdict: {status} (lowest cosine sim: {overall_min:.6f})")


if __name__ == "__main__":
    main()