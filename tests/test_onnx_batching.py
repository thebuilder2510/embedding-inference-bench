import numpy as np
from optimization.onnx_service import OnnxEmbeddingService, load_onnx_int8_model


def test_length_sorted_batching_preserves_order():
    service = OnnxEmbeddingService(load_onnx_int8_model(), default_batch_size=2)
    texts = [
        "A very long passage about retrieval-augmented generation and dense vector search " * 8,
        "Short query.",
        "Medium length sentence describing local CPU ONNX INT8 inference benchmarking.",
        "Hi",
        "Another longer document discussing transformer self-attention scaling quadratically " * 6,
    ]

    embs_unsorted = service.embed(texts, is_query=False, batch_size=2, sort_by_length=False)
    embs_sorted = service.embed(texts, is_query=False, batch_size=2, sort_by_length=True)

    assert embs_sorted.shape == (len(texts), 768)
    assert embs_sorted.dtype == np.float32

    # Each embedding must stay aligned with its original index (cosine sim ~ 1.0)
    cos_sims = np.sum(embs_unsorted * embs_sorted, axis=1)
    assert np.all(cos_sims > 0.9999), f"Order mismatch or drift: {cos_sims}"