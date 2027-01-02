import numpy as np

from optimization.onnx_service import OnnxEmbeddingService, load_onnx_int8_model


def test_batched_embed_preserves_order():
    service = OnnxEmbeddingService(load_onnx_int8_model(), default_batch_size=2)
    texts = [
        "A very long passage about retrieval-augmented generation and dense vector search " * 8,
        "Short query.",
        "Medium length sentence describing local CPU ONNX INT8 inference benchmarking.",
        "Hi",
        "Another longer document discussing transformer self-attention scaling quadratically " * 6,
    ]

    embs_batched = service.embed(texts, is_query=False, batch_size=2)
    embs_single = np.vstack([service.embed([t], is_query=False, batch_size=1) for t in texts])

    assert embs_batched.shape == embs_single.shape == (len(texts), 768)
    assert embs_batched.dtype == np.float32

    # INT8 dynamic quantization shifts activation scales across mixed-length batches,
    # especially for very short strings padded next to longer ones.
    sim_matrix = embs_batched @ embs_single.T
    assert np.array_equal(np.argmax(sim_matrix, axis=1), np.arange(len(texts))), (
        f"Order mismatch! argmax={np.argmax(sim_matrix, axis=1)}"
    )
    diag = np.diag(sim_matrix)
    assert np.all(diag > 0.95), f"Unexpected quantization drift: {diag}"