import numpy as np
import pytest
from embedding.config import EMBEDDING_DIM, QUERY_INSTRUCTION
from embedding.embedding_service import EmbeddingService
from embedding.model_loader import load_model


@pytest.fixture(scope="module")
def service() -> EmbeddingService:
    return EmbeddingService(load_model())


def test_empty_input_returns_zero_rows(service: EmbeddingService) -> None:
    vec = service.embed([], is_query=False)
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (0, EMBEDDING_DIM)
    assert vec.dtype == np.float32


def test_output_shape_and_dtype(service: EmbeddingService) -> None:
    texts = ["First sentence.", "Second sentence about inference."]
    vec = service.embed(texts, is_query=False)
    assert vec.shape == (2, EMBEDDING_DIM)
    assert vec.dtype == np.float32


def test_unit_l2_norm(service: EmbeddingService) -> None:
    texts = ["What is dynamic quantization?", "ONNX Runtime CPU execution."]
    vec = service.embed(texts, is_query=True)
    norms = np.linalg.norm(vec, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_input_order_preserved(service: EmbeddingService) -> None:
    a = "Neural networks run matrix multiplications."
    b = "Bananas are yellow tropical fruits."
    batch = service.embed([a, b], is_query=False)
    reversed_batch = service.embed([b, a], is_query=False)
    assert np.allclose(batch[0], reversed_batch[1], atol=1e-5)
    assert np.allclose(batch[1], reversed_batch[0], atol=1e-5)


def test_query_prefix_changes_embedding(service: EmbeddingService) -> None:
    text = "What is retrieval-augmented generation?"
    with_flag = service.embed([text], is_query=True)
    without_flag = service.embed([text], is_query=False)
    manual_prefix = service.embed([f"{QUERY_INSTRUCTION}{text}"], is_query=False)

    assert np.allclose(with_flag[0], manual_prefix[0], atol=1e-5)
    assert not np.allclose(with_flag[0], without_flag[0], atol=1e-3)