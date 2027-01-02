import numpy as np
from fastapi.testclient import TestClient

import api.server as server


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False) -> list[int]:
        return text.split()


class _DummyModel:
    tokenizer = _DummyTokenizer()


class _DummyService:
    model = _DummyModel()
    query_instruction = "Represent this sentence for searching relevant passages: "

    def embed(self, texts: list[str], is_query: bool = False, batch_size: int = 8) -> np.ndarray:
        return np.zeros((len(texts), 768), dtype=np.float32)

def _get_client() -> TestClient:
    server.service = _DummyService()
    return TestClient(server.app)


def test_health_ok():
    client = _get_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend"] == "onnx_int8"
    assert body["max_texts"] == server.MAX_TEXTS
    assert body["max_text_length"] == server.MAX_TEXT_LENGTH


def test_embed_ok():
    client = _get_client()
    resp = client.post("/embed", json={"texts": ["hello", "world"], "is_query": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["dim"] == 768
    assert body["count"] == 2
    assert len(body["embeddings"]) == 2
    assert body["latency_ms"] >= 0


def test_embed_rejects_empty_and_oversized_batches():
    client = _get_client()
    assert client.post("/embed", json={"texts": []}).status_code == 422
    assert client.post("/embed", json={"texts": ["x"] * (server.MAX_TEXTS + 1)}).status_code == 422


def test_embed_rejects_overlong_text():
    client = _get_client()
    long_text = "a" * (server.MAX_TEXT_LENGTH + 1)
    assert client.post("/embed", json={"texts": [long_text]}).status_code == 422

def test_embed_rejects_over_token_limit():
    client = _get_client()
    over_limit = " ".join(["word"] * (server.MAX_TOKENS + 1))
    resp = client.post("/embed", json={"texts": [over_limit]})
    assert resp.status_code == 422
    assert "tokens" in resp.json()["detail"]