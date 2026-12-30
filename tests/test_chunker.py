import pytest
from embedding.config import MAX_SEQ_LENGTH
from pipeline.chunker import chunk_text_by_tokens, load_tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


def test_empty_and_whitespace_text(tokenizer) -> None:
    assert chunk_text_by_tokens("", tokenizer=tokenizer) == []
    assert chunk_text_by_tokens("   \n\t  ", tokenizer=tokenizer) == []


def test_chunks_respect_512_token_limit(tokenizer) -> None:
    long_text = " ".join(["quantization-onnx-runtime_avx2"] * 400)
    chunks = chunk_text_by_tokens(long_text, tokenizer=tokenizer, max_tokens=510, overlap_tokens=64)

    assert len(chunks) > 1
    for chunk in chunks:
        total_tokens = len(tokenizer.encode(chunk, add_special_tokens=True))
        assert total_tokens <= MAX_SEQ_LENGTH


def test_invalid_overlap_raises(tokenizer) -> None:
    with pytest.raises(ValueError):
        chunk_text_by_tokens("hello world", tokenizer=tokenizer, max_tokens=100, overlap_tokens=100)