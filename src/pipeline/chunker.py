from transformers import AutoTokenizer
from embedding.config import MAX_SEQ_LENGTH, MODEL_ID, MODEL_REVISION


def load_tokenizer(model_id: str = MODEL_ID, revision: str = MODEL_REVISION):
    return AutoTokenizer.from_pretrained(model_id, revision=revision)


def chunk_text_by_tokens(
    text: str,
    tokenizer=None,
    max_tokens: int = MAX_SEQ_LENGTH - 2,  # reserve 2 slots for [CLS] and [SEP]
    overlap_tokens: int = 64,
) -> list[str]:
    """Split text into overlapping chunks guaranteed to fit within the model's 512-token limit."""
    if not text or not text.strip():
        return []
    if max_tokens <= 0 or max_tokens > MAX_SEQ_LENGTH - 2:
        raise ValueError(f"max_tokens must be between 1 and {MAX_SEQ_LENGTH - 2}")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be >= 0 and strictly less than max_tokens")

    if tokenizer is None:
        tokenizer = load_tokenizer()

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []

    step = max_tokens - overlap_tokens
    chunks: list[str] = []

    for start in range(0, len(token_ids), step):
        end = min(start + max_tokens, len(token_ids))
        chunk = tokenizer.decode(token_ids[start:end], skip_special_tokens=True).strip()

        # Guard against WordPiece decode->re-encode expansion (e.g., punctuation/hyphens)
        while chunk and len(tokenizer.encode(chunk, add_special_tokens=False)) > max_tokens:
            end -= 1
            chunk = tokenizer.decode(token_ids[start:end], skip_special_tokens=True).strip()

        if chunk:
            chunks.append(chunk)
        if end >= len(token_ids):
            break

    return chunks