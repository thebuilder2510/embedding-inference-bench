def chunk_text(
    text: str,
    chunk_size: int = 40,
    chunk_overlap: int = 10,
) -> list[str]:
    """Split text into overlapping word-based chunks.

    Args:
        text: Raw document text to split.
        chunk_size: Maximum number of words per chunk.
        chunk_overlap: Number of words repeated between consecutive chunks.

    Returns:
        List of non-empty chunk strings.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    words = text.split()
    if not words:
        return []

    step = chunk_size - chunk_overlap
    chunks: list[str] = []

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

    return chunks