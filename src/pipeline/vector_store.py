import numpy as np


class InMemoryVectorStore:
    """Lightweight NumPy-backed in-memory vector store for L2-normalized embeddings."""

    def __init__(self) -> None:
        self.chunks: list[str] = []
        self.vectors: np.ndarray | None = None

    def add(self, chunks: list[str], embeddings: np.ndarray) -> None:
        """Store chunk texts alongside their corresponding (N, D) embeddings."""
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Mismatch: got {len(chunks)} chunks and {embeddings.shape[0]} embeddings."
            )
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {embeddings.shape}.")

        emb = np.asarray(embeddings, dtype=np.float32)
        self.chunks.extend(chunks)

        if self.vectors is None:
            self.vectors = emb
        else:
            self.vectors = np.vstack([self.vectors, emb])

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        """Return the top-K most similar chunks and their cosine similarity scores."""
        if self.vectors is None or not self.chunks:
            return []

        # Flatten (1, D) -> (D,) so matrix-vector dot product gives shape (N,)
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                f"Dimension mismatch: query has {query.shape[0]}, store has {self.vectors.shape[1]}."
            )

        # Since BGE-v1.5 embeddings are L2-normalized, dot product == cosine similarity
        scores = self.vectors @ query
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:k]

        return [(self.chunks[i], float(scores[i])) for i in top_indices]