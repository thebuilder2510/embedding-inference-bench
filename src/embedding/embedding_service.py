import numpy as np
from sentence_transformers import SentenceTransformer
from embedding.config import EMBEDDING_DIM, NORMALIZE_EMBEDDINGS, QUERY_INSTRUCTION


class EmbeddingService:
    def __init__(
        self,
        model: SentenceTransformer,
        normalize_embeddings: bool = NORMALIZE_EMBEDDINGS,
        query_instruction: str = QUERY_INSTRUCTION,
    ) -> None:
        self.model = model
        self.normalize_embeddings = normalize_embeddings
        self.query_instruction = query_instruction

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Convert a list of texts into a 2D numpy array of shape (N, 768)."""
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        if is_query:
            texts = [f"{self.query_instruction}{text}" for text in texts]

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype=np.float32)