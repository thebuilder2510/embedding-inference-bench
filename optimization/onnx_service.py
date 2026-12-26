from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from embedding.config import NORMALIZE_EMBEDDINGS, QUERY_INSTRUCTION

ONNX_MODEL_DIR = Path("artifacts/bge-base-onnx-int8")
ONNX_QUANTIZED_FILE = "onnx/model_quint8_avx2.onnx"


def load_onnx_int8_model(
    model_dir: str | Path = ONNX_MODEL_DIR,
    file_name: str = ONNX_QUANTIZED_FILE,
) -> SentenceTransformer:
    """Load the locally exported INT8 dynamically quantized ONNX model on CPU."""
    print(f"Loading ONNX INT8 model from '{model_dir}/{file_name}'...")
    model = SentenceTransformer(
        str(model_dir),
        backend="onnx",
        model_kwargs={"file_name": file_name},
    )
    return model


class OnnxEmbeddingService:
    """Drop-in replacement for EmbeddingService backed by ONNX Runtime INT8."""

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
        if is_query:
            texts = [f"{self.query_instruction}{text}" for text in texts]

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype=np.float32)


if __name__ == "__main__":
    model = load_onnx_int8_model()
    service = OnnxEmbeddingService(model)
    vec = service.embed(["What is retrieval-augmented generation?"], is_query=True)
    print(f"Shape: {vec.shape} (dtype: {vec.dtype})")
    print(f"L2 norm: {np.linalg.norm(vec[0]):.6f}")
    print(f"First 8 dims: {vec[0][:8]}")