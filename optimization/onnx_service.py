from pathlib import Path
import numpy as np
import onnxruntime as ort
from sentence_transformers import SentenceTransformer
from embedding.config import NORMALIZE_EMBEDDINGS, QUERY_INSTRUCTION

ONNX_MODEL_DIR = Path("artifacts/bge-base-onnx-int8")
ONNX_QUANTIZED_FILE = "onnx/model_quint8_avx2.onnx"
DEFAULT_INTRA_OP_THREADS = None
DEFAULT_BATCH_SIZE = 8


def load_onnx_int8_model(
    model_dir: str | Path = ONNX_MODEL_DIR,
    file_name: str = ONNX_QUANTIZED_FILE,
    intra_op_num_threads: int | None = DEFAULT_INTRA_OP_THREADS,
) -> SentenceTransformer:
    """Load the locally exported INT8 dynamically quantized ONNX model on CPU."""
    session_options = ort.SessionOptions()
    if intra_op_num_threads is not None:
        session_options.intra_op_num_threads = intra_op_num_threads
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    thread_label = intra_op_num_threads if intra_op_num_threads is not None else "default"
    print(f"Loading ONNX INT8 model from '{model_dir}/{file_name}' (intra_op_num_threads={thread_label})...")

    model = SentenceTransformer(
        str(model_dir),
        backend="onnx",
        model_kwargs={
            "file_name": file_name,
            "session_options": session_options,
        },
    )
    return model


class OnnxEmbeddingService:
    """Drop-in replacement for EmbeddingService backed by ONNX Runtime INT8."""

    def __init__(
        self,
        model: SentenceTransformer,
        normalize_embeddings: bool = NORMALIZE_EMBEDDINGS,
        query_instruction: str = QUERY_INSTRUCTION,
        default_batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self.model = model
        self.normalize_embeddings = normalize_embeddings
        self.query_instruction = query_instruction
        self.default_batch_size = default_batch_size

    def embed(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int | None = None,
        sort_by_length: bool = True,
    ) -> np.ndarray:
        """Convert a list of texts into a 2D numpy array of shape (N, 768).

        When ``sort_by_length=True`` and ``len(texts) > batch_size``, texts are
        sorted by length before batching to minimize padding waste, then
        reordered back to match the original input order.
        """
        if not texts:
            return np.empty((0, 768), dtype=np.float32)

        bs = batch_size if batch_size is not None else self.default_batch_size
        if is_query:
            texts = [f"{self.query_instruction}{text}" for text in texts]

        if sort_by_length and len(texts) > bs:
            # Sort longest-to-shortest or shortest-to-longest so similar lengths share batches.
            order = np.argsort([len(t) for t in texts])
            sorted_texts = [texts[i] for i in order]

            sorted_embs = self.model.encode(
                sorted_texts,
                batch_size=bs,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )

            # Restore original input order.
            embeddings = np.empty_like(sorted_embs, dtype=np.float32)
            embeddings[order] = np.asarray(sorted_embs, dtype=np.float32)
            return embeddings

        embeddings = self.model.encode(
            texts,
            batch_size=bs,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)


if __name__ == "__main__":
    model = load_onnx_int8_model()
    service = OnnxEmbeddingService(model)
    vec = service.embed(["What is retrieval-augmented generation?"], is_query=True)
    print(f"Shape: {vec.shape} (dtype: {vec.dtype})")
    print(f"L2 norm: {np.linalg.norm(vec[0]):.6f}")
    print(f"First 8 dims: {vec[0][:8]}")