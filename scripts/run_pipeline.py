from embedding import EmbeddingService, load_model
from pipeline import InMemoryVectorStore, chunk_text_by_tokens


SAMPLE_DOCUMENT = """
Embedding inference engineering focuses on running embedding models efficiently in production.
Instead of calling an external API, local inference gives you direct control over model loading,
batch sizes, memory consumption, and execution latency on CPU or GPU hardware.

When indexing documents, raw text is first split into smaller overlapping chunks so that each
passage fits comfortably within the model's maximum token limit. These chunks are then passed
as a batch to the embedding model to generate dense numerical vectors.

For BAAI/bge-base-en-v1.5, every output vector has 768 dimensions and is L2-normalized.
Because the vectors have unit length, cosine similarity between a query vector and stored
chunk vectors simplifies to a fast matrix-vector dot product.

When optimizing inference later, engineers measure latency percentiles, throughput in texts
per second, peak memory usage, and numerical consistency between baseline and optimized
model outputs such as FP16, INT8 quantization, or ONNX Runtime.
"""


def main() -> None:
    # 1. Initialize embedding service
    model = load_model()
    service = EmbeddingService(model)

    # 2. Chunk the raw document (WordPiece token-based)
    chunks = chunk_text_by_tokens(
        SAMPLE_DOCUMENT,
        tokenizer=model.tokenizer,
        max_tokens=48,
        overlap_tokens=12,
    )
    print(f"\nCreated {len(chunks)} overlapping chunks.")

    # 3. Embed all chunks in one batch (is_query=False for passages)
    chunk_embeddings = service.embed(chunks, is_query=False)
    print(f"Chunk embeddings shape: {chunk_embeddings.shape} (dtype: {chunk_embeddings.dtype})")

    # 4. Store in memory
    store = InMemoryVectorStore()
    store.add(chunks, chunk_embeddings)

    # 5. Embed a user query (is_query=True adds BGE's retrieval instruction)
    query = "How do you optimize embedding inference speed and measure it?"
    query_embedding = service.embed([query], is_query=True)

    # 6. Top-K dot-product search
    results = store.search(query_embedding, top_k=3)

    print(f"\nQuery: {query}\n")
    print("Top matching chunks:")
    for rank, (chunk, score) in enumerate(results, start=1):
        print(f"  [{rank}] score={score:.4f} | {chunk}")


if __name__ == "__main__":
    main()