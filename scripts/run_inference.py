import numpy as np
from embedding import EmbeddingService, load_model


def main() -> None:
    model = load_model()
    service = EmbeddingService(model)

    query = ["What is retrieval-augmented generation?"]
    passage = [
        "Retrieval-augmented generation combines a retriever with a language model to ground answers in external documents."
    ]

    query_emb = service.embed(query, is_query=True)
    passage_emb = service.embed(passage, is_query=False)

    print(f"\nQuery embedding shape:   {query_emb.shape}  (dtype: {query_emb.dtype})")
    print(f"Passage embedding shape: {passage_emb.shape}  (dtype: {passage_emb.dtype})")

    # Since normalize_embeddings=True, each vector's L2 norm should be ~1.0
    print(f"Query L2 norm:           {np.linalg.norm(query_emb[0]):.6f}")
    print(f"Passage L2 norm:         {np.linalg.norm(passage_emb[0]):.6f}")

    # With L2-normalized vectors, cosine similarity is just the dot product
    similarity = float(np.dot(query_emb[0], passage_emb[0]))
    print(f"Cosine similarity:       {similarity:.4f}")

    print(f"\nFirst 8 dims of query vector:\n{query_emb[0][:8]}")


if __name__ == "__main__":
    main()