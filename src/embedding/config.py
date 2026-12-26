import torch

# Hugging Face model identifier
MODEL_ID: str = "BAAI/bge-base-en-v1.5"

# Automatically pick GPU if available, otherwise fall back to CPU
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# BGE-v1.5 outputs work best with L2 normalization for cosine similarity
NORMALIZE_EMBEDDINGS: bool = True

# BGE-v1.5 retrieval instruction (prepended to search queries, NOT passages)
QUERY_INSTRUCTION: str = "Represent this sentence for searching relevant passages: "