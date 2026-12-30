import torch

# Hugging Face model identifier and pinned commit revision for reproducibility
MODEL_ID: str = "BAAI/bge-base-en-v1.5"
MODEL_REVISION: str = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"

# Model architecture limits
MAX_SEQ_LENGTH: int = 512
EMBEDDING_DIM: int = 768

# Automatically pick GPU if available, otherwise fall back to CPU
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# BGE-v1.5 outputs work best with L2 normalization for cosine similarity
NORMALIZE_EMBEDDINGS: bool = True

# BGE-v1.5 retrieval instruction (prepended to search queries, NOT passages)
QUERY_INSTRUCTION: str = "Represent this sentence for searching relevant passages: "