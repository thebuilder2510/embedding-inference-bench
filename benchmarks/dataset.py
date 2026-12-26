BENCHMARK_QUERIES: list[str] = [
    "How does local embedding inference work on CPU?",
    "What is the difference between latency and throughput?",
    "Why should embeddings be L2-normalized for cosine similarity?",
    "How does batch size affect embedding generation speed?",
    "What is the purpose of warmup runs in ML benchmarking?",
    "How do you measure peak memory usage in Python?",
    "When should you use quantization for embedding models?",
    "What does CLS pooling do in a BERT-based model?",
]

BENCHMARK_PASSAGES: list[str] = [
    "Local embedding inference runs a neural network directly on your CPU or GPU instead of calling a remote API, giving you full control over batching, memory, and latency.",
    "Latency measures the time required to process a single request, while throughput measures how many texts or requests a system can complete per second.",
    "L2 normalization scales every embedding vector to unit length so that cosine similarity simplifies to a fast dot product between two vectors.",
    "Larger batch sizes improve throughput by better utilizing CPU SIMD instructions or GPU cores, up to the point where memory bandwidth or cache limits cause diminishing returns.",
    "Warmup runs execute unmeasured forward passes before timing begins so thread pools, lazy initializers, and CPU caches reach a steady state.",
    "Resident Set Size (RSS) tracks the actual physical RAM currently occupied by a Python process, including loaded model weights and runtime buffers.",
    "Post-training quantization converts 32-bit floating point weights to lower precision such as FP16 or INT8 to reduce memory footprint and speed up matrix multiplications.",
    "BERT-based embedding models like BGE produce a hidden state vector for every token; CLS pooling selects the first token representation as the sentence embedding.",
] * 8  # 64 passages total for batch-scaling and throughput tests