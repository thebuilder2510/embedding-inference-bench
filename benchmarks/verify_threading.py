import json
import time
from pathlib import Path

import numpy as np

from optimization.onnx_service import OnnxEmbeddingService, load_onnx_int8_model

SCIFACT_CORPUS = Path("datasets/scifact/corpus.jsonl")
OUT_PATH = Path("benchmarks/results/verify_threading_service.json")

BATCH_SIZES = [1, 4, 8, 16]
THREAD_CONFIGS = [None, 2]  # None = ORT default
NUM_SAMPLES = 64
WARMUP_BATCHES = 3


def load_mixed_length_texts(limit: int = NUM_SAMPLES) -> list[str]:
    if SCIFACT_CORPUS.exists():
        texts: list[str] = []
        with SCIFACT_CORPUS.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                title = (row.get("title") or "").strip()
                body = (row.get("text") or "").strip()
                texts.append(f"{title} {body}".strip() if title else body)
                if len(texts) >= limit:
                    break
        return texts

    # Deterministic fallback if SciFact corpus isn't present locally
    base = [
        "What is retrieval-augmented generation?",
        "Local CPU embedding inference avoids network latency and gives direct control over batching and quantization.",
        "When indexing long technical documents for dense retrieval, raw text is split into overlapping WordPiece token chunks so each passage fits within the encoder's 512-token limit before L2 normalization.",
    ]
    return [base[i % len(base)] for i in range(limit)]


def bench_service(service: OnnxEmbeddingService, texts: list[str], batch_size: int) -> dict:
    # Warmup
    for i in range(WARMUP_BATCHES):
        start = (i * batch_size) % len(texts)
        batch = texts[start : start + batch_size] or texts[:batch_size]
        service.embed(batch, is_query=False)

    latencies_ms: list[float] = []
    total_items = 0
    t_total_start = time.perf_counter()

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        t0 = time.perf_counter()
        service.embed(batch, is_query=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        total_items += len(batch)

    total_sec = time.perf_counter() - t_total_start
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "batch_size": batch_size,
        "num_batches": len(latencies_ms),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "items_per_sec": round(total_items / total_sec, 2),
    }


def main() -> None:
    texts = load_mixed_length_texts(NUM_SAMPLES)
    print(f"Loaded {len(texts)} mixed-length texts (source={'scifact' if SCIFACT_CORPUS.exists() else 'fallback'})")

    results: dict[str, list[dict]] = {}
    for threads in THREAD_CONFIGS:
        label = "default" if threads is None else f"t{threads}"
        print(f"\n=== Testing OnnxEmbeddingService (intra_op_num_threads={label}) ===")
        model = load_onnx_int8_model(intra_op_num_threads=threads)
        service = OnnxEmbeddingService(model)

        rows = []
        for bs in BATCH_SIZES:
            row = bench_service(service, texts, bs)
            rows.append(row)
            print(
                f"  bs={bs:<2} | p50={row['p50_ms']:>7.2f} ms | p95={row['p95_ms']:>7.2f} ms "
                f"| {row['items_per_sec']:>6.2f} items/s"
            )
        results[label] = rows

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved verification results to: {OUT_PATH}")


if __name__ == "__main__":
    main()