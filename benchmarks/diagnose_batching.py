import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from embedding.config import MODEL_ID, MODEL_REVISION

ONNX_PATH = Path("artifacts/bge-base-onnx-int8/onnx/model_quint8_avx2.onnx")
RESULTS_DIR = Path("benchmarks/results")

SAMPLE_TEXT = (
    "Retrieval-augmented generation combines dense vector search with "
    "language model generation so answers stay grounded in external documents."
)

THREAD_COUNTS = [1, 2, 4, 6, 8, 10]
BATCH_SIZES = [1, 4, 8, 16, 32]


def make_session(intra_threads: int, enable_profile: bool = False) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if enable_profile:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(RESULTS_DIR / f"ort_profile_t{intra_threads}")
    return ort.InferenceSession(
        str(ONNX_PATH),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def prepare_inputs(tokenizer, batch_size: int) -> dict[str, np.ndarray]:
    texts = [SAMPLE_TEXT] * batch_size
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="np",
    )
    return {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
        "token_type_ids": encoded["token_type_ids"].astype(np.int64),
    }


def bench_batch(session: ort.InferenceSession, feed: dict[str, np.ndarray], warmup: int = 5, runs: int = 20) -> dict:
    input_names = {i.name for i in session.get_inputs()}
    filtered_feed = {k: v for k, v in feed.items() if k in input_names}

    for _ in range(warmup):
        session.run(None, filtered_feed)

    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, filtered_feed)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    batch_size = feed["input_ids"].shape[0]
    return {
        "p50_ms": round(p50, 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "ms_per_item": round(p50 / batch_size, 2),
        "items_per_sec": round((batch_size / p50) * 1000.0, 2),
    }


def main() -> None:
    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found at {ONNX_PATH}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)

    results = {}
    print(f"Sweeping intra_op_num_threads={THREAD_COUNTS} across batch_sizes={BATCH_SIZES}\n")

    for threads in THREAD_COUNTS:
        session = make_session(threads)
        results[str(threads)] = {}
        print(f"--- intra_op_num_threads = {threads} ---")
        for bs in BATCH_SIZES:
            feed = prepare_inputs(tokenizer, bs)
            metrics = bench_batch(session, feed)
            results[str(threads)][str(bs)] = metrics
            print(
                f"  bs={bs:>2} | p50={metrics['p50_ms']:>7.2f} ms | "
                f"ms/item={metrics['ms_per_item']:>5.2f} | "
                f"throughput={metrics['items_per_sec']:>6.1f} items/s"
            )

    out_path = RESULTS_DIR / "phase2_thread_sweep.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved thread sweep to: {out_path}")

    # Generate one operator profile for bs=16 at threads=10 (likely bottleneck)
    prof_session = make_session(intra_threads=10, enable_profile=True)
    feed_16 = prepare_inputs(tokenizer, 16)
    bench_batch(prof_session, feed_16, warmup=2, runs=5)
    profile_file = prof_session.end_profiling()
    print(f"Saved ORT operator profile to: {profile_file}")


if __name__ == "__main__":
    main()