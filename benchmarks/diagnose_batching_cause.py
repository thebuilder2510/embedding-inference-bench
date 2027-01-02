import json
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from embedding.config import MODEL_ID, MODEL_REVISION
from optimization.onnx_service import OnnxEmbeddingService, load_onnx_int8_model

BATCH_SIZES = [1, 4, 8, 16]
NUM_DOCS = 64
CORPUS_PATH = Path("datasets/scifact/corpus.jsonl")


def load_scifact_abstracts(n: int = NUM_DOCS) -> list[str]:
    texts = []
    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = (row.get("title") or "").strip()
            body = (row.get("text") or "").strip()
            text = f"{title}. {body}".strip() if title else body
            if text:
                texts.append(text)
            if len(texts) >= n:
                break
    return texts


def run_mode(tokenizer, session, texts: list[str], batch_size: int, sort_by_length: bool) -> dict:

    if sort_by_length:
        # Sort by token length so similar-length abstracts share a batch
        lengths = [len(tokenizer.encode(t, truncation=True, max_length=512)) for t in texts]
        order = np.argsort(lengths)
        ordered_texts = [texts[i] for i in order]
    else:
        ordered_texts = texts

    total_real_tokens = 0
    total_padded_tokens = 0
    tok_time = 0.0
    infer_time = 0.0

    for i in range(0, len(ordered_texts), batch_size):
        batch = ordered_texts[i : i + batch_size]

        t0 = time.perf_counter()
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np",
        )
        t1 = time.perf_counter()

        attn = enc["attention_mask"]
        total_real_tokens += int(attn.sum())
        total_padded_tokens += int(attn.size)

        inputs = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        if "token_type_ids" in {inp.name for inp in session.get_inputs()}:
            inputs["token_type_ids"] = enc["token_type_ids"].astype(np.int64)

        t2 = time.perf_counter()
        _ = session.run(None, inputs)
        t3 = time.perf_counter()

        tok_time += t1 - t0
        infer_time += t3 - t2

    total_time = tok_time + infer_time
    pad_waste_pct = (
        (1.0 - total_real_tokens / total_padded_tokens) * 100.0
        if total_padded_tokens
        else 0.0
    )

    return {
        "batch_size": batch_size,
        "sorted": sort_by_length,
        "total_s": total_time,
        "tok_s": tok_time,
        "infer_s": infer_time,
        "items_per_s": len(ordered_texts) / total_time,
        "pad_waste_pct": pad_waste_pct,
    }


def main():
    print(f"Loading {NUM_DOCS} BeIR/scifact abstracts...")
    texts = load_scifact_abstracts(NUM_DOCS)

    print("Loading ONNX INT8 service (default threading)...")
    service = OnnxEmbeddingService(load_onnx_int8_model())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)

    m = service.model
    session = (
        getattr(m, "model", None)
        or getattr(getattr(m, "_first_module", lambda: None)(), "auto_model", None)
        or getattr(
            getattr(getattr(m, "_first_module", lambda: None)(), "auto_model", None),
            "model",
            None,
        )
    )
    if session is None or not hasattr(session, "run"):
        print("model type:", type(m))
        print("model attrs:", list(vars(m).keys()) if hasattr(m, "__dict__") else dir(m))
        if hasattr(m, "_first_module"):
            fm = m._first_module()
            print(
                "first_module type:",
                type(fm),
                "auto_model type:",
                type(getattr(fm, "auto_model", None)),
            )
            am = getattr(fm, "auto_model", None)
            if hasattr(am, "model") and hasattr(am.model, "run"):
                session = am.model
        if session is None or not hasattr(session, "run"):
            raise RuntimeError("Could not locate ORT session with .run()")

    # Short warm-up
    _ = service.embed(texts[:2], is_query=False)

    print(
        f"\n{'BS':>3} | {'Mode':<8} | {'Pad%':>6} | {'Tok(s)':>6} | "
        f"{'ORT(s)':>7} | {'Total(s)':>8} | {'items/s':>7}"
    )
    print("-" * 62)

    for bs in BATCH_SIZES:
        u = run_mode(tokenizer, session, texts, bs, sort_by_length=False)
        s = run_mode(tokenizer, session, texts, bs, sort_by_length=True)

        for r in (u, s):
            label = "sorted" if r["sorted"] else "unsorted"
            print(
                f"{r['batch_size']:>3} | {label:<8} | {r['pad_waste_pct']:>5.1f}% | "
                f"{r['tok_s']:>6.2f} | {r['infer_s']:>7.2f} | "
                f"{r['total_s']:>8.2f} | {r['items_per_s']:>7.2f}"
            )
        speedup = u["total_s"] / s["total_s"]
        print(f"    -> sorting speedup at bs={bs}: {speedup:.2f}x\n")


if __name__ == "__main__":
    main()