import argparse
import csv
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from embedding.config import MODEL_ID, MODEL_REVISION
from embedding.embedding_service import EmbeddingService
from embedding.model_loader import load_model
from optimization.onnx_service import OnnxEmbeddingService, load_onnx_int8_model

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DATA_DIR = Path("datasets")
RESULTS_DIR = Path("benchmarks/results")


def download_scifact() -> Path:
    dataset_dir = DATA_DIR / "scifact"
    if (dataset_dir / "corpus.jsonl").exists() and (dataset_dir / "qrels" / "test.tsv").exists():
        return dataset_dir

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "scifact.zip"
    if not zip_path.exists():
        print(f"Downloading SciFact from {SCIFACT_URL} ...", flush=True)
        urllib.request.urlretrieve(SCIFACT_URL, zip_path)

    print("Extracting scifact.zip ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    return dataset_dir


def load_scifact_test(dataset_dir: Path):
    corpus_ids: list[str] = []
    corpus_texts: list[str] = []
    with (dataset_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            corpus_ids.append(str(row["_id"]))
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            corpus_texts.append(f"{title} {text}".strip() if title else text)

    queries: dict[str, str] = {}
    with (dataset_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]

    qrels: dict[str, dict[str, int]] = {}
    with (dataset_dir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(row["score"])
            if score > 0:
                qrels.setdefault(qid, {})[did] = score

    eval_qids = [qid for qid in qrels if qid in queries]
    eval_queries = [queries[qid] for qid in eval_qids]
    return corpus_ids, corpus_texts, eval_qids, eval_queries, qrels


def embed_in_batches(service, texts: list[str], batch_size: int, is_query: bool) -> np.ndarray:
    chunks = []
    total = len(texts)
    label = "queries" if is_query else "docs"
    t0 = time.perf_counter()

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        emb = service.embed(batch, is_query=is_query)
        chunks.append(emb)

        done = min(i + batch_size, total)
        if done == total or (i // batch_size) % 10 == 0:
            elapsed = time.perf_counter() - t0
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  [{label}] {done}/{total} ({done / total * 100:.1f}%) "
                f"| {rate:.1f} items/s | ETA {eta:.0f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    print(f"  Embedded {total} {label} in {elapsed:.1f}s ({total / elapsed:.1f} items/s)", flush=True)
    return np.vstack(chunks).astype(np.float32)


def compute_metrics(
    doc_ids: list[str],
    qids: list[str],
    qrels: dict[str, dict[str, int]],
    doc_embs: np.ndarray,
    query_embs: np.ndarray,
) -> dict:
    # Embeddings are L2-normalized -> dot product equals cosine similarity
    scores = query_embs @ doc_embs.T
    doc_id_arr = np.array(doc_ids)

    ndcg10_list = []
    recall10_list = []
    recall100_list = []
    mrr10_list = []

    for idx, qid in enumerate(qids):
        rel_map = qrels[qid]
        ranked_indices = np.argsort(-scores[idx])[:100]
        ranked_doc_ids = doc_id_arr[ranked_indices]

        # Recall@10 and Recall@100
        num_rel = len(rel_map)
        hits_10 = sum(1 for d in ranked_doc_ids[:10] if d in rel_map)
        hits_100 = sum(1 for d in ranked_doc_ids[:100] if d in rel_map)
        recall10_list.append(hits_10 / num_rel)
        recall100_list.append(hits_100 / num_rel)

        # MRR@10
        rr = 0.0
        for rank, d in enumerate(ranked_doc_ids[:10], start=1):
            if d in rel_map:
                rr = 1.0 / rank
                break
        mrr10_list.append(rr)

        # NDCG@10
        dcg = 0.0
        for rank, d in enumerate(ranked_doc_ids[:10], start=1):
            rel = rel_map.get(d, 0)
            if rel > 0:
                dcg += (2**rel - 1) / np.log2(rank + 1)

        ideal_rels = sorted(rel_map.values(), reverse=True)[:10]
        idcg = sum((2**r - 1) / np.log2(rank + 1) for rank, r in enumerate(ideal_rels, start=1))
        ndcg10_list.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "num_docs": len(doc_ids),
        "num_queries": len(qids),
        "ndcg@10": round(float(np.mean(ndcg10_list)), 4),
        "recall@10": round(float(np.mean(recall10_list)), 4),
        "recall@100": round(float(np.mean(recall100_list)), 4),
        "mrr@10": round(float(np.mean(mrr10_list)), 4),
    }


def load_service(backend: str):
    if backend == "fp32":
        return EmbeddingService(load_model())
    if backend == "onnx_int8":
        return OnnxEmbeddingService(load_onnx_int8_model())
    raise ValueError(f"Unsupported backend: {backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: BeIR/scifact retrieval evaluation.")
    parser.add_argument("--backend", choices=["fp32", "onnx_int8"], required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    dataset_dir = download_scifact()
    doc_ids, doc_texts, qids, query_texts, qrels = load_scifact_test(dataset_dir)
    print(f"Loaded SciFact test split: {len(doc_ids)} docs, {len(qids)} queries", flush=True)

    service = load_service(args.backend)

    t_start = time.perf_counter()
    doc_embs = embed_in_batches(service, doc_texts, batch_size=args.batch_size, is_query=False)
    query_embs = embed_in_batches(service, query_texts, batch_size=args.batch_size, is_query=True)
    metrics = compute_metrics(doc_ids, qids, qrels, doc_embs, query_embs)
    total_sec = round(time.perf_counter() - t_start, 2)

    report = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "backend": args.backend,
        "batch_size": args.batch_size,
        "total_eval_seconds": total_sec,
        "metrics": metrics,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"scifact_{args.backend}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n--- SciFact Results ({args.backend}) ---", flush=True)
    for k, v in metrics.items():
        print(f"  {k:<12}: {v}", flush=True)
    print(f"Saved report to: {out_path}", flush=True)


if __name__ == "__main__":
    main()