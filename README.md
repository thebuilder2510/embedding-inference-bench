# bge-embedding

**Local CPU embedding inference engineering** around `BAAI/bge-base-en-v1.5` (768-dimensional dense embeddings).

Instead of wrapping a hosted embedding API, this repository isolates and engineers the inference systems layer: model lifecycle management, a batch-ready embedding service, a document-to-vector pipeline, a reproducible CPU benchmarking suite, ONNX Runtime export with INT8 dynamic quantization, and numerical verification of FP32 against INT8.

## Highlights

| Model size | Cold-start load | p50 query latency | Mean cosine vs. FP32 |
| :---: | :---: | :---: | :---: |
| **3.98× smaller** | **2.10 s → 0.72 s** | **56.38 → 25.49 ms** | **0.9921** |

> [!WARNING]
> INT8 is faster for single queries, but **slower than FP32 at batch sizes 4–32**. See [Batch-size scaling](#batch-size-scaling).

## Contents

- [Overview](#overview)
- [Problem and Motivation](#problem-and-motivation)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Inference Pipeline](#inference-pipeline)
- [Benchmarking Methodology](#benchmarking-methodology)
- [Optimization](#optimization)
- [Results](#results)
- [Observations and Trade-offs](#observations-and-trade-offs)
- [Limitations](#limitations)
- [Future Work](#future-work)

---

## Overview

Two interchangeable CPU backends sit behind one interface:

```python
embed(texts: list[str], is_query: bool = False) -> np.ndarray
```

| Backend | Class | Runtime | Weights |
| --- | --- | --- | --- |
| **Baseline:** PyTorch FP32 | `EmbeddingService` | `sentence-transformers`, local Hugging Face cache | `model.safetensors` (417.67 MB) |
| **Optimized:** ONNX INT8 | `OnnxEmbeddingService` | `sentence-transformers[onnx]` / `onnxruntime` | `model_quint8_avx2.onnx` (105.05 MB) |

### What this repository demonstrates

- Local Hugging Face model downloading, caching, and cold-start lifecycle management
- Batch-ready inference with consistent `(N, 768)` `float32` output and L2 normalization
- Word-based sliding-window chunking and in-memory NumPy vector storage
- Top-K dot-product similarity search over L2-normalized vectors
- Reproducible CPU benchmarking: load time, latency percentiles (p50/p95/p99), throughput, batch scaling (1 to 32), process RSS, and normalized CPU utilization
- ONNX export and INT8 dynamic quantization with the `avx2` preset
- Numerical drift verification (cosine similarity and max absolute difference) between FP32 and INT8

---

## Problem and Motivation

Many RAG and semantic search applications treat embedding generation as a black-box HTTP call. That hides key engineering constraints:

1. **Latency and tail behavior:** network round-trips and shared-tenant API jitter make predictable p95/p99 latency difficult.
2. **Data locality and cost:** high-volume ingestion or sensitive corpora benefit from local CPU inference with zero per-token API cost.
3. **Systems bottlenecks:** transformer inference on commodity CPUs brings cold-start overhead, a large memory footprint, and compute saturation.
4. **Silent quantization drift:** INT8 quantization can degrade representation geometry if speedups are pursued without numerical verification.

This project treats local embedding inference as a systems problem: establish a repeatable baseline, optimize the runtime and weight precision, then validate both **systems performance** and **numerical fidelity**.

---

## Architecture

Core inference (`src/embedding/`), retrieval primitives (`src/pipeline/`), measurement (`benchmarks/`), and runtime optimization (`optimization/`) are kept separate. Both backends expose the same `embed()` contract, so the benchmark suite runs unchanged across them.

### Inference and vector search

```mermaid
flowchart LR
    subgraph Input["Input Data"]
        Q["Queries (is_query=True)"]
        D["Documents / Passages"]
    end

    subgraph Pipeline["Pipeline Layer (src/pipeline/)"]
        CH["chunker.py<br/>Overlapping Word Chunker"]
        VS["vector_store.py<br/>In-Memory NumPy Store<br/>(Top-K Dot Product)"]
    end

    subgraph Service["Inference Interface"]
        CFG["config.py<br/>MODEL_ID, NORMALIZE_EMBEDDINGS,<br/>QUERY_INSTRUCTION"]
        EMB["EmbeddingService (PyTorch FP32)<br/>OR<br/>OnnxEmbeddingService (ONNX INT8)"]
    end

    D --> CH --> EMB
    Q -->|"Prepend instruction prefix"| EMB
    CFG -.-> EMB
    EMB -->|"(N, 768) float32<br/>L2-normalized"| VS
    VS -->|"Top-K similarity results"| OUT["Ranked Matches"]
```

### Optimization, verification, and benchmarking

```mermaid
flowchart TD
    HF["Hugging Face Hub<br/>BAAI/bge-base-en-v1.5"] --> CACHE["Local HF Cache<br/>model.safetensors (417.67 MB)"]
    CACHE --> BASE["Baseline: PyTorch FP32<br/>(EmbeddingService)"]
    HF --> EXP["optimization/onnx_exporter.py<br/>ONNX Export + save_pretrained()"]
    EXP --> QUANT["INT8 Dynamic Quantization<br/>(quantization_config='avx2')"]
    QUANT --> ART["artifacts/bge-base-onnx-int8/<br/>onnx/model_quint8_avx2.onnx (105.05 MB)"]
    ART --> OPT["Optimized: ONNX INT8<br/>(OnnxEmbeddingService)"]

    BASE --> VER["optimization/verify_consistency.py<br/>Cosine Sim & Max Abs Diff"]
    OPT --> VER

    BASE --> BM1["benchmarks/run_all.py<br/>-> baseline.json"]
    OPT --> BM2["optimization/compare_reports.py<br/>-> onnx_int8.json"]
    BM1 --> CMP["Side-by-Side Comparison Table"]
    BM2 --> CMP
```

### Component responsibilities

| Module | Responsibility |
| --- | --- |
| `src/embedding/config.py` | Centralizes `MODEL_ID`, device selection, `NORMALIZE_EMBEDDINGS`, and `QUERY_INSTRUCTION` |
| `src/embedding/model_loader.py` | Loads the PyTorch FP32 model on CPU from the local Hugging Face cache |
| `src/embedding/embedding_service.py` | Encoding with optional query prefix, batching, and L2 normalization |
| `src/pipeline/chunker.py` | Splits raw text into overlapping word-based chunks |
| `src/pipeline/vector_store.py` | Stores normalized embeddings in memory and runs Top-K dot-product search |
| `benchmarks/` | Cold-start, latency, throughput, batch scaling, RSS, and CPU benchmarks |
| `optimization/onnx_exporter.py` | ONNX export, tokenizer/pooling config saving, INT8 quantization |
| `optimization/onnx_service.py` | Drop-in replacement for `EmbeddingService` using the quantized model |
| `optimization/verify_consistency.py` | Max absolute difference and cosine similarity, FP32 vs. INT8 |
| `optimization/compare_reports.py` | Benchmarks INT8, saves `onnx_int8.json`, prints comparison with baseline |

---

## Tech Stack

| Area | Choice |
| --- | --- |
| Language | Python `>=3.10`, `.venv`, editable install via `pyproject.toml` (`setuptools`) |
| Model | `BAAI/bge-base-en-v1.5` (BERT-based, 768-d, L2-normalized) |
| Core dependencies | `torch`, `sentence-transformers`, `numpy`, `psutil` |
| Optimization extra | `sentence-transformers[onnx]` (`optimum` + CPU `onnxruntime`) |
| Telemetry | `psutil` (RSS, CPU), `time.perf_counter()` (timing) |

---

## Project Structure

```text
bge-embedding/
├── src/
│   ├── embedding/
│   │   ├── __init__.py
│   │   ├── config.py             # Model ID, device, L2 normalization, query instruction
│   │   ├── model_loader.py       # Local Hugging Face cache loader
│   │   └── embedding_service.py  # Batch-ready embed(texts, is_query) -> (N, 768) float32
│   └── pipeline/
│       ├── __init__.py
│       ├── chunker.py            # Overlapping word-based text chunker
│       └── vector_store.py       # In-memory NumPy vector store (top-K dot product)
├── scripts/
│   ├── download_model.py         # Downloads BAAI/bge-base-en-v1.5 to local HF cache
│   ├── run_inference.py          # Single query & passage smoke test
│   └── run_pipeline.py           # End-to-end chunk -> embed -> store -> search demo
├── benchmarks/
│   ├── __init__.py
│   ├── dataset.py                # Repeatable benchmark queries (8) and passages (64)
│   ├── bench_loading.py          # Cold-start load time & RSS delta
│   ├── bench_latency.py          # Latency percentiles, throughput, batch sweep
│   ├── bench_resources.py        # Peak RSS & CPU utilization sampling
│   ├── run_all.py                # Orchestrates baseline suite -> baseline.json
│   └── results/
│       ├── baseline.json         # Saved PyTorch FP32 measurements
│       └── onnx_int8.json        # Saved ONNX INT8 measurements
├── optimization/
│   ├── __init__.py
│   ├── onnx_exporter.py          # ONNX export + INT8 dynamic quantization (avx2)
│   ├── onnx_service.py           # Drop-in OnnxEmbeddingService
│   ├── verify_consistency.py     # FP32 vs. INT8 numerical consistency check
│   └── compare_reports.py        # ONNX INT8 benchmark runner + comparison table
├── artifacts/                    # Local quantized ONNX artifacts (gitignored)
├── pyproject.toml                # Editable package configuration for src/
├── requirements.txt
└── .gitignore
```

---

## Getting Started

### Prerequisites

- Python `>=3.10`
- A CPU with `avx2` support (for the preconfigured quantization preset)
- Commands below use Windows PowerShell. On macOS/Linux, activate with `source .venv/bin/activate`.

### Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip install --upgrade "sentence-transformers[onnx]"
pip install -e .
```

### Download the model

```powershell
python scripts/download_model.py
```

The model is cached under `~/.cache/huggingface/hub/models--BAAI--bge-base-en-v1.5/snapshots/`.

### Run inference

```powershell
# Baseline PyTorch FP32 smoke test
python scripts/run_inference.py

# ONNX INT8 smoke test (run the export under "Optimization" first)
python -m optimization.onnx_service
```

### Run the document-to-vector pipeline

```powershell
python scripts/run_pipeline.py
```

---

## Inference Pipeline

1. **Model loading:** models load once at startup (`load_model()` for FP32, `load_onnx_int8_model()` for INT8), separating cold-start cost from steady-state latency.
2. **Preprocessing:** queries (`is_query=True`) get the BGE retrieval instruction below. Passages get no prefix. Tokenization, attention masking, and pooling are delegated to `sentence-transformers`.
   ```text
   Represent this sentence for searching relevant passages: 
   ```
3. **Embedding generation:** both backends return a `(N, 768)` `float32` array. Outputs stay `float32` even with INT8 weights.
4. **Normalization and batching:** with `NORMALIZE_EMBEDDINGS = True`, every vector has unit L2 norm, so cosine similarity reduces to a dot product (`vectors @ query`).
5. **Chunking and storage:** `chunker.py` uses an overlapping word-based window to preserve context across boundaries. `vector_store.py` keeps chunks in a NumPy array and ranks them by dot product.

---

## Benchmarking Methodology

All measurements run sequentially on the same machine and dataset.

### Environment

| Component | Detail |
| --- | --- |
| CPU | 13th Gen Intel Core i5-1335U (10 physical cores, 12 logical processors) |
| RAM | 15.65 GB |
| Accelerator | None (`device='cpu'`) |
| OS / shell | Windows, PowerShell, Python `.venv` |

### Setup

- **Dataset:** 8 queries (`BENCHMARK_QUERIES`) and 64 passages (`BENCHMARK_PASSAGES`), fixed in `benchmarks/dataset.py`.
- **Warmup:** unmeasured iterations run first so lazy allocation and thread-pool setup don't skew results.
- **Latency:** 24 sequential single-query requests, reporting min, mean, p50, p95, and p99.
- **Throughput:** all 64 passages encoded at batch sizes 1, 4, 8, 16, and 32.
- **Memory:** RSS delta across model load, plus peak RSS and delta during inference at batch size 16.
- **CPU:** polled during inference, normalized as `avg_cpu_percent_raw / 12`.

### Running the benchmarks

```powershell
# Individual baseline benchmarks
python -m benchmarks.bench_loading
python -m benchmarks.bench_latency
python -m benchmarks.bench_resources

# Full baseline suite -> benchmarks/results/baseline.json
python -m benchmarks.run_all

# Full INT8 suite + comparison -> benchmarks/results/onnx_int8.json
python -m optimization.compare_reports
```

---

## Optimization

### ONNX export

`onnx_exporter.py` exports the model using `SentenceTransformer(MODEL_ID, backend="onnx", model_kwargs={"export": True})`.

> [!IMPORTANT]
> Call `model.save_pretrained("artifacts/bge-base-onnx-int8")` **before** quantization, so the directory has the tokenizer, pooling, and config files needed to reload offline.

### INT8 dynamic quantization

Applied with `export_dynamic_quantized_onnx_model()` and `quantization_config="avx2"`:

- No calibration dataset is needed. Weights are quantized to INT8 offline, and activations are quantized at runtime.
- The `avx2` preset targets 256-bit SIMD integer instructions, common on modern x86 CPUs.
- Output: `artifacts/bge-base-onnx-int8/onnx/model_quint8_avx2.onnx` (105.05 MB).

### ONNX Runtime execution

`OnnxEmbeddingService` reloads the directory with `backend="onnx"` and `model_kwargs={"file_name": "onnx/model_quint8_avx2.onnx"}`. Session options, including `intra_op_num_threads` and execution providers, are left at defaults.

### Export and verify

```powershell
# 1. Export and quantize to ONNX INT8
python -m optimization.onnx_exporter

# 2. Smoke-test loading, output shape, and norm
python -m optimization.onnx_service

# 3. Verify numerical consistency against FP32
python -m optimization.verify_consistency
```

---

## Results

Taken from `baseline.json` (`2026-12-26T16:56:27Z`) and `onnx_int8.json` (`2026-12-26T17:20:28Z`). Changes are calculated from unrounded values.

### Size, startup, and memory

| Metric | PyTorch FP32 | ONNX INT8 | Change |
| --- | ---: | ---: | ---: |
| Model weights on disk | 417.67 MB | **105.05 MB** | -74.8% |
| Cold-start load time | 2.10 s | **0.72 s** | -65.9% |
| Model RSS delta | 446.12 MB | **168.70 MB** | -62.2% |
| Inference peak RSS (batch 16) | 872.39 MB | **645.09 MB** | -26.1% |
| Inference RSS delta (batch 16) | 3.80 MB | **0.07 MB** | -98.2% |

The local Hugging Face cache also stores `pytorch_model.bin` (417.71 MB) and an unquantized `model.onnx` (415.62 MB).

### Latency, throughput, and CPU

| Metric | PyTorch FP32 | ONNX INT8 | Change |
| --- | ---: | ---: | ---: |
| Single-query min (n=24) | 53.34 ms | **20.33 ms** | -61.9% |
| Single-query mean | 57.30 ms | **25.67 ms** | -55.2% |
| Single-query p50 | 56.38 ms | **25.49 ms** | -54.8% |
| Single-query p95 | 62.01 ms | **30.17 ms** | -51.3% |
| Single-query p99 | 62.44 ms | **30.92 ms** | -50.5% |
| Peak throughput (texts/s) | 23.72 (batch 16) | **29.29** (batch 1) | 1.23× |
| Avg CPU, normalized | 79.90% (raw 959.0%) | **66.10%** (raw 792.9%) | -17.3% |
| Max CPU, raw (12 logical) | 1329.8% | **1087.0%** | -18.3% |

### Batch-size scaling

64 texts per run. Throughput is in texts/s.

| Batch | FP32 total (s) | FP32 ms/text | FP32 throughput | INT8 total (s) | INT8 ms/text | INT8 throughput |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.2910 | 67.05 | 14.91 | **2.1853** | **34.15** | **29.29** |
| 4 | 3.2123 | 50.19 | 19.92 | 5.0592 | 79.05 | 12.65 |
| 8 | 3.0259 | 47.28 | 21.15 | 4.6521 | 72.69 | 13.76 |
| 16 | **2.6979** | **42.16** | **23.72** | 4.6840 | 73.19 | 13.66 |
| 32 | 2.7316 | 42.68 | 23.43 | 3.7442 | 58.50 | 17.09 |

### Numerical consistency (FP32 vs. INT8)

| Split | Samples | Min cosine | Mean cosine | Max cosine | Max abs diff |
| --- | ---: | ---: | ---: | ---: | ---: |
| Queries | 8 | 0.988898 | **0.992101** | 0.994174 | 0.019055 |
| Passages | 64 | 0.988604 | **0.992100** | 0.994207 | 0.020720 |

**Verdict: `PASS`** (threshold: minimum cosine ≥ 0.95; lowest observed: 0.988604).

---

## Observations and Trade-offs

### Performance is not correctness

A mean cosine similarity of 0.9921 shows INT8 preserved vector geometry closely. It **does not prove end-to-end retrieval quality**, which needs ranking metrics on an annotated corpus.

### Where the gains come from

- **Load time (2.10 s → 0.72 s):** smaller serialized weights and leaner ONNX Runtime initialization.
- **Latency (p50 56.38 ms → 25.49 ms):** INT8 matrix multiplication using `avx2` SIMD.
- **Peak memory (872.39 MB → 645.09 MB):** mainly the 62.2% smaller resident model, with inference RSS delta also falling from 3.80 MB to 0.07 MB.

### Why INT8 throughput dropped above batch size 1

FP32 peaked at batch size 16 (23.72 texts/s). INT8 peaked at batch size 1 (29.29), fell to 12.65–13.76 at batch sizes 4–16 (slower than FP32), and partly recovered to 17.09 at 32.

Under default ONNX Runtime CPU settings, per-batch activation quantization, memory-bandwidth contention, and padding overhead can degrade batched throughput on hybrid-core laptop CPUs (P-cores + E-cores), even when single-query latency improves by more than 2×.

### INT8 quantization

| Pros | Cons |
| --- | --- |
| Smaller on disk and in memory | Small numerical drift (max abs diff 0.020720) |
| Faster cold start and single queries | Requires an offline export step |
| Lower CPU utilization | Kernel selection tied to `avx2` |
| No calibration dataset | Poor batched throughput without tuning |

---

## Limitations

- **CPU only:** no GPU execution or CUDA benchmarking.
- **No retrieval quality evaluation:** no Recall@K, MRR, or nDCG.
- **In-memory storage:** `InMemoryVectorStore` does a brute-force scan and is not persistent or distributed.
- **Default ONNX Runtime threading:** `SessionOptions` are not tuned.
- **Single-process, local execution:** not a production HTTP/gRPC serving layer.

---

## Future Work

None of these are implemented yet.

- [ ] Profile `SessionOptions` (`intra_op_num_threads`, `inter_op_num_threads`, `execution_mode`), test length-bucketed batching, and measure `ORT_ENABLE_ALL`
- [ ] Compare static (calibrated) with dynamic INT8 quantization for batched throughput
- [ ] Build a model internals module with raw `transformers` + `torch` to inspect tokenization, masking, and pooling
- [ ] Evaluate Recall@K, MRR, and nDCG on a labeled dataset
- [ ] Wrap `OnnxEmbeddingService` in an async API (e.g. FastAPI) for concurrent load testing
