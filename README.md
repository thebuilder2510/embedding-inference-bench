```markdown
# embedding-inference-bench

Local CPU embedding inference engineering benchmark and serving pipeline for **`BAAI/bge-base-en-v1.5`** (pinned to revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`).

Goals:
1. **Reproducibility:** Clone the repo, install pinned dependencies, export the ONNX INT8 model, and reproduce retrieval evaluation, padding diagnostics, and footprint measurements.
2. **RAG Serving:** Serve the quantized ONNX INT8 model behind a validated, thread-safe FastAPI service (`POST /embed`) ready to plug into a local RAG pipeline.

---

## Key Findings

- INT8 weights are 3.98× smaller than FP32 (105.05 MB vs. 417.67 MB).
- On SciFact, INT8 lowers nDCG@10 by about 0.006.
- On 64 SciFact abstracts, length-unaware batching reduced INT8 throughput through padding.

| SciFact test (batch 16) | FP32 | ONNX INT8 |
| --- | ---: | ---: |
| nDCG@10 | 0.7404 | 0.7345 |
| Recall@10 | 0.8742 | 0.8709 |
| MRR@10 | 0.7034 | 0.6983 |

## Limitations

- All measurements come from one laptop.
- The padding diagnostic covers 64 abstracts and INT8 only.
- The batching regression in the first benchmark remains unexplained.

---

## Reference Environment

- **OS:** Windows 11 (`Balanced` power scheme)
- **CPU:** 13th Gen Intel Core i5-1335U
- **Python:** 3.12.10
- **Model:** `BAAI/bge-base-en-v1.5` (`768`-dim, L2-normalized, 512-token context window, revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`)
- **Quantized artifact:** `artifacts/bge-base-onnx-int8/onnx/model_quint8_avx2.onnx`

> **Note on hardware variance:** Latency, throughput, and RSS figures are specific to the host above. Results should be **comparable, not identical**, on other hardware and OS configurations.

---

## Quickstart (Clone to Run)

Run these steps in order from the repository root:

### 1. Install pinned dependencies
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 2. Download the pinned FP32 model
Ensure the Hugging Face cache contains `BAAI/bge-base-en-v1.5` at the pinned revision:
```powershell
python scripts/download_model.py
```

### 3. Export & quantize to ONNX INT8
Produces `artifacts/bge-base-onnx-int8/onnx/model_quint8_avx2.onnx`:
```powershell
python optimization/onnx_exporter.py
```

### 4. Run SciFact retrieval evaluation
Fetches `BeIR/scifact` (5,183 documents, 300 queries) and evaluates both backends:
```powershell
python -m benchmarks.eval_scifact --backend fp32
python -m benchmarks.eval_scifact --backend onnx_int8
```

### 5. Run the padding waste diagnostic
```powershell
python -m benchmarks.diagnose_batching_cause
```

### 6. Measure isolated disk & RSS footprint
Spawns a fresh Python subprocess per backend so the first loaded model never inflates the second's RSS reading, and writes `benchmarks/results/footprint.json`:
```powershell
python benchmarks/measure_footprint.py
```

### 7. Run the full test suite
```powershell
python -m pytest -v
```

### 8. Start the FastAPI embedding server
```powershell
uvicorn api.server:app --host 127.0.0.1 --port 8000
```

---

## Model Footprint Results (`fp32` vs. `onnx_int8`)

Measured via `python benchmarks/measure_footprint.py` in isolated subprocesses:

| Metric | FP32 (`model.safetensors`) | ONNX INT8 (`model_quint8_avx2.onnx`) | Reduction |
| :--- | ---: | ---: | ---: |
| **Disk size** | 417.67 MB | 105.05 MB | **3.98x smaller** |
| **RSS before load** | 375.69 MB | 375.65 MB | — |
| **RSS after load + warmup** | 724.51 MB | 543.51 MB | — |
| **RSS delta** | 348.82 MB | 167.86 MB | **2.08x lower** |

---

## Batching & Padding Diagnostic

Measured on 64 `BeIR/scifact` abstracts via `python -m benchmarks.diagnose_batching_cause`:

| Batch Size | Unsorted Pad % | Sorted Pad % | Unsorted (items/s) | Sorted (items/s) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0% | 0.0% | 3.14 | 3.22 | 1.03x |
| 4 | 26.5% | 3.1% | 2.27 | 3.22 | **1.42x** |
| 8 | 32.2% | 6.4% | 2.13 | 3.20 | **1.50x** |
| 16 | 35.5% | 13.0% | 2.07 | 2.83 | **1.37x** |

Notes:
- `sentence-transformers==5.7.0`'s `encode()` already performs **intra-call length sorting and order restoration** internally, so `OnnxEmbeddingService.embed()` delegates batching directly to `encode()` with `DEFAULT_BATCH_SIZE = 8` rather than duplicating manual sorting logic.
- Under dynamic INT8 activation quantization (`model_quint8_avx2.onnx`), very short strings padded alongside much longer passages in the same batch experience slight activation scale drift compared to batch-size-1 encoding. `tests/test_onnx_batching.py` verifies order preservation via similarity matrix `argmax` matching the diagonal rather than strict element-wise equality.

---

## FastAPI Contract & RAG Integration

> **Security notice:** `POST /embed` has **no authentication, rate limiting, or TLS** and is **not ready for public internet exposure**. Run it on localhost or inside a private network behind an API gateway/reverse proxy.

### `GET /health`
Reports service status, backend (`onnx_int8`), and enforced limits (`max_texts: 64`, `max_text_length: 8000`, `max_tokens: 512`).

### `POST /embed`
Request body:
```json
{
  "texts": ["What is retrieval-augmented generation?"],
  "is_query": true,
  "batch_size": 8
}
```

Safeguards:
- **Batch size limit:** Rejects empty batches or `len(texts) > 64` with HTTP `422`.
- **Character pre-check:** Rejects any text longer than `8000` characters with HTTP `422`.
- **Strict token limit:** Tokenizes each input (`truncation=False`, including the query instruction prefix when `is_query=True`) and rejects anything exceeding **`512` tokens** with HTTP `422` to prevent silent truncation.
- **Concurrency serialization:** A single `threading.Lock()` guards `service.embed()` so concurrent HTTP requests do not contend for CPU threads.

---

## Repository Layout

- `api/server.py` — Hardened FastAPI server (`/health`, `/embed`)
- `optimization/onnx_exporter.py` — ONNX export & INT8 dynamic quantization (`avx2`)
- `optimization/onnx_service.py` — `OnnxEmbeddingService` wrapper over `sentence-transformers` ONNX INT8
- `scripts/download_model.py` — Downloads pinned FP32 model into Hugging Face cache
- `benchmarks/eval_scifact.py` — `BeIR/scifact` retrieval evaluation
- `benchmarks/diagnose_batching_cause.py` — Padding waste diagnostic across batch sizes
- `benchmarks/measure_footprint.py` — Isolated-subprocess disk & RSS footprint benchmark
- `benchmarks/results/footprint.json` — Measured footprint output
- `tests/` — Contract, chunker, batching order, and FastAPI endpoint tests
- `requirements.txt` — Pinned runtime & test dependencies
- `pyproject.toml` — Package metadata for editable install (`pip install -e .`)

```
