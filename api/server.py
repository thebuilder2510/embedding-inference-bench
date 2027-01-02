import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from embedding.config import MODEL_ID, MODEL_REVISION
from optimization.onnx_service import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_INTRA_OP_THREADS,
    OnnxEmbeddingService,
    load_onnx_int8_model,
)

service: OnnxEmbeddingService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    model = load_onnx_int8_model()
    service = OnnxEmbeddingService(model)
    # Warm-up call so the first real request doesn't pay cold-start overhead.
    service.embed(["warmup"], is_query=True)
    yield
    service = None


app = FastAPI(
    title="bge-base-en-v1.5 ONNX INT8 Embedding Service",
    version="1.0.0",
    lifespan=lifespan,
)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="Texts to embed.")
    is_query: bool = Field(False, description="Prepend BGE query instruction prefix.")
    batch_size: int = Field(DEFAULT_BATCH_SIZE, ge=1, le=64)
    sort_by_length: bool = Field(True, description="Sort by length before batching to reduce padding.")


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    dim: int
    count: int
    latency_ms: float
    batch_size: int
    sort_by_length: bool


@app.get("/health")
def health():
    if service is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "backend": "onnx_int8",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "intra_op_num_threads": DEFAULT_INTRA_OP_THREADS or "default",
        "default_batch_size": DEFAULT_BATCH_SIZE,
    }


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    if service is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    t0 = time.perf_counter()
    vectors = service.embed(
        texts=req.texts,
        is_query=req.is_query,
        batch_size=req.batch_size,
        sort_by_length=req.sort_by_length,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return EmbedResponse(
        embeddings=vectors.tolist(),
        dim=int(vectors.shape[1]),
        count=int(vectors.shape[0]),
        latency_ms=latency_ms,
        batch_size=req.batch_size,
        sort_by_length=req.sort_by_length,
    )