import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from embedding.config import MODEL_ID, MODEL_REVISION
from optimization.onnx_service import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_INTRA_OP_THREADS,
    OnnxEmbeddingService,
    load_onnx_int8_model,
)

MAX_TEXTS = 64
MAX_TEXT_LENGTH = 8000
MAX_TOKENS = 512

service: OnnxEmbeddingService | None = None
_inference_lock = threading.Lock()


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
    texts: list[str] = Field(..., min_length=1, max_length=MAX_TEXTS, description="Texts to embed.")
    is_query: bool = Field(False, description="Prepend BGE query instruction prefix.")
    batch_size: int = Field(DEFAULT_BATCH_SIZE, ge=1, le=MAX_TEXTS)

    @field_validator("texts")
    @classmethod
    def validate_text_lengths(cls, values: list[str]) -> list[str]:
        for i, text in enumerate(values):
            if len(text) > MAX_TEXT_LENGTH:
                raise ValueError(f"texts[{i}] exceeds max length of {MAX_TEXT_LENGTH} characters.")
        return values


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    dim: int
    count: int
    latency_ms: float
    batch_size: int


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
        "max_texts": MAX_TEXTS,
        "max_text_length": MAX_TEXT_LENGTH,
        "max_tokens": MAX_TOKENS,
    }


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    if service is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    tokenizer = service.model.tokenizer
    texts_to_check = (
        [f"{service.query_instruction}{t}" for t in req.texts]
        if req.is_query
        else req.texts
    )
    for i, text in enumerate(texts_to_check):
        token_count = len(tokenizer.encode(text, add_special_tokens=True, truncation=False))
        if token_count > MAX_TOKENS:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"texts[{i}] has {token_count} tokens, exceeding the model limit "
                    f"of {MAX_TOKENS} tokens."
                ),
            )

    t0 = time.perf_counter()
    with _inference_lock:
        vectors = service.embed(
            texts=req.texts,
            is_query=req.is_query,
            batch_size=req.batch_size,
        )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return EmbedResponse(
        embeddings=vectors.tolist(),
        dim=int(vectors.shape[1]),
        count=int(vectors.shape[0]),
        latency_ms=latency_ms,
        batch_size=req.batch_size,
    )