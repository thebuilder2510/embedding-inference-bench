from pathlib import Path
from sentence_transformers import (
    SentenceTransformer,
    export_dynamic_quantized_onnx_model,
)
from embedding.config import MODEL_ID, MODEL_REVISION

EXPORT_DIR = Path("artifacts/bge-base-onnx-int8")
QUANTIZATION_CONFIG = "avx2"  # Options: "arm64", "avx2", "avx512", "avx512_vnni"


def export_and_quantize() -> None:
    print(f"Exporting '{MODEL_ID}' to ONNX backend...")
    model = SentenceTransformer(
    MODEL_ID,
    revision=MODEL_REVISION,
    backend="onnx",
    model_kwargs={"export": True},
)

    # Save tokenizer, pooling, and model configs so the folder can reload cleanly
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(EXPORT_DIR))
    print(f"Saved base ONNX model and configs to: {EXPORT_DIR}")

    # Apply INT8 dynamic quantization (no calibration dataset required)
    print(f"Applying INT8 dynamic quantization ({QUANTIZATION_CONFIG})...")
    export_dynamic_quantized_onnx_model(
        model,
        quantization_config=QUANTIZATION_CONFIG,
        model_name_or_path=str(EXPORT_DIR),
    )

    quantized_path = EXPORT_DIR / "onnx" / f"model_quint8_{QUANTIZATION_CONFIG}.onnx"
    if quantized_path.exists():
        size_mb = quantized_path.stat().st_size / (1024 * 1024)
        print(f"\nDone! Quantized model saved at: {quantized_path}")
        print(f"Quantized file size: {size_mb:.2f} MB")
    else:
        onnx_files = list((EXPORT_DIR / "onnx").glob("*.onnx"))
        print("\nExport finished. Found ONNX files:")
        for f in onnx_files:
            print(f"  {f.name}: {f.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    export_and_quantize()