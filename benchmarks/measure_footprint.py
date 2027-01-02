import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "BAAI/bge-base-en-v1.5"
MODEL_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
INT8_MODEL_PATH = Path("artifacts/bge-base-onnx-int8/onnx/model_quint8_avx2.onnx")
OUTPUT_PATH = Path("benchmarks/results/footprint.json")

_WORKER_CODE = r"""
import json
import sys
import psutil
from sentence_transformers import SentenceTransformer

backend = sys.argv[1]
model_id = sys.argv[2]
revision = sys.argv[3]
int8_dir = sys.argv[4]

proc = psutil.Process()
rss_before_mb = proc.memory_info().rss / (1024 ** 2)

if backend == "fp32":
    model = SentenceTransformer(model_id, revision=revision, local_files_only=True)
elif backend == "onnx_int8":
    model = SentenceTransformer(
        int8_dir,
        backend="onnx",
        model_kwargs={"file_name": "onnx/model_quint8_avx2.onnx"},
    )
else:
    raise ValueError(f"Unknown backend: {backend}")

_ = model.encode(["warmup"], show_progress_bar=False)
rss_after_mb = proc.memory_info().rss / (1024 ** 2)

print(json.dumps({
    "rss_before_mb": round(rss_before_mb, 2),
    "rss_after_mb": round(rss_after_mb, 2),
    "rss_delta_mb": round(rss_after_mb - rss_before_mb, 2),
}))
"""


def _resolve_fp32_weights() -> Path:
    snapshot_dir = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_files_only=True,
        )
    )
    weights_path = snapshot_dir / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Expected FP32 weights at {weights_path}")
    return weights_path


def _measure_rss_isolated(backend: str) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _WORKER_CODE,
            backend,
            MODEL_ID,
            MODEL_REVISION,
            str(INT8_MODEL_PATH.parents[1]),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    if not INT8_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Expected INT8 model at {INT8_MODEL_PATH}")

    fp32_weights = _resolve_fp32_weights()
    fp32_disk_mb = round(fp32_weights.stat().st_size / (1024 ** 2), 2)
    int8_disk_mb = round(INT8_MODEL_PATH.stat().st_size / (1024 ** 2), 2)

    fp32_rss = _measure_rss_isolated("fp32")
    int8_rss = _measure_rss_isolated("onnx_int8")

    report = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "fp32": {
            "weights_file": "model.safetensors",
            "disk_mb": fp32_disk_mb,
            **fp32_rss,
        },
        "onnx_int8": {
            "weights_file": str(INT8_MODEL_PATH),
            "disk_mb": int8_disk_mb,
            **int8_rss,
        },
        "ratios": {
            "disk_reduction_x": round(fp32_disk_mb / int8_disk_mb, 2),
            "rss_delta_reduction_x": (
                round(fp32_rss["rss_delta_mb"] / int8_rss["rss_delta_mb"], 2)
                if int8_rss["rss_delta_mb"] > 0
                else None
            ),
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()