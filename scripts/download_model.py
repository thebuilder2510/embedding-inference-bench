from huggingface_hub import snapshot_download
from embedding.config import MODEL_ID, MODEL_REVISION


def download_model() -> str:
    print(f"Downloading '{MODEL_ID}' (rev: {MODEL_REVISION[:7]}) to local HF cache...")
    local_path = snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION)
    print(f"Downloaded to: {local_path}")
    return local_path


if __name__ == "__main__":
    download_model()