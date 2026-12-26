from huggingface_hub import snapshot_download
from embedding.config import MODEL_ID


def main() -> None:
    print(f"Downloading '{MODEL_ID}' to the local Hugging Face cache...")
    local_path = snapshot_download(repo_id=MODEL_ID)
    print(f"Done! Model cached at:\n{local_path}")


if __name__ == "__main__":
    main()