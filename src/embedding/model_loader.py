from sentence_transformers import SentenceTransformer
from embedding.config import DEVICE, MODEL_ID, MODEL_REVISION


def load_model(
    model_id: str = MODEL_ID,
    revision: str = MODEL_REVISION,
    device: str = DEVICE,
) -> SentenceTransformer:
    print(f"Loading '{model_id}' (rev: {revision[:7]}) on device '{device}'...")
    return SentenceTransformer(model_id, revision=revision, device=device)