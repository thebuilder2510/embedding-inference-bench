from sentence_transformers import SentenceTransformer
from embedding.config import DEVICE, MODEL_ID


def load_model(model_id: str = MODEL_ID, device: str = DEVICE) -> SentenceTransformer:
    """Load the embedding model from the local Hugging Face cache onto the target device."""
    print(f"Loading '{model_id}' on device '{device}'...")
    model = SentenceTransformer(model_id, device=device)
    return model