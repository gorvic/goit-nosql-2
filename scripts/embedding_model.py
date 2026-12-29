
import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT_DIR / "data" / "cache" / "huggingface"

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(CACHE_DIR / "sentence_transformers")

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Transformer, Pooling



MODEL_NAME = "allenai/specter2_base"
MAX_SEQ_LENGTH = 512
EMBEDDING_DIM = 768
BATCH_SIZE = 16


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Model: {MODEL_NAME}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device.upper()}")
    print(f"Model cache: {CACHE_DIR}")

    if device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        print(f"GPU: {properties.name}")
        print(f"GPU memory: {properties.total_memory / 1024**3:.2f} GiB")
        print(f"CUDA version: {torch.version.cuda}")

    transformer = Transformer(MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH)
    pooling = Pooling(transformer.get_embedding_dimension(), pooling_mode="cls")

    model = SentenceTransformer(modules=[transformer, pooling], device=device)

    print(f"Embedding dimension: {model.get_embedding_dimension()}")
    print(f"Maximum sequence length: {model.max_seq_length}")
    print("Pooling: CLS")

    return model


def encode_texts(model, texts, batch_size=BATCH_SIZE, normalize=True, show_progress=True):
    while True:
        try:
            return model.encode(
                texts, batch_size=batch_size,
                normalize_embeddings=normalize,
                show_progress_bar=show_progress,
                convert_to_numpy=True
            )
        except torch.cuda.OutOfMemoryError:
            if model.device.type != "cuda":
                raise

        torch.cuda.empty_cache()

        if batch_size > 1:
            batch_size = max(1, batch_size // 2)
            print(f"Insufficient GPU memory. Reducing batch size to {batch_size}.")
        else:
            print("Insufficient GPU memory. Switching to CPU.")
            model.to("cpu")
            torch.cuda.empty_cache()
            batch_size = BATCH_SIZE


def normalize_embeddings(embeddings):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Zero-length embedding detected")

    return embeddings / norms
