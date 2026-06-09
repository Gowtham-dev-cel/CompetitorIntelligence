import logging

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def generate_embeddings(texts: list[str], prompt: str | None = None) -> np.ndarray:
    """Generate embeddings from text using sentence-transformers.

    Args:
        texts: List of strings to embed.
        prompt: Optional instruction prefix for the model.
                For BGE models, use:
                "Represent this sentence for searching relevant passages: "
                for query inputs to improve retrieval quality.
    """
    model = _get_embedder()
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        prompt=prompt,
        normalize_embeddings=True,
    )
    return embeddings.astype(np.float32)


def parse_embedding(vector):
    if isinstance(vector, str):
        vector = vector.strip("[]")
        vector = [float(x) for x in vector.split(",")]
    return np.array(vector, dtype=np.float32)
