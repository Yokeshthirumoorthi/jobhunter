"""Sentence embedding and JD-vs-resume similarity scoring."""

import numpy as np


def load_model(name: str):
    """Load the named local sentence-transformer embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def encode(model, sentences: list[str]) -> np.ndarray:
    """Embed sentences into an L2-normalized float32 matrix (one row each)."""
    dim = model.get_sentence_embedding_dimension()
    if not sentences:
        return np.zeros((0, dim), dtype=np.float32)
    return np.asarray(
        model.encode(
            sentences,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )


def similarity_matrix(jd_emb: np.ndarray, resume_emb: np.ndarray) -> np.ndarray:
    """Cosine similarity of every JD sentence (rows) against every resume
    sentence (columns)."""
    from sklearn.metrics.pairwise import cosine_similarity

    return cosine_similarity(jd_emb, resume_emb)
