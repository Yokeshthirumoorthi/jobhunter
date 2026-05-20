"""Sentence embedding for the analysis pipeline."""

import numpy as np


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
