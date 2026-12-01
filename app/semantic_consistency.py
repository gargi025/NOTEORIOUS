"""
Sentence embeddings, shared by semantic consistency and note retrieval.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class Embedder:

    def __init__(self, model_name: Optional[str] = None):
        from sentence_transformers import SentenceTransformer

        from app.config import settings

        self.model_name = model_name or settings.embedding_model
        self.model = SentenceTransformer(self.model_name)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return np.asarray(
            self.model.encode(list(texts), normalize_embeddings=True),
            dtype=np.float32,
        )


class LexicalEmbedder:
    """
    Model-free bag-of-words embedder (feature hashing). Much weaker than
    MiniLM; only for running evaluations/tests without downloading models.
    Never used unless chosen explicitly.
    """

    model_name = "lexical-hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        import hashlib
        import re

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


def semantic_score(embedder, candidate: str, context: str) -> float:
    """Cosine similarity of candidate vs. context, mapped [-1, 1] -> [0, 1]."""

    if not context.strip():
        return 0.5
    vectors = embedder.embed([candidate, context])
    similarity = float(np.dot(vectors[0], vectors[1]))
    return (similarity + 1.0) / 2.0


_embedder: Optional[Embedder] = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


# Backwards-compatible API -------------------------------------------------

class SemanticConsistency:

    def __init__(self, embedder=None):
        self.embedder = embedder or get_embedder()

    def score(self, candidate, context):
        return semantic_score(self.embedder, candidate, context)


def calculate_semantic_consistency(candidate, context):
    return semantic_score(get_embedder(), candidate, context)
