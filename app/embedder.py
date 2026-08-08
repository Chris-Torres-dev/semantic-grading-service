"""Embedding backend for the semantic grading service.

The grader depends on the small `Embedder` protocol below, not on
`sentence-transformers` directly. Production uses `SentenceTransformerEmbedder`
(local model, no API key). Tests inject a deterministic fake so the suite runs
fast and fully offline.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol, Sequence

import numpy as np

# Small, fast, widely-used general-purpose model. ~80MB, downloads once on first
# run and is cached locally thereafter. Runs on CPU; no API key required.
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


class Embedder(Protocol):
    """Anything that can turn texts into unit-comparable vectors."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return a (len(texts), dim) float32 array of embeddings."""
        ...


class SentenceTransformerEmbedder:
    """Production embedder backed by a local sentence-transformers model.

    The model is loaded lazily on first use so importing this module (e.g. in
    tooling or tests) never triggers a multi-hundred-MB download.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self._model_name = model_name
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            # Imported here, not at module top, so the dependency is only
            # required when the real embedder is actually used.
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._ensure_model()
        vectors = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        return np.asarray(vectors, dtype=np.float32)


@lru_cache(maxsize=1)
def get_default_embedder() -> SentenceTransformerEmbedder:
    """Process-wide singleton so the model is loaded at most once."""
    return SentenceTransformerEmbedder()
