"""A deterministic, offline stub embedder for tests.

It hand-maps a fixed vocabulary of concepts to vectors so that answers meaning
"the same thing" (e.g. "H2O" and "water") get near-identical vectors and
unrelated answers get orthogonal ones. This lets the grading logic, thresholds,
verdict mapping, and API contract be tested fast and without any model download
or network access. The *real* model is exercised separately in
``test_real_model.py`` (skipped unless explicitly enabled).
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

# Each concept is one orthogonal basis direction. Synonyms/paraphrases that
# should grade as "correct" map to the same concept. Partly-overlapping answers
# map to a blend so their cosine lands in the "partial" band.
_CONCEPTS = [
    "water",
    "mitochondria",
    "photosynthesis",
    "gravity",
    "france_capital",
    "speed_formula",
    "osmosis",
    "unrelated_a",
    "unrelated_b",
]
_INDEX = {name: i for i, name in enumerate(_CONCEPTS)}
_DIM = len(_CONCEPTS)


def _basis(name: str) -> np.ndarray:
    v = np.zeros(_DIM, dtype=np.float32)
    v[_INDEX[name]] = 1.0
    return v


def _blend(*parts: tuple[str, float]) -> np.ndarray:
    v = np.zeros(_DIM, dtype=np.float32)
    for name, weight in parts:
        v[_INDEX[name]] += weight
    return v


# Map a normalized answer string to a concept vector. Keys are matched as
# whole-word / substring signals; first match wins in listed order.
_RULES: list[tuple[str, np.ndarray]] = [
    (r"\bh2o\b|water|dihydrogen", _basis("water")),
    (r"mitochondri|powerhouse of the cell|cellular respiration|make.*energy|produce.*atp",
     _basis("mitochondria")),
    (r"photosynthesis|light into|convert.*sunlight|sunlight.*energy",
     _basis("photosynthesis")),
    (r"gravity|gravitational|attract.*mass|force.*pulls",
     _basis("gravity")),
    (r"paris|capital of france", _basis("france_capital")),
    (r"speed|distance.*(divided|over|/).*time|v\s*=\s*d\s*/\s*t|velocity",
     _basis("speed_formula")),
    (r"osmosis|water.*membrane|semi.?permeable", _basis("osmosis")),
    # A deliberately partial answer: mentions cells + energy but not the organelle.
    (r"cells need energy|energy for the cell",
     _blend(("mitochondria", 0.6), ("unrelated_a", 0.55))),
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


class StubEmbedder:
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        for t in texts:
            norm = _normalize(t)
            vec = None
            for pattern, v in _RULES:
                if re.search(pattern, norm):
                    vec = v.copy()
                    break
            if vec is None:
                # Unknown text -> its own pseudo-random but deterministic
                # direction, so two unknown-but-different answers are unrelated.
                rng = np.random.default_rng(abs(hash(norm)) % (2**32))
                vec = rng.standard_normal(_DIM).astype(np.float32)
            out.append(vec)
        return np.vstack(out)
