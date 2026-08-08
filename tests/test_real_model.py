"""End-to-end check against the REAL sentence-transformers model.

This is skipped by default because it downloads (~80MB on first run) and needs
network access the first time. Enable it once your environment can reach the
model, to confirm the production thresholds grade the labeled set sensibly:

    RUN_REAL_MODEL=1 pytest tests/test_real_model.py -v

It asserts a high accuracy on the labeled set rather than every single case,
since real-model similarities are continuous and a single borderline example
shouldn't fail the build.
"""

from __future__ import annotations

import os

import pytest

from app.embedder import SentenceTransformerEmbedder
from app.grader import SemanticGrader

from .labeled_set import LABELED_CASES

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_REAL_MODEL") != "1",
    reason="set RUN_REAL_MODEL=1 to run the real-model end-to-end test",
)


@pytest.fixture(scope="module")
def real_grader() -> SemanticGrader:
    return SemanticGrader(SentenceTransformerEmbedder())


def test_real_model_labeled_accuracy(real_grader):
    hits = 0
    misses = []
    for q, s, c, expected in LABELED_CASES:
        got = real_grader.grade(q, s, c).verdict
        if got == expected:
            hits += 1
        else:
            misses.append((s, c, expected, got))
    accuracy = hits / len(LABELED_CASES)
    assert accuracy >= 0.8, f"accuracy {accuracy:.2f}; misses={misses}"


def test_real_model_paraphrase_is_correct(real_grader):
    r = real_grader.grade("Chemical formula for water?", "H2O", "water")
    assert r.correct is True


def test_real_model_empty_is_wrong(real_grader):
    r = real_grader.grade("Q?", "", "Paris")
    assert r.correct is False and r.score == 0.0
