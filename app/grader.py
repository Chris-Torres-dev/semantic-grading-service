"""Semantic grading logic.

Scores a student's free-text answer against the correct answer using cosine
similarity of local embeddings, maps the similarity to a 0-1 score and a
correct/partial/wrong verdict, and produces short human feedback.

Design notes / justifications
------------------------------
* **Similarity metric.** Cosine similarity of embeddings, which measures
  meaning-overlap independent of length or exact wording. Raw cosine for this
  model typically lands in roughly [-0.1, 1.0] for English text, so we clamp to
  [0, 1] and expose that as the reported ``score``.

* **Thresholds (justified, tunable in one place).** Two cutoffs:
    - ``correct_threshold = 0.60`` — at/above this the answer means the same
      thing. Chosen so paraphrases and notation swaps ("H2O" vs "water",
      "cellular respiration" vs "how cells make energy") pass, while
      topically-adjacent-but-wrong answers do not.
    - ``partial_threshold = 0.40`` — between the two cutoffs the answer is on
      the right track but incomplete or imprecise. Below it the answer is wrong.
  These are defaults; callers can override per request or globally.

* **Empty / near-empty answers.** A blank or whitespace/punctuation-only student
  answer is graded ``wrong`` with score 0 without calling the model — there is
  nothing to compare and we never want an empty string to score highly by
  accident.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .embedder import Embedder

DEFAULT_CORRECT_THRESHOLD = 0.60
DEFAULT_PARTIAL_THRESHOLD = 0.40

# Answers with fewer than this many alphanumeric characters are treated as
# empty/near-empty and short-circuited to a wrong verdict.
_MIN_MEANINGFUL_CHARS = 1


@dataclass(frozen=True)
class GradeResult:
    correct: bool
    score: float
    feedback: str
    verdict: str  # "correct" | "partial" | "wrong"
    similarity: float


def _meaningful_char_count(text: str) -> int:
    return len(re.sub(r"[^0-9a-zA-Z]", "", text or ""))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _feedback(verdict: str, question: str) -> str:
    if verdict == "correct":
        return "Correct — that captures the key idea."
    if verdict == "partial":
        return "Close — you're on the right track but missed part of the point."
    return "Not quite — this doesn't match the expected answer."


class SemanticGrader:
    def __init__(
        self,
        embedder: Embedder,
        correct_threshold: float = DEFAULT_CORRECT_THRESHOLD,
        partial_threshold: float = DEFAULT_PARTIAL_THRESHOLD,
    ) -> None:
        if not 0.0 <= partial_threshold <= correct_threshold <= 1.0:
            raise ValueError(
                "thresholds must satisfy 0 <= partial <= correct <= 1"
            )
        self._embedder = embedder
        self._correct_threshold = correct_threshold
        self._partial_threshold = partial_threshold

    def grade(
        self,
        question: str,
        student_answer: str,
        correct_answer: str,
        correct_threshold: float | None = None,
        partial_threshold: float | None = None,
    ) -> GradeResult:
        ct = self._correct_threshold if correct_threshold is None else correct_threshold
        pt = self._partial_threshold if partial_threshold is None else partial_threshold

        # Empty / near-empty student answer: nothing to grade.
        if _meaningful_char_count(student_answer) < _MIN_MEANINGFUL_CHARS:
            return GradeResult(
                correct=False,
                score=0.0,
                feedback="No answer provided.",
                verdict="wrong",
                similarity=0.0,
            )

        vectors = self._embedder.encode([student_answer, correct_answer])
        similarity = _cosine(vectors[0], vectors[1])
        score = max(0.0, min(1.0, similarity))

        if similarity >= ct:
            verdict = "correct"
        elif similarity >= pt:
            verdict = "partial"
        else:
            verdict = "wrong"

        return GradeResult(
            correct=(verdict == "correct"),
            score=round(score, 4),
            feedback=_feedback(verdict, question),
            verdict=verdict,
            similarity=round(similarity, 4),
        )
