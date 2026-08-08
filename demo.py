"""Quick CLI demo of the grader against the real model (no server needed).

    python demo.py

Downloads the model on first run, then grades a handful of example answers so
you can eyeball the scores and verdicts.
"""

from __future__ import annotations

from app.embedder import SentenceTransformerEmbedder
from app.grader import SemanticGrader

EXAMPLES = [
    ("Chemical formula for water?", "H2O", "water"),
    ("What is the powerhouse of the cell?", "mitochondria", "the mitochondria"),
    ("What is the powerhouse of the cell?", "photosynthesis", "the mitochondria"),
    ("How is speed calculated?", "distance over time", "speed = distance / time"),
    ("Why do cells have mitochondria?", "cells need energy",
     "mitochondria produce ATP for the cell"),
    ("Capital of France?", "", "Paris"),
]


def main() -> None:
    grader = SemanticGrader(SentenceTransformerEmbedder())
    print(f"{'verdict':8}  {'score':>5}  {'sim':>6}  answer -> correct")
    print("-" * 64)
    for q, student, correct in EXAMPLES:
        r = grader.grade(q, student, correct)
        shown = student or "(empty)"
        print(
            f"{r.verdict:8}  {r.score:>5.2f}  {r.similarity:>6.2f}  "
            f"{shown!r} -> {correct!r}"
        )
        print(f"{'':8}  feedback: {r.feedback}")


if __name__ == "__main__":
    main()
