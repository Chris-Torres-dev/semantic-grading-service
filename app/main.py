"""FastAPI entrypoint for the Semantic Grading microservice.

Run locally:
    uvicorn app.main:app --reload

The embedding model loads lazily on the first /grade call, so startup is fast
and the (one-time) model download happens on first real use.
"""

from __future__ import annotations

from fastapi import FastAPI

from .embedder import Embedder, get_default_embedder
from .grader import SemanticGrader
from .schemas import GradeRequest, GradeResponse

app = FastAPI(
    title="Semantic Grading Service",
    version="1.0.0",
    description=(
        "Grades short free-text answers by meaning (local embedding "
        "similarity) rather than exact string match."
    ),
)

# A single grader/embedder is reused across requests. Tests build their own
# grader with a stub embedder, so this is only constructed for the running app.
_grader: SemanticGrader | None = None


def get_grader() -> SemanticGrader:
    global _grader
    if _grader is None:
        embedder: Embedder = get_default_embedder()
        _grader = SemanticGrader(embedder)
    return _grader


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/grade", response_model=GradeResponse)
def grade(req: GradeRequest) -> GradeResponse:
    result = get_grader().grade(
        question=req.question,
        student_answer=req.student_answer,
        correct_answer=req.correct_answer,
        correct_threshold=req.correct_threshold,
        partial_threshold=req.partial_threshold,
    )
    return GradeResponse(
        correct=result.correct,
        score=result.score,
        feedback=result.feedback,
        verdict=result.verdict,
        similarity=result.similarity,
    )
