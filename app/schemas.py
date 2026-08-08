"""Request/response models for the grading API.

The wire contract is exactly:
    POST /grade { question, studentAnswer, correctAnswer }
        -> { correct, score, feedback }

Field names use camelCase on the wire (matching the task spec) while the Python
attributes stay snake_case, via aliases.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class GradeRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    question: str = Field(
        default="",
        description="The question being answered (used for context only).",
    )
    student_answer: str = Field(
        alias="studentAnswer",
        description="The student's free-text answer to grade.",
    )
    correct_answer: str = Field(
        alias="correctAnswer",
        description="The reference/correct answer to grade against.",
    )
    # Optional per-request threshold overrides. Omit to use service defaults.
    correct_threshold: float | None = Field(
        default=None, alias="correctThreshold", ge=0.0, le=1.0
    )
    partial_threshold: float | None = Field(
        default=None, alias="partialThreshold", ge=0.0, le=1.0
    )


class GradeResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    correct: bool = Field(description="True if the answer means the same thing.")
    score: float = Field(description="Similarity-based score in [0, 1].")
    feedback: str = Field(description="Short human-readable feedback.")
    # Extra, non-breaking detail beyond the minimal contract.
    verdict: str = Field(description='"correct" | "partial" | "wrong".')
    similarity: float = Field(description="Raw cosine similarity (may be <0).")
