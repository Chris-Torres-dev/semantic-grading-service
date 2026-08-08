"""Offline test suite for the semantic grading service.

Runs entirely without network or the real model, using the deterministic
StubEmbedder, so it's fast and reproducible in CI. Covers:
  * verdict/threshold mapping on the labeled set
  * empty / near-empty answer handling
  * score bounds and the correct<->verdict invariant
  * the HTTP contract of POST /grade via FastAPI's TestClient
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.grader import SemanticGrader
from app.main import app, get_grader
from app.schemas import GradeResponse

from .labeled_set import LABELED_CASES
from .stub_embedder import StubEmbedder


@pytest.fixture
def grader() -> SemanticGrader:
    # Thresholds tuned to the stub's geometry: exact-concept matches have
    # cosine 1.0, the crafted partial blend ~0.5-0.75, unrelated ~0.
    return SemanticGrader(
        StubEmbedder(), correct_threshold=0.8, partial_threshold=0.3
    )


@pytest.mark.parametrize(
    "question,student,correct,expected",
    LABELED_CASES,
    ids=[f"{c[3]}::{c[1][:20] or 'empty'}" for c in LABELED_CASES],
)
def test_labeled_verdicts(grader, question, student, correct, expected):
    result = grader.grade(question, student, correct)
    assert result.verdict == expected, (
        f"'{student}' vs '{correct}': got {result.verdict} "
        f"(sim={result.similarity}), expected {expected}"
    )


def test_labeled_set_accuracy(grader):
    """Every labeled case should get its expected verdict."""
    hits = sum(
        grader.grade(q, s, c).verdict == e for q, s, c, e in LABELED_CASES
    )
    assert hits == len(LABELED_CASES)


def test_empty_answer_is_wrong_score_zero(grader):
    r = grader.grade("Q?", "", "Paris")
    assert r.verdict == "wrong"
    assert r.correct is False
    assert r.score == 0.0
    assert r.feedback == "No answer provided."


def test_whitespace_punctuation_answer_is_wrong(grader):
    r = grader.grade("Q?", "  .. , ", "Paris")
    assert r.verdict == "wrong"
    assert r.score == 0.0


def test_score_is_bounded(grader):
    for q, s, c, _ in LABELED_CASES:
        r = grader.grade(q, s, c)
        assert 0.0 <= r.score <= 1.0


def test_correct_flag_matches_verdict(grader):
    for q, s, c, _ in LABELED_CASES:
        r = grader.grade(q, s, c)
        assert r.correct == (r.verdict == "correct")


def test_threshold_validation():
    with pytest.raises(ValueError):
        SemanticGrader(StubEmbedder(), correct_threshold=0.3, partial_threshold=0.8)


# --------------------------------------------------------------------------- #
# HTTP contract
# --------------------------------------------------------------------------- #

@pytest.fixture
def client():
    # Override the app's grader with the deterministic stub-backed one.
    stub_grader = SemanticGrader(
        StubEmbedder(), correct_threshold=0.8, partial_threshold=0.3
    )
    app.dependency_overrides = {}
    # get_grader is called inside the route; monkeypatch its module global.
    import app.main as main_module

    main_module._grader = stub_grader
    yield TestClient(app)
    main_module._grader = None


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_grade_contract_correct(client):
    r = client.post(
        "/grade",
        json={
            "question": "What is the chemical formula for water?",
            "studentAnswer": "H2O",
            "correctAnswer": "water",
        },
    )
    assert r.status_code == 200
    body = r.json()
    # Required contract fields present and well-typed.
    assert set(["correct", "score", "feedback"]).issubset(body.keys())
    assert isinstance(body["correct"], bool)
    assert isinstance(body["score"], (int, float))
    assert isinstance(body["feedback"], str)
    assert body["correct"] is True
    assert 0.0 <= body["score"] <= 1.0


def test_grade_contract_wrong(client):
    r = client.post(
        "/grade",
        json={
            "question": "What is the powerhouse of the cell?",
            "studentAnswer": "photosynthesis",
            "correctAnswer": "the mitochondria",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["correct"] is False


def test_grade_empty_answer_contract(client):
    r = client.post(
        "/grade",
        json={
            "question": "What is the capital of France?",
            "studentAnswer": "",
            "correctAnswer": "Paris",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["correct"] is False
    assert body["score"] == 0.0


def test_grade_missing_required_field_is_422(client):
    r = client.post("/grade", json={"question": "Q", "studentAnswer": "a"})
    assert r.status_code == 422  # correctAnswer missing


def test_response_model_shape():
    # The response model exposes exactly the documented fields.
    fields = set(GradeResponse.model_fields.keys())
    assert {"correct", "score", "feedback", "verdict", "similarity"} == fields
