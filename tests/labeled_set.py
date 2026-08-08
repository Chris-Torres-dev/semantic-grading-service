"""Labeled grading cases: (question, student_answer, correct_answer, expected).

`expected` is the expected verdict: "correct", "partial", or "wrong".
Used by the unit suite (with the stub embedder) and available for manual
checks against the real model.
"""

LABELED_CASES = [
    # --- correct: same meaning, different wording / notation ---
    (
        "What is the chemical formula for water?",
        "H2O",
        "water",
        "correct",
    ),
    (
        "Name the molecule that makes up most of the human body.",
        "dihydrogen monoxide",
        "water",
        "correct",
    ),
    (
        "What is the powerhouse of the cell?",
        "the mitochondria",
        "the powerhouse of the cell is the mitochondria",
        "correct",
    ),
    (
        "What is the capital of France?",
        "Paris",
        "The capital of France is Paris.",
        "correct",
    ),
    (
        "How is speed calculated?",
        "distance divided by time",
        "speed = distance / time",
        "correct",
    ),

    # --- partial: on the right track, incomplete ---
    (
        "Why do cells have mitochondria?",
        "because cells need energy",
        "mitochondria produce energy (ATP) for the cell",
        "partial",
    ),

    # --- wrong: unrelated or incorrect ---
    (
        "What is the powerhouse of the cell?",
        "photosynthesis",
        "the mitochondria",
        "wrong",
    ),
    (
        "What is the capital of France?",
        "gravity pulls objects toward each other",
        "Paris",
        "wrong",
    ),
    (
        "What is the chemical formula for water?",
        "the mitochondria",
        "H2O",
        "wrong",
    ),

    # --- edge: empty answer must be wrong, score 0 ---
    (
        "What is the capital of France?",
        "",
        "Paris",
        "wrong",
    ),
    (
        "What is the capital of France?",
        "   ...  ",
        "Paris",
        "wrong",
    ),
]
