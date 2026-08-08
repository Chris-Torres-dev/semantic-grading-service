# Semantic Grading Microservice

Grade short-answer and fill-in-the-blank responses by **meaning**, not spelling.
`"H2O"` and `"water"` both count as correct.

A standalone FastAPI service that scores a student's free-text answer against the
correct answer using **local embedding similarity** (`sentence-transformers`) —
**no external API key, no network at inference time** after the one-time model
download.

---

## Contract

```
POST /grade
Content-Type: application/json

{
  "question":      "What is the chemical formula for water?",
  "studentAnswer": "H2O",
  "correctAnswer": "water"
}
```

Response:

```json
{
  "correct": true,
  "score": 0.83,
  "feedback": "Correct — that captures the key idea.",
  "verdict": "correct",
  "similarity": 0.83
}
```

| Field        | Type          | Meaning                                                        |
|--------------|---------------|---------------------------------------------------------------|
| `correct`    | bool          | `true` when the answer means the same thing (verdict correct). |
| `score`      | float `0–1`   | Cosine similarity clamped to `[0, 1]`.                         |
| `feedback`   | string        | Short human-readable note.                                     |
| `verdict`    | string        | `"correct"` \| `"partial"` \| `"wrong"` (extra detail).        |
| `similarity` | float         | Raw cosine (may be slightly negative; extra detail).           |

`question` is optional (context only). `studentAnswer` and `correctAnswer` are
required — a missing required field returns `422`. Optional per-request overrides
`correctThreshold` / `partialThreshold` (0–1) are accepted.

There is also `GET /health` → `{"status": "ok"}`.

---

## Run it

```bash
# 1. install
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. start the service (model downloads once on the first /grade call, ~80MB)
uvicorn app.main:app --reload

# 3. try it
curl -X POST http://127.0.0.1:8000/grade \
  -H "Content-Type: application/json" \
  -d '{"question":"Formula for water?","studentAnswer":"H2O","correctAnswer":"water"}'
```

Interactive docs: <http://127.0.0.1:8000/docs>.

CLI demo without the server (also downloads the model on first run):

```bash
python demo.py
```

---

## How it works

1. Embed `studentAnswer` and `correctAnswer` with the local
   `all-MiniLM-L6-v2` model (small, fast, CPU-only, no API key).
2. Take the **cosine similarity** of the two vectors — this measures shared
   meaning independent of wording or length.
3. Map similarity to a verdict via two thresholds and clamp it to `[0, 1]` for
   the reported `score`.

### Thresholds (and why)

Set in one place in `app/grader.py`:

- **`correct_threshold = 0.60`** — at/above this, the answer means the same
  thing. Chosen so paraphrases and notation swaps pass (`"H2O"` ≈ `"water"`,
  `"distance over time"` ≈ `"speed = distance / time"`) while
  topically-adjacent-but-wrong answers don't.
- **`partial_threshold = 0.40`** — between the two, the answer is on the right
  track but incomplete; below it, wrong.

Both are tunable globally (constructor) or per request.

### Known limitations

Pure embedding similarity on very short academic answers cannot fully separate
true terse paraphrases (e.g. `"H2O"` vs `"water"`) from same-topic-but-wrong
answers (e.g. `"photosynthesis"` vs `"mitochondria"`), because such terms are
semantically adjacent. Terse synonyms may land in `"partial"` rather than
`"correct"`. The optional LLM-judge fallback (scoped out of this task) is the
intended way to close that gap.

### Edge cases

- **Empty / whitespace / punctuation-only** student answers short-circuit to
  `verdict = "wrong"`, `score = 0.0`, feedback `"No answer provided."` — the
  model is never called, so an empty string can't accidentally score high.
- `score` is always within `[0, 1]`; `correct` is always exactly
  `verdict == "correct"`.

---

## Tests

The default suite is **fully offline and fast** — it uses a deterministic stub
embedder (`tests/stub_embedder.py`) so grading logic, thresholds, verdict
mapping, edge cases, and the HTTP contract are all verified without any model
download or network:

```bash
pytest                 # 23 tests, no network
```

To additionally exercise the **real model** against the labeled set
(`tests/labeled_set.py`) once your environment can download it:

```bash
RUN_REAL_MODEL=1 pytest tests/test_real_model.py -v
```

---

## Layout

```
semantic-grading-service/
├── app/
│   ├── main.py        # FastAPI app + /grade, /health
│   ├── grader.py      # scoring, thresholds, verdict, feedback
│   ├── embedder.py    # sentence-transformers backend (swappable)
│   └── schemas.py     # request/response models (camelCase wire contract)
├── tests/
│   ├── test_grading.py     # offline suite (stub embedder)
│   ├── test_real_model.py  # opt-in real-model check
│   ├── labeled_set.py      # labeled correct/partial/wrong cases
│   └── stub_embedder.py    # deterministic offline embedder
├── demo.py
├── requirements.txt
└── README.md
```

## Notes / scope

- Self-contained: builds nothing into the main backend, needs no DB, Firebase,
  or API base URL.
- The stretch "LLM-judge fallback behind a flag" is intentionally **not**
  included — the local-embedding path fully satisfies the core contract, and
  adding an LLM call would introduce an external API dependency the task says
  isn't required. The `correctThreshold` override hook leaves room to add it
  later without changing the contract.
