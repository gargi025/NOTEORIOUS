# NOTEORIOUS

Turn photos of handwritten notes into reviewed knowledge, then study from it.

```
photo ─► PaddleOCR regions ─► TrOCR text ─► LLM OCR correction ─► sentences
      ─► LLM triples ─► knowledge graph ─► semantic + graph + fact checks
      ─► reliability score (ACCEPT / VERIFY / ASK) ─► your review
      ─► note library ─► summary · flashcards · quiz · Q&A with citations
```

Everything that uses the LLM has a rule-based fallback, so the app still
works (with reduced quality) when Ollama is not running.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11–3.13
pip install -r requirements.txt

# Local LLM (optional but recommended)
# Install Ollama from https://ollama.com, then:
ollama pull llama3.1:8b
ollama serve            # if it is not already running
```

First run downloads TrOCR, PaddleOCR and the MiniLM embedding model.

## Run

```bash
python run.py           # or: streamlit run app/ui.py
```

* **Process**: upload a page (or paste typed text), check each sentence's
  scores, edit/accept/reject, then save it to the library.
* **Graph**: knowledge graph of the current page or a saved note.
* **Study**: summary, flashcards and a graded quiz built **only from
  accepted sentences**, each item linked to the sentence it came from.
* **Ask**: questions answered from your notes with `[n]` citations;
  answers without a valid citation are flagged.
* **Library**: saved notes; change any sentence's review status.

## Configuration

Environment variables (see `app/config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `NOTEORIOUS_USE_LLM` | `true` | Master switch for all LLM stages |
| `NOTEORIOUS_LLM_MODEL` | `llama3.1:8b` | Any model you have pulled in Ollama |
| `NOTEORIOUS_OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `NOTEORIOUS_LLM_CORRECTION` / `_EXTRACTION` / `_FACT_CHECK` | `true` | Toggle each LLM stage |
| `NOTEORIOUS_MAX_CORRECTION` | `0.35` | Reject OCR corrections that change more than this fraction of characters |
| `NOTEORIOUS_PREPROCESS` | `false` | Ruling removal + contrast before detection |
| `NOTEORIOUS_DB` | `data/noteorious.db` | SQLite library |

## Tests

```bash
pytest
```

The suite uses lightweight fakes for PaddleOCR, TrOCR, the embedding model
and the LLM, so it runs in seconds without downloading anything. Scripts that
exercise the real models are in `scripts/manual/` (e.g.
`python scripts/manual/run_pipeline.py path/to/page.jpg`).

## Project layout

| Module | Role |
|---|---|
| `app/pipeline.py` | Orchestrates all stages; components are injectable |
| `app/line_detector.py`, `app/ocr.py` | PaddleOCR detection, TrOCR recognition + confidence |
| `app/correction.py` | LLM OCR post-correction with a hallucination guard |
| `app/text_merger.py` | Physical lines → sentences, with source-line provenance |
| `app/extraction.py` | Triple extraction (LLM, regex fallback) |
| `app/knowledge.py`, `app/kg_consistency.py` | Graph + leave-one-out conflict check |
| `app/domain_consistency.py` | LLM fact check (Solar System rules as fallback) |
| `app/semantic_consistency.py` | MiniLM embeddings, context similarity |
| `app/reliability.py` | Weighted score and review action |
| `app/store.py` | SQLite note library with embeddings |
| `app/rag.py` | Retrieval + cited answers |
| `app/study.py`, `app/quiz.py` | Summaries, flashcards, quizzes |
| `app/llm.py`, `app/config.py` | Ollama client, settings |

## Limitations

The reliability weights and thresholds are still uncalibrated heuristics,
LLM fact-checking reflects the model's knowledge (not a source of truth),
and no CER/WER benchmark has been run yet. See the project report, Ch. 7–8.
