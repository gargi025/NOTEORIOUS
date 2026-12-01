# NOTEORIOUS

Turn photos of handwritten notes into **reviewed knowledge**, then study from it.

```
pages (photos / PDF)
  └─► PaddleOCR text regions ─► TrOCR recognition (+ token confidence)
        └─► LLM OCR correction (raw text kept, large rewrites rejected)
              └─► layout-aware sentences: bullets, headings → sections, wrapped lines
                    └─► triples (LLM, regex fallback) ─► knowledge graph
                          └─► per statement: context similarity · leave-one-out graph check · fact check
                                └─► reliability score ─► ACCEPT / VERIFY / ASK ─► student review
                                      └─► note library (SQLite + embeddings)
                                            ├─► summary · flashcards · adaptive quiz   (cited to source lines)
                                            ├─► spaced-repetition review (SM-2) + progress
                                            └─► Q&A over your notes with [n] citations
```

The LLM can be a local Ollama model or a cloud API with an OpenAI-compatible
endpoint (Groq, Gemini, OpenRouter, OpenAI); provider, key and model can
also be chosen in the app's sidebar. Every LLM stage has a rule-based
fallback, so the app works (with lower quality) without any LLM.

## Features

| Area | What it does |
|---|---|
| Input | PNG/JPEG/PDF, several files or pages per note; optional ruling removal + contrast preprocessing |
| Recognition | PaddleOCR detection, TrOCR (`microsoft/trocr-base-handwritten`) with a per-token confidence proxy; CUDA → MPS → CPU |
| OCR correction | Local LLM fixes obvious misreads using neighbouring lines; corrections changing >35 % of a line are rejected; raw text always shown |
| Layout | Bullets, numbered lists, headings (become sections), unpunctuated lines, wrapped lines, several sentences per line; every statement keeps its source lines and page |
| Knowledge graph | LLM triple extraction with a grounding check; regex fallback covers *is / has / orbits / Nth … from / part of / contains / produces / X: Y / X = Y* and more |
| Consistency | Leave-one-out graph check (a statement can't support itself); conflicts only for single-valued relations and positions; LLM fact check for any subject (Solar-System rules as fallback) |
| Reliability | `R = 0.45·OCR + 0.25·semantic + 0.15·graph + 0.15·fact` → ACCEPT ≥ 0.80, VERIFY ≥ 0.60, else ASK; any conflict caps at VERIFY. Weights/thresholds can be tuned with the evaluation harness |
| Review | Edit / accept / reject each statement, view its handwriting crop, save to the library |
| Study | Summary, flashcards and multiple-choice quiz built **only from accepted statements**, every item linked to its source; LLM output is validated, rule-based fallback |
| Adaptive revision | Flashcards scheduled with SM-2; quiz answers logged per statement; adaptive quizzes sample statements by weakness; progress dashboard |
| Q&A | Retrieval over accepted statements, answers cite `[n]`; invented citations are removed, uncited answers flagged, "not in your notes" when nothing relevant is found |
| Export | Note → Markdown, flashcards → Anki (TSV), summary/quiz → Markdown |
| Evaluation | CER/WER (raw vs LLM-corrected), detection P/R/F1 @ IoU 0.5, entity/triple P/R/F1, incorrect-statement detection, AUROC/ECE/Brier, reliability diagram, weight & threshold tuning on a writer-level validation split |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11–3.13
pip install -r requirements.txt

# LLM: EITHER a free cloud API (no disk space needed) ...
export NOTEORIOUS_LLM_PROVIDER=groq
export GROQ_API_KEY=gsk_...            # free key: https://console.groq.com/keys
# ... OR a local model (~5 GB disk, nothing leaves your machine)
#   install Ollama from https://ollama.com, then: ollama pull llama3.1:8b

# Check every component on this machine (optionally on one of your pages)
python scripts/check_setup.py path/to/page.jpg
```

The first run downloads TrOCR, the PaddleOCR detector and MiniLM.

## Run

```bash
python run.py                         # or: streamlit run app/ui.py
python scripts/seed_demo.py           # optional: three demo notes for Study/Review/Ask
```

Tabs: **Process** (upload & review) · **Graph** · **Study** · **Review**
(spaced repetition) · **Ask** · **Library**.

## Evaluate

```bash
python scripts/evaluate.py eval/sample/annotations.json            # format demo
python scripts/evaluate.py your_set/annotations.json               # real results
```

Outputs `report.md`, `results.json` and `reliability.png` in
`eval/results/<timestamp>/`. The annotation format is documented at the top
of `app/eval_runner.py`. `eval/sample/` is a tiny **text-only, illustrative**
set (no handwriting images); real numbers need annotated photos of notes,
ideally from several writers so the validation/test split is by writer.

## Configuration

Environment variables (`app/config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `NOTEORIOUS_USE_LLM` | `true` | Master switch for LLM stages |
| `NOTEORIOUS_LLM_PROVIDER` | `ollama` | `ollama`, `groq`, `gemini`, `openrouter`, `openai` or `custom` |
| `GROQ_API_KEY` / `GEMINI_API_KEY` / `OPENROUTER_API_KEY` / `OPENAI_API_KEY` | – | Key for the chosen cloud provider (or use `NOTEORIOUS_LLM_API_KEY`) |
| `NOTEORIOUS_LLM_MODEL` | provider default | e.g. `llama3.1:8b` (Ollama), `llama-3.3-70b-versatile` (Groq) |
| `NOTEORIOUS_LLM_BASE_URL` | – | Endpoint for `custom` providers |
| `NOTEORIOUS_LLM_RPM` | provider default | Client-side requests/minute cap (free tiers ~30) |
| `NOTEORIOUS_OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `NOTEORIOUS_LLM_CORRECTION` / `_EXTRACTION` / `_FACT_CHECK` | `true` | Toggle each LLM stage |
| `NOTEORIOUS_MAX_CORRECTION` | `0.35` | Max fraction of characters an OCR correction may change |
| `NOTEORIOUS_PREPROCESS` | `false` | Ruling removal + contrast before detection |
| `NOTEORIOUS_DB` | `data/noteorious.db` | Library location |

## Tests

```bash
pytest          # ~100 tests, a few seconds, no model downloads
```

Fakes replace PaddleOCR, TrOCR, MiniLM and the LLM; the Streamlit app is
exercised end-to-end with Streamlit's AppTest. Scripts that use the real
models are in `scripts/` (`check_setup.py`, `manual/run_*.py`).

## Project layout

| Module | Role |
|---|---|
| `app/ui.py` | Streamlit app |
| `app/pipeline.py` | Orchestrates all stages; every component injectable |
| `app/documents.py`, `app/preprocessing.py` | Image/PDF pages, page preprocessing |
| `app/line_detector.py`, `app/ocr.py` | PaddleOCR detection, TrOCR recognition |
| `app/correction.py` | LLM OCR post-correction with a hallucination guard |
| `app/text_merger.py` | Lines → statements with sections and provenance |
| `app/extraction.py`, `app/knowledge.py` | Triples and graph |
| `app/kg_consistency.py`, `app/domain_consistency.py` | Graph conflicts, fact checking |
| `app/semantic_consistency.py`, `app/reliability.py` | Context similarity, reliability score |
| `app/store.py` | SQLite library, cards, reviews, quiz history |
| `app/rag.py`, `app/study.py`, `app/quiz.py`, `app/srs.py` | Q&A, summary/flashcards, quiz, spaced repetition |
| `app/export.py` | Markdown / Anki export |
| `app/evaluation.py`, `app/eval_runner.py` | Metrics and evaluation runs |
| `app/llm.py`, `app/config.py` | Ollama client, settings |

## Limitations

- Default reliability weights are heuristics until you tune them on annotated data with `scripts/evaluate.py`.
- LLM fact checking reflects the model's knowledge; it is a review aid, not ground truth.
- With a cloud provider, note text is sent to that provider; free tiers are rate-limited, so a long page takes longer (requests are spaced out and retried automatically).
- Diagrams, equations and tables are not interpreted; layout handling is rule-based.
- One local user; no accounts or sync.
