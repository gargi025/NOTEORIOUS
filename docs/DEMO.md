# Demo script

## Day before

1. `python scripts/check_setup.py path/to/your_page.jpg`: every line should be OK.
   With Groq: `export NOTEORIOUS_LLM_PROVIDER=groq GROQ_API_KEY=...` first.
   Free tiers allow ~30 requests/min, so process demo pages once beforehand
   and keep the result open, rather than waiting during the talk.
2. `python scripts/seed_demo.py --reset`: fills the library with three demo notes.
3. Photograph 2–3 pages of real notes with good light, flat paper and dark ink.
   Include one deliberate mistake (e.g. "Earth revolves around the Moon").
4. Optional: annotate those pages (format in `app/eval_runner.py`) and run
   `python scripts/evaluate.py your_set/annotations.json` for real numbers to show.

## Live flow (~8 minutes)

| Step | Tab | Show |
|---|---|---|
| 1 | Process | Upload 2 pages → per-statement OCR confidence, context fit, graph consistency, fact check, reliability, ACCEPT/VERIFY/ASK |
| 2 | Process | Point out an LLM correction ("corrected from …") and the source-handwriting crop |
| 3 | Process | The deliberate mistake: CONTRADICTED + suggested correction → reject it; edit one ASK line; save |
| 4 | Graph | The note's knowledge graph; orange nodes come from statements that need review |
| 5 | Study | Summary with `[n]` citations → Sources; flashcards → "Add to review deck"; adaptive quiz, submit |
| 6 | Review | Grade a card Good → "next review in N days"; progress metrics |
| 7 | Ask | "What does Earth revolve around?" → cited answer; ask something not in the notes → "I couldn't find this" |
| 8 | Library | Review statuses, Markdown export |

## Fallback if something breaks live

- LLM down / rate-limited / no internet → the app keeps working with rule-based stages (the sidebar says so).
- OCR too slow or wrong → Process → "Typed text" runs the same pipeline from typed lines.
- Have `eval/results/<run>/report.md` and `reliability.png` open as backup slides.
