"""
Fill the library with three example notes so Study / Ask / Review can be
demonstrated without uploading anything first. The notes go through the
real post-OCR pipeline (typed-text path), so reliability scores, review
statuses and the knowledge graph are genuine outputs.

    python scripts/seed_demo.py               # uses MiniLM + Ollama if running
    python scripts/seed_demo.py --no-llm      # rule-based only
    python scripts/seed_demo.py --reset       # wipe the library first
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEMO_NOTES = {
    "Solar System": """Solar System
- Sun is a star
- Earth is the third planet from the Sun
- Earth revolves around the Sun
- Moon orbits the Earth
- Mars is the fourth planet from the Sun
- Jupiter is the fifth planet from the Sun
- Mars is the third planet from the Sun""",
    "Cell Biology": """Cell Biology
Cells contain DNA
Nucleus is part of the cell
Mitochondria produce energy
Ribosomes make proteins
Photosynthesis
Plants make food using
sunlight and water
Chlorophyll is green
Photosynthesis produces oxygen""",
    "Physics Basics": """Laws of Motion
F = ma
Inertia - resistance to change in motion
Light travels faster than sound
Sound travels faster than light""",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--embedder", choices=["minilm", "lexical"], default="minilm")
    args = ap.parse_args()

    from app.config import settings
    from app.pipeline import HandwritingPipeline
    from app.semantic_consistency import LexicalEmbedder, get_embedder
    from app.store import NoteStore

    if args.reset and os.path.exists(settings.db_path):
        os.remove(settings.db_path)

    llm = None
    if not args.no_llm:
        from app.llm import get_llm
        llm = get_llm()
        print(f"LLM: {llm.name if llm else 'not available, using rules'}")

    class _NoVision:
        def detect(self, *_):
            return []

        def recognize(self, *_):
            raise RuntimeError

    embedder = LexicalEmbedder() if args.embedder == "lexical" else get_embedder()
    pipeline = HandwritingPipeline(detector=_NoVision(), recognizer=_NoVision(),
                                   embedder=embedder, llm=llm)
    store = NoteStore(settings.db_path, embedder)

    for title, text in DEMO_NOTES.items():
        out = pipeline.analyse_text(text)
        sentences = []
        for line in out["lines"]:
            # Simulates a student who has already reviewed the note:
            # contradicted facts are rejected; internal conflicts and ASK
            # lines stay pending for a live review during the demo;
            # everything else is accepted.
            status = ("rejected" if line["domain_verdict"] == "CONTRADICTED"
                      else "pending" if line["action"] == "ASK" or not line["kg_consistent"]
                      else "accepted")
            sentences.append({**line, "status": status})
        note_id = store.add_note(f"{title} (demo)", sentences, llm=out["llm"])
        counts = {s: sum(x["status"] == s for x in sentences) for s in ("accepted", "pending", "rejected")}
        print(f"#{note_id} {title}: {counts}")

    print(f"Library: {settings.db_path}")


if __name__ == "__main__":
    main()
