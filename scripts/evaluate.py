"""
Evaluate NOTEORIOUS on an annotated set (see app/eval_runner.py for the format).

Examples (from the repo root):
    python scripts/evaluate.py eval/sample/annotations.json
    python scripts/evaluate.py my_notes/annotations.json --no-llm
    python scripts/evaluate.py eval/sample/annotations.json --embedder lexical --no-llm   # no downloads

Writes results.json, report.md and reliability.png to eval/results/<timestamp>/.
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import eval_runner  # noqa: E402
from app.eval_runner import load_annotations  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotations")
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--no-llm", action="store_true", help="rule-based stages only")
    ap.add_argument("--model", default=None, help="Ollama model name")
    ap.add_argument("--embedder", choices=["minilm", "lexical"], default="minilm")
    ap.add_argument("--preprocess", action="store_true")
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--target-precision", type=float, default=0.95)
    args = ap.parse_args()

    from app.pipeline import HandwritingPipeline
    from app.semantic_consistency import LexicalEmbedder, get_embedder

    needs_vision = any(p.get("image") for p in load_annotations(args.annotations)["pages"])

    llm = None
    if not args.no_llm:
        from app.llm import get_llm
        llm = get_llm(args.model)
        if llm is None:
            print("Ollama/model not available: continuing with rule-based stages.")

    class _NoVision:
        def detect(self, *_):
            return []

        def recognize(self, *_):
            raise RuntimeError("no OCR loaded")

    if needs_vision:
        from app.line_detector import TextLineDetector
        from app.ocr import get_recognizer
        detector, recognizer = TextLineDetector(), get_recognizer()
    else:
        detector = recognizer = _NoVision()

    pipeline = HandwritingPipeline(
        detector=detector, recognizer=recognizer,
        embedder=LexicalEmbedder() if args.embedder == "lexical" else get_embedder(),
        llm=llm, preprocess=args.preprocess,
    )

    out = args.out or os.path.join("eval", "results", datetime.now().strftime("%Y%m%d-%H%M%S"))
    result = eval_runner.run(args.annotations, pipeline, out, tune=not args.no_tune,
                             target_precision=args.target_precision)
    print(result["report"])
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
