"""
Run the pipeline over an annotated set and compute every Chapter 7 metric.

Annotation file (JSON):

{
  "name": "my-notes-v1",
  "pages": [
    {
      "id": "p01",
      "writer": "w1",                       # used for the val/test split
      "image": "images/p01.jpg",            # optional; omit for text-only pages
      "lines": [                            # reference transcription, in reading order
        {"text": "Earth revolves around the Sun.", "box": [x1, y1, x2, y2]}   # box optional
      ],
      "statements": [                       # optional, one per fact on the page
        {"text": "Earth revolves around the Sun.",
         "triples": [["Earth", "revolves around", "Sun"]],
         "correct": true}                   # false = the student wrote something wrong
      ]
    }
  ]
}

Image pages run detection + TrOCR (+ LLM correction); text-only pages feed
the reference lines straight into the post-OCR stages (OCR confidence 1.0),
which evaluates merging, extraction and fact checking in isolation.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Optional

from app import evaluation as ev
from app.reliability import ACCEPT_THRESHOLD, VERIFY_THRESHOLD, WEIGHTS

# A predicted sentence counts as a correct statement when it matches a gold
# statement this closely AND that statement is labelled correct.
MATCH_FOR_CORRECT = 0.9


def load_annotations(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    for page in data["pages"]:
        if page.get("image"):
            page["image_path"] = os.path.join(base, page["image"])
    return data


def evaluate_page(pipeline, page: dict) -> dict:
    gold_lines = [l["text"] for l in page.get("lines", [])]

    if page.get("image_path"):
        out = pipeline.process(page["image_path"])
        mode = "image"
    else:
        out = pipeline.analyse_text("\n".join(gold_lines))
        mode = "text"

    physical = out["physical_lines"]
    result = {"id": page.get("id"), "writer": page.get("writer"), "mode": mode}

    # ---- OCR -----------------------------------------------------------
    if mode == "image":
        ref = "\n".join(gold_lines)
        result["ocr"] = {
            "ref": ref,
            "raw": "\n".join(l["raw_text"] for l in physical),
            "corrected": "\n".join(l["text"] for l in physical),
        }
        gold_boxes = [l["box"] for l in page.get("lines", []) if l.get("box")]
        if gold_boxes:
            result["detection"] = ev.detection_prf([l["box"] for l in physical], gold_boxes)

    # ---- statements ----------------------------------------------------
    statements = page.get("statements", [])
    sentences = out["lines"]
    match = ev.align([s["text"] for s in sentences], [g["text"] for g in statements])

    result["pred_triples"] = [t for s in sentences for t in s["triples"]]
    result["gold_triples"] = [t for g in statements for t in g.get("triples", [])]

    rows = []
    for s, j in zip(sentences, match):
        gold = statements[j] if j is not None else None
        sim = ev.similarity(s["text"], gold["text"]) if gold else 0.0
        rows.append({
            "text": s["text"],
            "gold": gold["text"] if gold else None,
            "gold_correct": gold.get("correct", True) if gold else None,
            "label": bool(gold and sim >= MATCH_FOR_CORRECT and gold.get("correct", True)),
            "flagged": s["domain_verdict"] == "CONTRADICTED" or not s["kg_consistent"],
            "conflict": (not s["kg_consistent"]) or (not s["domain_consistent"]),
            "features": {
                "ocr": s["confidence"], "semantic": s["semantic_score"],
                "kg": s["kg_score"], "domain": s["domain_score"],
            },
            "score": s["reliability_score"],
            "action": s["action"],
            "writer": page.get("writer"),
        })
    result["statements"] = rows
    return result


def summarise(pages: list[dict], tune: bool = True, target_precision: float = 0.95) -> dict:
    summary: dict = {"pages": len(pages), "modes": sorted({p["mode"] for p in pages})}

    # ---- OCR -----------------------------------------------------------
    ocr_pages = [p for p in pages if "ocr" in p]
    if ocr_pages:
        refs = [p["ocr"]["ref"] for p in ocr_pages]
        summary["ocr"] = {
            "cer_raw": ev.cer(refs, [p["ocr"]["raw"] for p in ocr_pages]),
            "wer_raw": ev.wer(refs, [p["ocr"]["raw"] for p in ocr_pages]),
            "cer_corrected": ev.cer(refs, [p["ocr"]["corrected"] for p in ocr_pages]),
            "wer_corrected": ev.wer(refs, [p["ocr"]["corrected"] for p in ocr_pages]),
            "cer_raw_caseless": ev.cer(refs, [p["ocr"]["raw"] for p in ocr_pages], lower=True),
        }
    det = [p["detection"] for p in pages if "detection" in p]
    if det:
        tp, npred, ngold = (sum(d[k] for d in det) for k in ("tp", "pred", "gold"))
        summary["detection"] = ev.prf(tp, npred, ngold)

    # ---- extraction ----------------------------------------------------
    pred = [t for p in pages for t in p["pred_triples"]]
    gold = [t for p in pages for t in p["gold_triples"]]
    if gold:
        summary["extraction"] = ev.triple_prf(pred, gold)

    rows = [r for p in pages for r in p["statements"]]

    # ---- fact checking: detecting statements labelled incorrect ---------
    labelled = [r for r in rows if r["gold_correct"] is not None]
    if any(r["gold_correct"] is False for r in labelled):
        tp = sum(r["flagged"] and not r["gold_correct"] for r in labelled)
        summary["fact_check"] = ev.prf(
            tp, sum(r["flagged"] for r in labelled), sum(not r["gold_correct"] for r in labelled)
        )

    # ---- reliability ---------------------------------------------------
    if rows:
        labels = [r["label"] for r in rows]
        summary["reliability_default"] = {
            "weights": dict(WEIGHTS),
            "accept_threshold": ACCEPT_THRESHOLD,
            "verify_threshold": VERIFY_THRESHOLD,
            **ev.calibration([r["score"] for r in rows], labels),
            **ev.action_quality([r["action"] for r in rows], labels),
            "n": len(rows),
            "n_correct": sum(labels),
        }

    if tune and rows:
        val_pages, test_pages = ev.split_items(pages)
        val = [r for p in val_pages for r in p["statements"]]
        test = [r for p in test_pages for r in p["statements"]]
        try:
            tuned = ev.tune_reliability([r["features"] for r in val], [r["label"] for r in val],
                                        target_precision=target_precision)
        except ValueError as exc:
            summary["tuning"] = {"skipped": str(exc), "val": len(val), "test": len(test)}
        else:
            entry = {"val_statements": len(val), "test_statements": len(test), **tuned}
            if test:
                labels = [r["label"] for r in test]
                default_scores = [r["score"] for r in test]
                tuned_scores = ev.score_with(tuned["weights"], [r["features"] for r in test])
                tuned_actions = ev.actions_for(tuned_scores, [r["conflict"] for r in test],
                                               tuned["accept_threshold"], tuned["verify_threshold"])
                entry["test_default"] = {
                    **ev.calibration(default_scores, labels),
                    **ev.action_quality([r["action"] for r in test], labels),
                }
                entry["test_tuned"] = {
                    **ev.calibration(tuned_scores, labels),
                    **ev.action_quality(tuned_actions, labels),
                }
            summary["tuning"] = entry

    return summary


def _fmt(x, pct=True):
    if x is None:
        return "–"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def markdown_report(name: str, summary: dict, meta: dict) -> str:
    lines = [f"# NOTEORIOUS evaluation — {name}", ""]
    lines += [f"- Run: {meta['time']}", f"- LLM: {meta['llm'] or 'none (rule-based)'}",
              f"- Embedder: {meta['embedder']}", f"- Pages: {summary['pages']} ({', '.join(summary['modes'])} mode)", ""]

    if "ocr" in summary:
        o = summary["ocr"]
        lines += ["## Handwriting recognition", "", "| | CER | WER |", "|---|---|---|",
                  f"| TrOCR raw | {_fmt(o['cer_raw'])} | {_fmt(o['wer_raw'])} |",
                  f"| After LLM correction | {_fmt(o['cer_corrected'])} | {_fmt(o['wer_corrected'])} |", ""]
    if "detection" in summary:
        d = summary["detection"]
        lines += ["## Text-region detection (IoU ≥ 0.5)", "",
                  f"Precision {_fmt(d['precision'])} · Recall {_fmt(d['recall'])} · F1 {_fmt(d['f1'])}", ""]
    if "extraction" in summary:
        e = summary["extraction"]
        lines += ["## Knowledge-graph extraction", "", "| | Precision | Recall | F1 |", "|---|---|---|---|"]
        for k in ("entities", "triples"):
            lines.append(f"| {k.title()} | {_fmt(e[k]['precision'])} | {_fmt(e[k]['recall'])} | {_fmt(e[k]['f1'])} |")
        lines.append("")
    if "fact_check" in summary:
        f = summary["fact_check"]
        lines += ["## Detecting incorrect statements", "",
                  f"Precision {_fmt(f['precision'])} · Recall {_fmt(f['recall'])} · F1 {_fmt(f['f1'])} "
                  f"({f['gold']} incorrect statements)", ""]
    if "reliability_default" in summary:
        r = summary["reliability_default"]
        lines += ["## Reliability score (current heuristic weights)", "",
                  f"- Statements: {r['n']} ({r['n_correct']} correct)",
                  f"- AUROC {_fmt(r['auroc'], False)} · ECE {_fmt(r['ece'], False)} · Brier {_fmt(r['brier'], False)}",
                  f"- ACCEPT precision {_fmt(r['accept_precision'])} · error recall {_fmt(r['error_recall'])} "
                  f"· accept rate {_fmt(r['accept_rate'])}", ""]
    t = summary.get("tuning")
    if t:
        lines += ["## Tuned on validation split, evaluated on test split", ""]
        if "skipped" in t:
            lines += [f"Skipped: {t['skipped']}", ""]
        else:
            w = t["weights"]
            lines += [f"- Split: {t['val_statements']} validation / {t['test_statements']} test statements (by writer)",
                      "- Tuned weights: " + ", ".join(f"{k} {v:.2f}" for k, v in w.items()),
                      f"- ACCEPT ≥ {t['accept_threshold']:.2f}, VERIFY ≥ {t['verify_threshold']:.2f} "
                      f"(target ACCEPT precision {t['target_precision']:.0%})", ""]
            if "test_tuned" in t:
                lines += ["| Test split | AUROC | ECE | ACCEPT precision | Error recall | Accept rate |",
                          "|---|---|---|---|---|---|"]
                for label, key in (("Default weights", "test_default"), ("Tuned weights", "test_tuned")):
                    m = t[key]
                    lines.append(f"| {label} | {_fmt(m['auroc'], False)} | {_fmt(m['ece'], False)} | "
                                 f"{_fmt(m['accept_precision'])} | {_fmt(m['error_recall'])} | {_fmt(m['accept_rate'])} |")
                lines.append("")
    return "\n".join(lines)


def reliability_diagram(summary: dict, path: str) -> Optional[str]:
    r = summary.get("reliability_default")
    if not r or not r["bins"]:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="#999", label="perfect calibration")
    xs = [b["confidence"] for b in r["bins"]]
    ys = [b["accuracy"] for b in r["bins"]]
    ax.plot(xs, ys, "o-", color="#2a6f97", label="NOTEORIOUS")
    for b in r["bins"]:
        ax.annotate(str(b["n"]), (b["confidence"], b["accuracy"]), textcoords="offset points",
                    xytext=(4, -10), fontsize=8, color="#555")
    ax.set_xlabel("Reliability score")
    ax.set_ylabel("Fraction of statements correct")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left")
    ax.set_title("Reliability diagram")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run(annotations: str, pipeline, out_dir: str, tune: bool = True,
        meta: Optional[dict] = None, target_precision: float = 0.95) -> dict:
    data = load_annotations(annotations)
    pages = [evaluate_page(pipeline, p) for p in data["pages"]]
    summary = summarise(pages, tune=tune, target_precision=target_precision)

    meta = {"time": datetime.now().isoformat(timespec="seconds"),
            "llm": getattr(pipeline.llm, "name", None),
            "embedder": getattr(pipeline.embedder, "model_name", type(pipeline.embedder).__name__),
            **(meta or {})}

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"meta": meta, "summary": summary, "pages": pages}, f, indent=2, default=str)
    report = markdown_report(data.get("name", os.path.basename(annotations)), summary, meta)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(report)
    reliability_diagram(summary, os.path.join(out_dir, "reliability.png"))
    return {"summary": summary, "report": report, "out_dir": out_dir}
