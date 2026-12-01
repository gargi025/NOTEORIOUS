"""
Evaluation metrics (report Chapter 7).

    CER / WER                 edit distance at character / word level
    Detection P/R/F1          greedy IoU matching of predicted vs gold boxes
    Triple P/R/F1             exact match after normalisation
    Fact-check                detection of statements labelled incorrect
    Reliability calibration   ECE, Brier, AUROC, review-action quality,
                              weight/threshold tuning on a validation split
"""

from __future__ import annotations

import itertools
import re
from difflib import SequenceMatcher
from typing import Iterable, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Levenshtein distance (substitutions + deletions + insertions)."""
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        current = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            current[j] = min(
                previous[j] + 1,              # deletion
                current[j - 1] + 1,           # insertion
                previous[j - 1] + (r != h),   # substitution
            )
        previous = current
    return previous[-1]


def normalise_text(text: str, lower: bool = False) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    return text.lower() if lower else text


def error_rate(refs: Sequence[str], hyps: Sequence[str], unit: str = "char",
               lower: bool = False) -> float:
    """Corpus-level CER/WER: total edits / total reference length (Eq. 7.1, 7.2)."""
    edits = length = 0
    for ref, hyp in zip(refs, hyps):
        ref, hyp = normalise_text(ref, lower), normalise_text(hyp, lower)
        r = list(ref) if unit == "char" else ref.split()
        h = list(hyp) if unit == "char" else hyp.split()
        edits += edit_distance(r, h)
        length += len(r)
    return edits / length if length else 0.0


def cer(refs, hyps, lower=False):
    return error_rate(refs, hyps, "char", lower)


def wer(refs, hyps, lower=False):
    return error_rate(refs, hyps, "word", lower)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "pred": n_pred, "gold": n_gold}


def detection_prf(pred_boxes, gold_boxes, threshold: float = 0.5) -> dict:
    pairs = sorted(
        ((iou(p, g), i, j) for i, p in enumerate(pred_boxes) for j, g in enumerate(gold_boxes)),
        reverse=True,
    )
    used_p, used_g, tp = set(), set(), 0
    for score, i, j in pairs:
        if score < threshold:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        tp += 1
    return prf(tp, len(pred_boxes), len(gold_boxes))


# ---------------------------------------------------------------------------
# Knowledge-graph extraction
# ---------------------------------------------------------------------------


def norm_entity(text: str) -> str:
    text = re.sub(r"^(the|a|an)\s+", "", text.strip().lower())
    return re.sub(r"[^\w\s]", "", re.sub(r"\s+", " ", text)).strip()


def norm_triple(t) -> tuple:
    s, r, o = (t["subject"], t["relation"], t["object"]) if isinstance(t, dict) else t
    return (norm_entity(s), re.sub(r"\s+", " ", r.strip().lower()), norm_entity(o))


def triple_prf(pred: Iterable, gold: Iterable) -> dict:
    p = {norm_triple(t) for t in pred}
    g = {norm_triple(t) for t in gold}
    triples = prf(len(p & g), len(p), len(g))
    pe = {e for t in p for e in (t[0], t[2])}
    ge = {e for t in g for e in (t[0], t[2])}
    return {"triples": triples, "entities": prf(len(pe & ge), len(pe), len(ge))}


# ---------------------------------------------------------------------------
# Aligning predicted sentences with gold statements
# ---------------------------------------------------------------------------


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalise_text(a, True), normalise_text(b, True)).ratio()


def align(pred: Sequence[str], gold: Sequence[str], min_sim: float = 0.5) -> list[Optional[int]]:
    """For each predicted sentence, the index of its best gold match (or None)."""
    pairs = sorted(
        ((similarity(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)),
        reverse=True,
    )
    match: list[Optional[int]] = [None] * len(pred)
    used = set()
    for score, i, j in pairs:
        if score < min_sim:
            break
        if match[i] is None and j not in used:
            match[i] = j
            used.add(j)
    return match


# ---------------------------------------------------------------------------
# Reliability calibration
# ---------------------------------------------------------------------------


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """
    Probability a random correct statement outscores a random incorrect one
    (Mann-Whitney U with average ranks for ties).
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    avg_rank = upper - (counts - 1) / 2.0          # 1-based average rank per value
    ranks = avg_rank[inverse]
    u = ranks[y].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def calibration(scores: Sequence[float], labels: Sequence[bool], bins: int = 10) -> dict:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    if len(s) == 0:
        return {"ece": None, "brier": None, "auroc": None, "bins": []}

    edges = np.linspace(0, 1, bins + 1)
    table, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (s >= lo) & ((s < hi) if hi < 1 else (s <= hi))
        if not mask.any():
            continue
        conf, acc, n = float(s[mask].mean()), float(y[mask].mean()), int(mask.sum())
        ece += n / len(s) * abs(acc - conf)
        table.append({"lo": float(lo), "hi": float(hi), "confidence": conf, "accuracy": acc, "n": n})

    return {
        "ece": float(ece),
        "brier": float(np.mean((s - y) ** 2)),
        "auroc": auroc(s.tolist(), y.astype(bool).tolist()),
        "bins": table,
    }


def action_quality(actions: Sequence[str], labels: Sequence[bool]) -> dict:
    """
    ACCEPT precision : share of auto-accepted statements that are correct
    Error recall     : share of incorrect statements sent to review
    Accept rate      : share of statements the user never has to look at
    """
    accepted = [l for a, l in zip(actions, labels) if a == "ACCEPT"]
    wrong = [a for a, l in zip(actions, labels) if not l]
    return {
        "accept_precision": sum(accepted) / len(accepted) if accepted else None,
        "error_recall": sum(a != "ACCEPT" for a in wrong) / len(wrong) if wrong else None,
        "accept_rate": len(accepted) / len(actions) if actions else None,
        "counts": {a: sum(x == a for x in actions) for a in ("ACCEPT", "VERIFY", "ASK")},
    }


FEATURES = ("ocr", "semantic", "kg", "domain")


def score_with(weights: dict, features: Sequence[dict]) -> list[float]:
    return [sum(weights[k] * f[k] for k in FEATURES) for f in features]


def tune_reliability(
    features: Sequence[dict],
    labels: Sequence[bool],
    step: float = 0.05,
    target_precision: float = 0.95,
) -> dict:
    """
    Grid-search weights on the simplex to maximise AUROC, then pick the
    lowest ACCEPT threshold whose precision on this data reaches the target
    (more statements accepted at the same safety level). Use validation
    data only; report results on a held-out test split.
    """
    if len(set(labels)) < 2:
        raise ValueError("Need both correct and incorrect statements to tune.")

    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)
    best = None
    for w in itertools.product(grid, repeat=3):
        last = round(1 - sum(w), 4)
        if last < -1e-9:
            continue
        weights = dict(zip(FEATURES, (*map(float, w), max(0.0, last))))
        auc = auroc(score_with(weights, features), labels)
        if best is None or auc > best[0] + 1e-12:
            best = (auc, weights)

    auc, weights = best
    scores = score_with(weights, features)

    accept = None
    for t in sorted(set(round(s, 4) for s in scores)):
        chosen = [l for s, l in zip(scores, labels) if s >= t]
        if chosen and sum(chosen) / len(chosen) >= target_precision:
            accept = t
            break
    if accept is None:
        accept = 1.01  # never auto-accept: target not reachable

    wrong = sorted(s for s, l in zip(scores, labels) if not l)
    verify = min(accept, float(np.median(wrong))) if wrong else accept * 0.75

    return {"weights": weights, "auroc": auc, "accept_threshold": float(accept),
            "verify_threshold": float(verify), "target_precision": target_precision}


def actions_for(scores, conflicts, accept: float, verify: float) -> list[str]:
    out = []
    for s, conflict in zip(scores, conflicts):
        a = "ACCEPT" if s >= accept else "VERIFY" if s >= verify else "ASK"
        if conflict and a == "ACCEPT":
            a = "VERIFY"
        out.append(a)
    return out


def split_items(items: Sequence[dict], val_fraction: float = 0.5, key: str = "writer"):
    """
    Deterministic split by group (writer when present, else page) so the
    same handwriting never appears in both splits (report §5.4). Groups are
    ordered by a hash of their name and the first `val_fraction` of groups
    go to validation, which keeps the split balanced and reproducible.
    """
    import hashlib

    def group(item):
        return str(item.get(key) or item.get("id") or item.get("image") or "")

    groups = sorted({group(i) for i in items},
                    key=lambda g: hashlib.md5(g.encode()).hexdigest())
    n_val = max(1, round(len(groups) * val_fraction)) if len(groups) > 1 else 0
    val_groups = set(groups[:n_val])
    val = [i for i in items if group(i) in val_groups]
    test = [i for i in items if group(i) not in val_groups]
    return val, test
