"""
Heuristic reliability score and review action.

    R = 0.45*C_ocr + 0.25*C_sem + 0.15*C_kg + 0.15*C_domain

C_kg and C_domain are now graded (0, 0.5/0.75, 1) instead of binary so an
unknown-but-plausible statement is not penalised like a contradiction.

Action policy:
    * any detected conflict (KG or domain) caps the action at VERIFY,
      it can never be ACCEPTed automatically, and a low score still ASKs;
    * otherwise R >= 0.80 ACCEPT, R >= 0.60 VERIFY, else ASK.

Weights and thresholds are uncalibrated prototype values.
"""

from typing import Optional

WEIGHTS = {"ocr": 0.45, "semantic": 0.25, "kg": 0.15, "domain": 0.15}
ACCEPT_THRESHOLD = 0.80
VERIFY_THRESHOLD = 0.60


def calculate_reliability(
    ocr_confidence: float,
    semantic_score: float,
    kg_consistent: bool,
    domain_consistent: bool,
    kg_score: Optional[float] = None,
    domain_score: Optional[float] = None,
    weights: Optional[dict] = None,
):
    w = weights or WEIGHTS

    if kg_score is None:
        kg_score = 1.0 if kg_consistent else 0.0
    if domain_score is None:
        domain_score = 1.0 if domain_consistent else 0.0

    score = (
        w["ocr"] * ocr_confidence
        + w["semantic"] * semantic_score
        + w["kg"] * kg_score
        + w["domain"] * domain_score
    )
    score = max(0.0, min(1.0, score))

    if score >= ACCEPT_THRESHOLD:
        action = "ACCEPT"
    elif score >= VERIFY_THRESHOLD:
        action = "VERIFY"
    else:
        action = "ASK"

    has_conflict = not kg_consistent or not domain_consistent
    if has_conflict and action == "ACCEPT":
        action = "VERIFY"

    return {
        "score": score,
        "action": action,
        "ocr_confidence": ocr_confidence,
        "semantic_score": semantic_score,
        "kg_score": kg_score,
        "domain_score": domain_score,
        "kg_consistent": kg_consistent,
        "domain_consistent": domain_consistent,
    }
