"""
Mocked external tool: drug interaction checker.

In production this would call an external formulary/interaction API.
Here it uses a hardcoded rule table covering the combos relevant to this patient.

Tool:
  check_drug_interactions(drugs, conditions) → interaction alerts
"""

import logging
from typing import List

from ..base import ToolResult, ok, flagged, error

logger = logging.getLogger(__name__)

# (drug_keyword, condition_keyword, alert_message, severity)
_INTERACTION_RULES = [
    (
        "oflox", "tachycardia",
        "Ofloxacin (fluoroquinolone) + tachycardia: risk of QT prolongation. "
        "Caution in patients with HR >100 bpm or electrolyte disturbance.",
        "high",
    ),
    (
        "oflox", "dka",
        "Fluoroquinolones can dysregulate blood glucose; use with caution in DKA/T2DM.",
        "medium",
    ),
    (
        "tinidazole", "tachycardia",
        "Tinidazole: potential QT-prolonging effect; review in context of tachycardia.",
        "medium",
    ),
    (
        "metformin", "renal",
        "Metformin contraindicated if eGFR <30; verify renal function before discharge.",
        "high",
    ),
    (
        "lantus", "hypoglycemia",
        "Insulin Lantus at discharge: ensure patient/carer educated on hypoglycaemia signs.",
        "medium",
    ),
]


def check_drug_interactions(drugs: List[str], conditions: List[str]) -> ToolResult:
    """
    Check discharge medication list against known patient conditions for interactions.

    Args:
        drugs:      List of drug names (case-insensitive)
        conditions: List of active conditions / flags (case-insensitive)

    Returns:
        ok      — no interactions found
        flagged — one or more alerts raised
        error   — invalid input
    """
    if not drugs:
        return error("Drug list is empty")

    drugs_lower = [d.lower() for d in drugs]
    conditions_lower = [c.lower() for c in conditions]

    alerts = []
    for drug_kw, cond_kw, message, severity in _INTERACTION_RULES:
        drug_hit = any(drug_kw in d for d in drugs_lower)
        cond_hit = any(cond_kw in c for c in conditions_lower)
        if drug_hit and cond_hit:
            alerts.append({"drug_keyword": drug_kw, "condition": cond_kw, "alert": message, "severity": severity})
            logger.warning("DRUG INTERACTION [%s]: %s", severity.upper(), message)

    if not alerts:
        logger.info("check_drug_interactions: no interactions found for %s", drugs)
        return ok([], "No interactions found")

    logger.warning("check_drug_interactions: %d alert(s) for drugs=%s", len(alerts), drugs)
    return flagged(alerts, f"{len(alerts)} drug interaction alert(s) found")
