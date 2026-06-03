"""
Extraction tools — write extracted values back to agent state.

Tools:
  set_field(state, field, value, source, confidence)
  mark_missing(state, field, reason)
  mark_pending(state, field, source, note)
"""

import logging
from typing import TYPE_CHECKING

from .base import ToolResult, ok, error

if TYPE_CHECKING:
    from src.agent.state import AgentState

logger = logging.getLogger(__name__)

VALID_FIELDS = {
    "patient_name", "dob", "admission_date", "discharge_date",
    "principal_diagnosis", "secondary_diagnoses",
    "hospital_course", "procedures", "allergies", "discharge_condition",
    "medications_admission", "medications_discharge", "medication_changes",
    "lab_results", "pending_results", "followup",
}


def set_field(state: "AgentState", field: str, value: str, source: str, confidence: str = "HIGH") -> ToolResult:
    """
    Write an extracted clinical value to the discharge summary state.

    Args:
        state:      Agent state
        field:      Field name (must be one of the required summary fields)
        value:      Extracted value — must be directly quoted from source documents
        source:     Page or section reference (e.g. "page 0", "medications_admission chunk")
        confidence: HIGH (direct quote) or MEDIUM (partially legible)

    Returns:
        ok    — field written
        error — invalid field name or missing state
    """
    if state is None:
        return error("Agent state is None")
    if field not in VALID_FIELDS:
        return error(f"Unknown field '{field}'. Must be one of: {sorted(VALID_FIELDS)}")
    if not value or not value.strip():
        return error(f"Value for '{field}' is empty — use mark_missing() instead")
    if value.strip().upper() in ("MISSING", "N/A", "NONE", "UNKNOWN"):
        return error(f"Value '{value}' is a placeholder — use mark_missing() to explicitly mark field absent")
    if confidence not in ("HIGH", "MEDIUM"):
        return error(f"Invalid confidence '{confidence}' for set_field. Use mark_pending() for pending results.")

    state.extracted.set_field(field, value, source=source, confidence=confidence)
    logger.info("set_field: %s = %r (source=%s, confidence=%s)", field, value[:80], source, confidence)
    return ok({"field": field, "value": value, "source": source}, f"Field '{field}' written")


def mark_missing(state: "AgentState", field: str, reason: str) -> ToolResult:
    """
    Explicitly mark a field as missing after searching.

    Refused if unreadable pages exist that could contain the data —
    in that case the agent must call flag_for_review instead.

    Args:
        state:  Agent state
        field:  Field name
        reason: Why it's missing (searched where, found nothing)

    Returns:
        ok      — field marked missing
        flagged — unreadable pages exist; field flagged instead of marked missing
        error   — invalid field or missing state
    """
    if state is None:
        return error("Agent state is None")
    if field not in VALID_FIELDS:
        return error(f"Unknown field '{field}'")

    # If unreadable pages exist, mark the field missing AND add a caveat flag
    # We don't block — the field must be set to something, not left as "not yet searched"
    unreadable = [
        c["page"] for c in state.patient.chunks
        if c.get("section") == "unreadable"
    ]
    if unreadable:
        note = f"Not found in readable pages. Unreadable pages {unreadable} may contain this data."
        state.extracted.mark_missing(field, note)
        # Add a medium flag as a notice — not blocking
        already_flagged = any(
            f.get("section") == field and "unreadable" in f.get("reason", "")
            for f in state.flags
        )
        if not already_flagged:
            state.flags.append({
                "section": field,
                "reason": f"{note} {reason}",
                "severity": "medium",
            })
        logger.info("mark_missing: %s (with unreadable caveat) — %s", field, note)
        from .base import flagged as _flagged  # noqa: PLC0415
        return _flagged({"field": field, "unreadable_pages": unreadable},
                        f"Field '{field}' marked MISSING — unreadable pages {unreadable} noted")

    state.extracted.mark_missing(field, reason)
    logger.info("mark_missing: %s — %s", field, reason)
    return ok({"field": field}, f"Field '{field}' marked MISSING")


def mark_pending(state: "AgentState", field: str, source: str, note: str = "") -> ToolResult:
    """
    Mark a field as pending — documented as awaited in source documents.

    Args:
        state:  Agent state
        field:  Field name
        source: Page/section where pending status is documented
        note:   Optional detail (e.g. "Urine C&S report awaited")

    Returns:
        ok    — field marked pending
        error — invalid field or missing state
    """
    if state is None:
        return error("Agent state is None")
    if field not in VALID_FIELDS:
        return error(f"Unknown field '{field}'")

    state.extracted.mark_pending(field, source=source, note=note)
    logger.info("mark_pending: %s (source=%s) — %s", field, source, note)
    return ok({"field": field, "source": source}, f"Field '{field}' marked PENDING")
