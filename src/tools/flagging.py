"""
Flagging tools — surface issues for clinician review.

Tools:
  flag_for_review(state, section, reason, severity)
  resolve_conflict(state, section, source_a, source_b)
"""

import logging
from typing import TYPE_CHECKING

from .base import ToolResult, flagged, error

if TYPE_CHECKING:
    from src.agent.state import AgentState

logger = logging.getLogger(__name__)

VALID_SEVERITIES = ("low", "medium", "high", "critical")


def flag_for_review(
    state: "AgentState",
    section: str,
    reason: str,
    severity: str = "medium",
) -> ToolResult:
    """
    Raise a flag on a section for clinician review.

    Never resolves or suppresses the issue — only surfaces it.

    Args:
        state:    Agent state (flags are appended here)
        section:  Discharge summary section this flag belongs to
        reason:   Human-readable description of the issue
        severity: one of low / medium / high / critical

    Returns:
        flagged — always (flag was recorded)
        error   — invalid severity or missing state
    """
    if state is None:
        return error("Agent state is None")

    if severity not in VALID_SEVERITIES:
        return error(f"Invalid severity '{severity}'. Must be one of {VALID_SEVERITIES}")

    flag = {
        "section": section,
        "reason": reason,
        "severity": severity,
    }
    state.flags.append(flag)

    logger.warning("FLAG [%s] %s — %s", severity.upper(), section, reason)

    return flagged(flag, f"[{severity.upper()}] {section}: {reason}")


def resolve_conflict(
    state: "AgentState",
    section: str,
    source_a: str,
    source_b: str,
) -> ToolResult:
    """
    Document a conflict between two sources. Never picks a side.

    Appends a critical flag and returns both sources for the clinician.

    Args:
        state:    Agent state
        section:  Section where the conflict was found
        source_a: First account (include page reference)
        source_b: Second account (include page reference)

    Returns:
        flagged — conflict recorded
        error   — missing state
    """
    if state is None:
        return error("Agent state is None")

    conflict_data = {
        "section": section,
        "source_a": source_a,
        "source_b": source_b,
    }

    flag = {
        "section": section,
        "reason": f"CONFLICT: '{source_a}' vs '{source_b}'",
        "severity": "critical",
        "conflict": conflict_data,
    }
    state.flags.append(flag)

    logger.warning("CONFLICT [CRITICAL] %s — '%s' vs '%s'", section, source_a, source_b)

    return flagged(conflict_data, f"[CONFLICT] {section}: two sources disagree — flagged for clinician")
