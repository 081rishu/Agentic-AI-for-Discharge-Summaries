"""
Retrieval tools — read-only access to ingested patient data.

Tools:
  get_chunks(patient, section)        → chunks for a clinical section
  search_pages(patient, keywords)     → keyword search across all pages
  get_page(patient, page_num)         → raw content of a specific page
"""

import logging
from typing import TYPE_CHECKING, List

from .base import ToolResult, ok, not_found, partial, pending, error

if TYPE_CHECKING:
    from src.ingestion.data_ingestion import PatientData

logger = logging.getLogger(__name__)

PENDING_MARKERS = ("awaited", "pending", "report due", "result pending", "to follow")


def get_chunks(patient: "PatientData", section: str) -> ToolResult:
    """
    Retrieve all chunks classified under a clinical section.

    Args:
        patient: Ingested patient data
        section: Section name (e.g. "medications_admission", "labs")

    Returns:
        ok       — chunks found
        not_found — section absent in documents
        partial  — chunks found but some have low confidence
        error    — patient data missing
    """
    if patient is None:
        return error("Patient data is None")

    chunks = [c for c in patient.chunks if c["section"] == section]

    if not chunks:
        logger.info("get_chunks: section=%s not_found", section)
        return not_found(f"No chunks found for section '{section}'")

    low_confidence = [c for c in chunks if c.get("confidence") == "MEDIUM"]

    if low_confidence:
        logger.info("get_chunks: section=%s partial (%d/%d low-confidence)", section, len(low_confidence), len(chunks))
        return partial(chunks, f"{len(low_confidence)}/{len(chunks)} chunks are low-confidence")

    logger.info("get_chunks: section=%s ok (%d chunks)", section, len(chunks))
    return ok(chunks)


def search_pages(patient: "PatientData", keywords: List[str]) -> ToolResult:
    """
    Search all pages for chunks containing any of the given keywords.

    Automatically detects PENDING markers in matching content.

    Args:
        patient: Ingested patient data
        keywords: List of search terms (case-insensitive)

    Returns:
        ok       — matches found
        not_found — no matches
        pending  — matches found but content contains pending markers
        error    — patient data missing
    """
    if patient is None:
        return error("Patient data is None")

    if not keywords:
        return error("No keywords provided")

    kws = [k.lower() for k in keywords]
    matches = [
        c for c in patient.chunks
        if any(kw in c["content"].lower() for kw in kws)
    ]

    if not matches:
        logger.info("search_pages: keywords=%s not_found", keywords)
        return not_found(f"No pages match keywords: {keywords}")

    combined = " ".join(c["content"].lower() for c in matches)
    if any(marker in combined for marker in PENDING_MARKERS):
        logger.info("search_pages: keywords=%s pending (%d matches)", keywords, len(matches))
        return pending(matches, f"Pending marker detected in {len(matches)} matching page(s)")

    logger.info("search_pages: keywords=%s ok (%d matches)", keywords, len(matches))
    return ok(matches)


def get_page(patient: "PatientData", page_num: int) -> ToolResult:
    """
    Retrieve raw extracted content for a specific page number.

    Args:
        patient: Ingested patient data
        page_num: 0-indexed page number

    Returns:
        ok        — page content returned
        not_found — page was not extracted (outside selective range)
        partial   — page extracted but empty or very short
        error     — patient data missing
    """
    if patient is None:
        return error("Patient data is None")

    content = patient.raw_pages.get(page_num)

    if content is None:
        logger.info("get_page: page=%d not_found", page_num)
        return not_found(f"Page {page_num} not in extracted set")

    meta = patient.page_meta.get(page_num, {})
    method = meta.get("method", "unknown")
    visual_elements = meta.get("visual_elements", [])

    page_data = {
        "page":            page_num,
        "content":         content,
        "method":          method,
        "visual_elements": visual_elements,
        "page_type":       meta.get("page_type", "unknown"),
    }

    if not content.strip():
        logger.info("get_page: page=%d empty (method=%s)", page_num, method)
        return partial(page_data, f"Page {page_num} empty — method={method}. Do not re-request Vision.")

    if len(content) < 50:
        logger.info("get_page: page=%d short content method=%s", page_num, method)
        return partial(page_data, f"Page {page_num} short ({len(content)} chars) — method={method}")

    logger.info("get_page: page=%d ok method=%s chars=%d", page_num, method, len(content))
    return ok(page_data)
