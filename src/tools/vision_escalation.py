"""
Vision escalation tool — agent-triggered Vision processing.

Allows the agent to request Vision on specific pages that were
only pdfplumber-extracted (rich_text or minimal_text).

Tool:
  request_vision(patient, state, page_nums) → updated page content

Blocked on:
  - Pages already processed by Vision (no re-processing)
  - Pages that previously refused Vision (content filter)
  - Invalid page numbers
"""

import logging
from typing import TYPE_CHECKING, List

from .base import ToolResult, ok, partial, error, flagged

if TYPE_CHECKING:
    from src.ingestion.data_ingestion import PatientData
    from src.agent.state import AgentState

logger = logging.getLogger(__name__)

# Methods that are eligible for Vision escalation
ESCALATABLE_METHODS = {"rich_text", "minimal_text", "unknown"}

# Methods that should never be re-sent
BLOCKED_METHODS = {"vision", "vision_refused"}


def request_vision(
    patient: "PatientData",
    state: "AgentState",
    page_nums: List[int],
) -> ToolResult:
    """
    Request Vision processing for one or more pages.

    Pages already processed by Vision are returned from cache immediately.
    Pages that previously refused are blocked and flagged.
    pdfplumber-only pages are sent to Vision and state is updated in place.

    Args:
        patient:   PatientData with raw_pages and page_meta
        state:     AgentState (for logging trace)
        page_nums: List of page numbers to process (0-indexed)

    Returns:
        ok      — all pages processed, results in data
        partial — some pages processed, some blocked or failed
        flagged — pages were Vision-refused (content filter)
        error   — invalid input
    """
    if not page_nums:
        return error("page_nums is empty")

    if patient is None:
        return error("Patient data is None")

    # Deduplicate and validate
    requested = sorted(set(page_nums))
    invalid = [p for p in requested if p not in patient.raw_pages]
    if invalid:
        return error(f"Page(s) {invalid} not in extracted set — check available pages")

    results = []
    blocked = []
    failed = []

    # Lazy import to avoid circular dependency at module load time
    import os
    from src.ingestion.pdf_processor.pass2_vision import Pass2Vision
    from src.ingestion.pdf_processor.cache import PageCache
    cache = PageCache("output/cache")
    vision = Pass2Vision(cache=cache, api_key=os.getenv("OPENAI_API_KEY"))

    for page_num in requested:
        meta = patient.page_meta.get(page_num, {})
        method = meta.get("method", "unknown")

        # Already Vision-processed — return existing content
        if method in BLOCKED_METHODS:
            if method == "vision_refused":
                logger.warning("request_vision: page %d previously refused — blocked", page_num)
                blocked.append({"page": page_num, "reason": "previously refused by Vision content filter"})
            else:
                logger.info("request_vision: page %d already Vision-processed — returning cached", page_num)
                results.append({
                    "page":             page_num,
                    "content":          patient.raw_pages[page_num],
                    "visual_elements":  meta.get("visual_elements", []),
                    "page_type":        meta.get("page_type", "unknown"),
                    "extraction_confidence": meta.get("extraction_confidence", "medium"),
                    "from_cache":       True,
                })
            continue

        # Send to Vision
        logger.info("request_vision: escalating page %d (was %s) to Vision", page_num, method)
        vision_result = vision.process_page(patient.pdf_path, page_num)

        if vision_result.refused:
            logger.warning("request_vision: page %d refused by Vision", page_num)
            # Update meta so agent doesn't retry
            patient.page_meta[page_num]["method"] = "vision_refused"
            blocked.append({"page": page_num, "reason": "Vision content filter refused"})
            state.flags.append({
                "section": "unknown",
                "reason": f"Page {page_num} refused by Vision content filter — manual review required",
                "severity": "medium",
            })
            continue

        if vision_result.error:
            logger.error("request_vision: page %d failed — %s", page_num, vision_result.error)
            failed.append({"page": page_num, "reason": vision_result.error})
            continue

        # Update patient data in place
        content = vision_result.text_content
        patient.raw_pages[page_num] = content
        patient.page_meta[page_num] = {
            "method":                "vision",
            "visual_elements":       vision_result.visual_elements,
            "page_type":             vision_result.page_type,
            "extraction_confidence": vision_result.extraction_confidence,
            "section":               meta.get("section", "unknown"),
        }

        # Update the corresponding chunk
        for chunk in patient.chunks:
            if chunk["page"] == page_num:
                chunk["content"]          = content
                chunk["length"]           = len(content)
                chunk["method"]           = "vision"
                chunk["visual_elements"]  = vision_result.visual_elements
                chunk["page_type"]        = vision_result.page_type
                chunk["confidence"]       = vision_result.extraction_confidence.upper()
                break

        results.append({
            "page":                  page_num,
            "content":               content,
            "visual_elements":       vision_result.visual_elements,
            "page_type":             vision_result.page_type,
            "extraction_confidence": vision_result.extraction_confidence,
            "from_cache":            vision_result.from_cache,
        })

        logger.info(
            "request_vision: page %d done — %d chars, %d visual elements",
            page_num, len(content), len(vision_result.visual_elements),
        )

    # Determine result code
    data = {"processed": results, "blocked": blocked, "failed": failed}

    if blocked and not results:
        return flagged(data, f"{len(blocked)} page(s) blocked by Vision content filter")

    if failed and not results:
        return error(f"{len(failed)} page(s) failed Vision processing")

    if blocked or failed:
        return partial(
            data,
            f"{len(results)} processed, {len(blocked)} blocked, {len(failed)} failed"
        )

    return ok(data, f"{len(results)} page(s) processed by Vision")
