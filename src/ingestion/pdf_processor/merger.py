"""
Merger: combines Pass 1 (pdfplumber) and Pass 2 (Vision) results
into a single authoritative page map.

Per-page output:
  {
    "content":             str,         # best available text
    "method":              str,         # rich_text | vision | minimal_text | unreadable
    "visual_elements":     list,        # from Vision (empty if not processed)
    "page_type":           str,         # from Vision or inferred
    "extraction_confidence": str,       # high | medium | low
    "flags":               list[str],   # issues to surface to agent
  }

Precedence rule:
  Vision text  >  pdfplumber rich  >  pdfplumber minimal  >  empty → unreadable
"""

import logging
from typing import Dict, List

from .pass1_plumber import PageBucket
from .pass2_vision import VisionPageResult

logger = logging.getLogger(__name__)


def merge(
    bucket: PageBucket,
    vision_results: Dict[int, VisionPageResult],
    total_pages: int,
) -> Dict[int, Dict]:
    """
    Merge Pass 1 and Pass 2 results into a single page map.

    Args:
        bucket:        Pass 1 output
        vision_results: Pass 2 output (may be partial — only minimal+empty pages)
        total_pages:   Total pages in PDF

    Returns:
        Dict[page_num → page_data]
    """
    pages = {}

    for page_num in range(total_pages):
        vision = vision_results.get(page_num)
        plumber_rich = bucket.rich.get(page_num)
        plumber_minimal = bucket.minimal.get(page_num)
        flags = []

        if vision and not vision.refused and not vision.error and vision.text_content.strip():
            # Vision succeeded — use its text, augmented with any plumber text
            combined = vision.text_content
            if plumber_minimal and plumber_minimal not in combined:
                combined = plumber_minimal + "\n" + combined

            pages[page_num] = {
                "content":               combined,
                "method":                "vision",
                "visual_elements":       vision.visual_elements,
                "page_type":             vision.page_type,
                "extraction_confidence": vision.extraction_confidence,
                "full_page_path":        vision.full_page_path,
                "crop_paths":            vision.crop_paths,
                "flags":                 flags,
            }

            if vision.visual_elements:
                for el in vision.visual_elements:
                    if not el.get("extractable", True):
                        severity = el.get("clinical_relevance", "low")
                        flags.append(
                            f"[{severity}] Unextractable visual: {el.get('type')} — "
                            f"{el.get('description', '')[:100]}"
                        )

        elif plumber_rich:
            pages[page_num] = {
                "content":               plumber_rich,
                "method":                "rich_text",
                "visual_elements":       [],
                "page_type":             "unknown",
                "extraction_confidence": "high",
                "full_page_path":        None,
                "crop_paths":            [],
                "flags":                 flags,
            }

        elif plumber_minimal:
            pages[page_num] = {
                "content":               plumber_minimal,
                "method":                "minimal_text",
                "visual_elements":       [],
                "page_type":             "unknown",
                "extraction_confidence": "medium",
                "full_page_path":        None,
                "crop_paths":            [],
                "flags":                 ["Minimal text extracted — page may contain unread visual content"],
            }

        elif vision and vision.refused:
            pages[page_num] = {
                "content":               "",
                "method":                "vision_refused",
                "visual_elements":       [],
                "page_type":             "unknown",
                "extraction_confidence": "low",
                "full_page_path":        None,
                "crop_paths":            [],
                "flags":                 ["Vision content filter refused this page — manual review required"],
            }

        elif vision and vision.error:
            pages[page_num] = {
                "content":               "",
                "method":                "error",
                "visual_elements":       [],
                "page_type":             "unknown",
                "extraction_confidence": "low",
                "full_page_path":        None,
                "crop_paths":            [],
                "flags":                 [f"Extraction error: {vision.error} — manual review required"],
            }

        else:
            pages[page_num] = {
                "content":               "",
                "method":                "unreadable",
                "visual_elements":       [],
                "page_type":             "unknown",
                "extraction_confidence": "low",
                "full_page_path":        None,
                "crop_paths":            [],
                "flags":                 ["Page unreadable by both pdfplumber and Vision — manual review required"],
            }

    _log_summary(pages)
    return pages


def _log_summary(pages: Dict[int, Dict]) -> None:
    counts = {}
    for p in pages.values():
        m = p["method"]
        counts[m] = counts.get(m, 0) + 1

    flagged = sum(1 for p in pages.values() if p["flags"])
    logger.info(
        "Merge complete — %s | flagged pages: %d",
        " | ".join(f"{m}: {c}" for m, c in sorted(counts.items())),
        flagged,
    )
