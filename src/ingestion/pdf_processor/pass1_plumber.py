"""
Pass 1: pdfplumber full scan on ALL pages.

Buckets each page into:
  rich     — substantial text (>= RICH_THRESHOLD chars)
  minimal  — some text but sparse (< RICH_THRESHOLD, > 0)
  empty    — no text extracted (likely scanned image or photo)

Returns a PageBucket with per-page results.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List

import pdfplumber

logger = logging.getLogger(__name__)

RICH_THRESHOLD = 150   # chars — below this, page likely has meaningful images too
MINIMAL_THRESHOLD = 10  # chars — below this, treat as effectively empty


@dataclass
class PageBucket:
    rich: Dict[int, str] = field(default_factory=dict)     # page_num → text
    minimal: Dict[int, str] = field(default_factory=dict)  # page_num → partial text
    empty: List[int] = field(default_factory=list)         # page_nums with no text

    @property
    def all_text(self) -> Dict[int, str]:
        return {**self.rich, **self.minimal}

    @property
    def needs_vision(self) -> List[int]:
        """Pages that should be sent to Vision (minimal + empty)."""
        return sorted(list(self.minimal.keys()) + self.empty)

    @property
    def total_pages(self) -> int:
        return len(self.rich) + len(self.minimal) + len(self.empty)


def run(pdf_path: str) -> PageBucket:
    """
    Run pdfplumber on every page of the PDF.

    Args:
        pdf_path: Path to PDF file

    Returns:
        PageBucket with all pages categorised
    """
    bucket = PageBucket()

    try:
        with pdfplumber.open(pdf_path) as pdf:
            total = len(pdf.pages)
            logger.info("Pass 1: scanning %d pages with pdfplumber", total)

            for i, page in enumerate(pdf.pages):
                try:
                    text = page.extract_text() or ""

                    # Also extract tables and append as text
                    tables = page.extract_tables() or []
                    for table in tables:
                        for row in table:
                            text += " | ".join(str(c or "") for c in row) + "\n"

                    text = text.strip()
                    char_count = len(text)

                    if char_count >= RICH_THRESHOLD:
                        bucket.rich[i] = text
                        logger.debug("Pass 1 page %d: rich (%d chars)", i, char_count)
                    elif char_count >= MINIMAL_THRESHOLD:
                        bucket.minimal[i] = text
                        logger.debug("Pass 1 page %d: minimal (%d chars)", i, char_count)
                    else:
                        bucket.empty.append(i)
                        logger.debug("Pass 1 page %d: empty", i)

                except Exception as e:
                    logger.warning("Pass 1 page %d failed: %s — marking empty", i, e)
                    bucket.empty.append(i)

    except Exception as e:
        logger.error("Pass 1 failed to open PDF: %s", e)

    logger.info(
        "Pass 1 complete — rich: %d, minimal: %d, empty: %d, vision_needed: %d",
        len(bucket.rich), len(bucket.minimal), len(bucket.empty), len(bucket.needs_vision)
    )
    return bucket