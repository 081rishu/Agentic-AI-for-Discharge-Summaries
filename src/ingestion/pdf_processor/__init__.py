"""
Two-pass PDF processor.

Usage:
    from src.ingestion.pdf_processor import process_pdf

    pages = process_pdf("data/patient 2.pdf", cache_dir="output/cache")
    # pages: Dict[int, {content, method, visual_elements, page_type, flags}]
"""

import logging
from typing import Dict, Optional

import pdfplumber

from .cache import PageCache
from .pass1_plumber import run as pass1_run
from .pass2_vision import Pass2Vision
from .merger import merge
from .classifier import PageClassifier

logger = logging.getLogger(__name__)


def process_pdf(
    pdf_path: str,
    cache_dir: str = "output/cache",
    api_key: Optional[str] = None,
    patient_id: str = "patient",
    images_dir: str = "output/images",
) -> Dict[int, Dict]:
    """
    Run two-pass extraction + model-based classification on a PDF.

    Pass 1: pdfplumber on ALL pages → bucket rich/minimal/empty
    Pass 2: Vision on minimal+empty pages → structured text + visual metadata
    Merge:  best text per page + flags for unreadable content
    Pass 3: GPT-4o-mini classifies every page into a clinical section

    Args:
        pdf_path:  Path to PDF file
        cache_dir: Directory for caching results
        api_key:   OpenAI API key (defaults to OPENAI_API_KEY env var)

    Returns:
        Dict[page_num → page_data] where page_data includes a 'section' key
    """
    cache = PageCache(cache_dir)

    # Pass 1 — fast, no API calls
    bucket = pass1_run(pdf_path)

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)

    # Pass 2 — Vision only on pages that need it
    vision = Pass2Vision(cache=cache, api_key=api_key, images_dir=images_dir, patient_id=patient_id)
    vision_results = vision.run(pdf_path, bucket.needs_vision) if bucket.needs_vision else {}

    # Merge
    pages = merge(bucket, vision_results, total_pages)

    # Pass 3 — classify every page into a clinical section
    classifier = PageClassifier(cache=cache, api_key=api_key)
    sections = classifier.classify_batch(pages, pdf_path)

    for page_num, section in sections.items():
        pages[page_num]["section"] = section

    logger.info("process_pdf complete — %d pages, %d classified", total_pages, len(sections))
    return pages
