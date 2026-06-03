"""
Page section classifier using GPT-4o-mini.

Classifies each page into one of the defined clinical sections.
Batches multiple pages per API call to reduce latency and cost.
Results are cached alongside page extraction cache.
"""

import json
import logging
import os
from typing import Dict, List, Optional

from openai import OpenAI, APIError, RateLimitError, APIConnectionError

from .cache import PageCache

logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"

VALID_SECTIONS = [
    "demographics",
    "admission",
    "diagnoses",
    "labs",
    "medications_admission",
    "medications_discharge",
    "procedures",
    "allergies",
    "hospital_course",
    "discharge_summary",
    "unknown",
]

SECTION_DESCRIPTIONS = {
    "demographics":           "Patient name, DOB, age, gender, MRN, triage info, ER observation charts",
    "admission":              "Admission note, chief complaint, history of present illness, case record",
    "diagnoses":              "Diagnosis list, impression, provisional/final diagnosis, ICD codes",
    "labs":                   "Lab results, CBC, blood tests, urine routine, biochemistry, ABG, cultures, investigations",
    "medications_admission":  "Drug chart, medications on admission, insulin chart, inpatient prescriptions, IV/IM drug orders",
    "medications_discharge":  "Discharge advice, medications on discharge, advice on discharge, condition at discharge",
    "procedures":             "ECG, USG, CT, X-ray, echocardiogram, surgical procedures, imaging reports",
    "allergies":              "Known drug allergies, adverse reactions",
    "hospital_course":        "Nurses notes, nursing documentation, progress notes, intake/output charts, TPR/graphic charts, ICU flowsheets",
    "discharge_summary":      "Discharge summary, disposition, final summary",
    "unknown":                "Does not clearly fit any clinical section above",
}

SYSTEM_PROMPT = f"""You are a clinical document classifier. Given the text content of a page from a patient's medical record, classify it into exactly one of these sections:

{chr(10).join(f'  {s}: {d}' for s, d in SECTION_DESCRIPTIONS.items())}

Rules:
- Choose the section that best represents the PRIMARY content of the page
- If the page clearly contains discharge medications/advice, choose medications_discharge even if other content is present
- Return ONLY a JSON object, no other text
"""

BATCH_PROMPT = """Classify each of the following pages. Return a JSON object mapping page_num (as string) to section name.

Pages:
{pages_block}

Return format: {{"0": "section_name", "5": "section_name", ...}}"""


class PageClassifier:
    def __init__(self, cache: PageCache, api_key: Optional[str] = None):
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.cache = cache

    def _cache_key(self, pdf_path: str, page_num: int) -> str:
        return f"{pdf_path}__classify__{page_num}"

    def _load_cached_section(self, pdf_path: str, page_num: int) -> Optional[str]:
        cached = self.cache.load(pdf_path, page_num)
        if cached and "section" in cached:
            return cached["section"]
        return None

    def _save_cached_section(self, pdf_path: str, page_num: int, section: str, existing_data: Dict) -> None:
        updated = {**existing_data, "section": section}
        self.cache.save(pdf_path, page_num, updated)

    def classify_batch(
        self,
        pages: Dict[int, Dict],
        pdf_path: str,
        batch_size: int = 10,
    ) -> Dict[int, str]:
        """
        Classify all pages into clinical sections.

        Checks cache first — only calls API for uncached pages.
        Batches uncached pages to reduce API calls.

        Args:
            pages:      Dict[page_num → page_data] from merger
            pdf_path:   PDF path (for cache keying)
            batch_size: Pages per API call

        Returns:
            Dict[page_num → section_name]
        """
        results: Dict[int, str] = {}
        to_classify: List[int] = []

        # Check cache first
        for page_num, page_data in pages.items():
            if not page_data["content"].strip():
                # Unreadable — no point classifying
                results[page_num] = "unreadable"
                continue

            cached = self._load_cached_section(pdf_path, page_num)
            if cached:
                logger.debug("Classifier cache hit page %d: %s", page_num, cached)
                results[page_num] = cached
            else:
                to_classify.append(page_num)

        if not to_classify:
            logger.info("Classifier: all %d pages from cache", len(results))
            return results

        logger.info("Classifier: %d pages cached, %d need classification", len(results), len(to_classify))

        # Process in batches
        for i in range(0, len(to_classify), batch_size):
            batch = to_classify[i: i + batch_size]
            batch_results = self._classify_batch_api(batch, pages, pdf_path)
            results.update(batch_results)

        return results

    def _classify_batch_api(
        self,
        page_nums: List[int],
        pages: Dict[int, Dict],
        pdf_path: str,
    ) -> Dict[int, str]:
        """Call GPT-4o-mini to classify a batch of pages."""

        # Build pages block — truncate content to keep prompt manageable
        pages_block = "\n\n".join(
            f"[Page {p}]\n{pages[p]['content'][:1500]}"
            for p in page_nums
        )

        prompt = BATCH_PROMPT.format(pages_block=pages_block)

        try:
            response = self.client.chat.completions.create(
                model=MODEL,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                response_format={"type": "json_object"},
            )

            raw = response.choices[0].message.content or "{}"
            parsed = json.loads(raw)

            batch_results: Dict[int, str] = {}
            for page_num in page_nums:
                section = parsed.get(str(page_num), "unknown")
                if section not in VALID_SECTIONS:
                    logger.warning("Page %d: invalid section '%s' — defaulting to unknown", page_num, section)
                    section = "unknown"

                batch_results[page_num] = section

                # Cache the section alongside existing page data
                existing = self.cache.load(pdf_path, page_num) or {}
                self._save_cached_section(pdf_path, page_num, section, existing)

                logger.info("Classifier page %d → %s", page_num, section)

            return batch_results

        except (RateLimitError, APIConnectionError) as e:
            logger.warning("Classifier API transient error: %s — defaulting batch to unknown", e)
            return {p: "unknown" for p in page_nums}
        except (APIError, json.JSONDecodeError) as e:
            logger.error("Classifier API error: %s — defaulting batch to unknown", e)
            return {p: "unknown" for p in page_nums}
