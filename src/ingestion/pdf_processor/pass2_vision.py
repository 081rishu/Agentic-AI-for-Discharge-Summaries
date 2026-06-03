"""
Pass 2: GPT-4o Vision on minimal + empty pages.

For each page, Vision returns a structured response:
  {
    "text_content": "..extracted text..",
    "visual_elements": [
      {
        "type": "ecg_strip|ultrasound|chart|handwritten_form|table|photo|diagram|other",
        "description": "clinical description of what's shown",
        "position": "top-left|top-center|top-right|center-left|center|center-right|bottom-left|bottom-center|bottom-right|full-page",
        "bbox": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},  # relative 0-1 coords
        "clinical_relevance": "high|medium|low",
        "extractable": true|false  # whether text/values were readable
      }
    ],
    "page_type": "lab_report|medication_chart|nursing_note|ecg|imaging|mixed|unknown",
    "extraction_confidence": "high|medium|low"
  }

Refusals are detected and the page is flagged — never silently dropped.
"""

import base64
import io
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from PIL import Image
from pdf2image import convert_from_path
from openai import OpenAI, RateLimitError, APIConnectionError, APIError

from .cache import PageCache

logger = logging.getLogger(__name__)

MODEL = "gpt-4o"
REFUSAL_PREFIXES = ("i'm sorry", "i cannot", "i'm unable", "i can't assist")

# Turn 1 — reasoning: describe the page before committing to structured output
REASONING_PROMPT = """You are a clinical document analyst reviewing a page from a patient medical record PDF.

Before extracting data, reason carefully about this page:

1. PAGE TYPE: What kind of document is this? (admission note, lab report, ECG, nursing chart, medication chart, imaging scan, blank form, etc.)

2. BLANK/TEMPLATE CHECK: Is this page an unfilled form or template? Look for:
   - Empty fields with labels but no values (Name: ___, Date: ___)
   - Generic placeholder text
   - No patient-specific data (real dates, real values, real names)
   If yes, state clearly: "THIS PAGE APPEARS TO BE A BLANK TEMPLATE"

3. VISUAL ELEMENTS: List every visual element present and for each decide:
   - Can the FULL clinical meaning be expressed as text?
   - For ECG strips: NO — waveform morphology (ST changes, QRS shape, intervals) cannot be text
   - For ultrasound/imaging scans: NO — the scan image itself carries diagnostic meaning
   - For vitals/BP graphs: NO — the trend shape carries clinical meaning beyond the numbers
   - For body diagrams: NO — spatial location on the body is the meaning
   - For handwritten charts/forms: YES if all values are readable as text
   - For printed reports: YES if all values are readable as text

4. TEXT CONTENT: What text is actually present and readable?

Be concise but thorough. This reasoning will guide the structured extraction."""

# Turn 2 — extraction: produce structured JSON grounded in the reasoning
EXTRACTION_PROMPT = """Based on your analysis above, now produce the structured extraction.

Return a JSON object with this exact structure:
{
  "text_content": "<all readable text, preserving tables with | separators. If blank template, return empty string>",
  "visual_elements": [
    {
      "type": "<ecg_strip|ultrasound|handwritten_chart|printed_form|lab_graph|photo|body_diagram|vitals_graph|other>",
      "description": "<clinical description with any readable values>",
      "position": "<top-left|top-center|top-right|center-left|center|center-right|bottom-left|bottom-center|bottom-right|full-page>",
      "bbox": {"x": <0.0-1.0>, "y": <0.0-1.0>, "w": <0.0-1.0>, "h": <0.0-1.0>},
      "clinical_relevance": "<high|medium|low>",
      "extractable": <true|false>
    }
  ],
  "page_type": "<lab_report|medication_chart|nursing_note|ecg|imaging|mixed|blank_template|unknown>",
  "extraction_confidence": "<high|medium|low>",
  "is_blank_template": <true|false>
}

CRITICAL extractable rules — must match your reasoning:
- ecg_strip → always false
- ultrasound → always false
- vitals_graph → always false
- body_diagram → always false
- photo → always false
- handwritten_chart → true only if ALL values were readable as text
- printed_form → true if all values readable
- is_blank_template → true if you identified this as unfilled/template above

Return ONLY the JSON object."""


@dataclass
class VisionPageResult:
    page_num: int
    text_content: str
    visual_elements: List[Dict] = field(default_factory=list)
    page_type: str = "unknown"
    extraction_confidence: str = "low"
    refused: bool = False
    error: Optional[str] = None
    from_cache: bool = False
    full_page_path: Optional[str] = None       # path to saved full page PNG
    crop_paths: List[Dict] = field(default_factory=list)  # [{path, type, description, ...}]


class Pass2Vision:
    def __init__(self, cache: PageCache, api_key: Optional[str] = None,
                 images_dir: str = "output/images", patient_id: str = "patient"):
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.cache = cache
        self.images_dir = images_dir
        self.patient_id = patient_id

    def _page_to_base64(self, pdf_path: str, page_num: int) -> Optional[str]:
        try:
            images = convert_from_path(
                pdf_path, dpi=120,
                first_page=page_num + 1,
                last_page=page_num + 1,
            )
            if not images:
                return None
            buf = io.BytesIO()
            images[0].save(buf, format="PNG")
            del images
            return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception as e:
            logger.error("Page %d image conversion failed: %s", page_num, e)
            return None

    def _call_vision(self, image_b64: str, page_num: int) -> VisionPageResult:
        image_content = {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{image_b64}",
                "detail": "high",
            },
        }

        try:
            # ── Turn 1: reasoning ────────────────────────────────────────────
            reasoning_resp = self.client.chat.completions.create(
                model=MODEL,
                max_tokens=1000,
                temperature=0,
                messages=[{
                    "role": "user",
                    "content": [image_content, {"type": "text", "text": REASONING_PROMPT}],
                }],
            )

            reasoning = reasoning_resp.choices[0].message.content or ""

            # Detect content filter refusal in reasoning turn
            if any(reasoning.lower().startswith(p) for p in REFUSAL_PREFIXES):
                logger.warning("Vision refused page %d (content filter — reasoning turn)", page_num)
                return VisionPageResult(page_num=page_num, text_content="", refused=True)

            logger.debug("Page %d reasoning: %s", page_num, reasoning[:200])

            # ── Turn 2: structured extraction grounded in reasoning ──────────
            extraction_resp = self.client.chat.completions.create(
                model=MODEL,
                max_tokens=2000,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "user",
                        "content": [image_content, {"type": "text", "text": REASONING_PROMPT}],
                    },
                    {
                        "role": "assistant",
                        "content": reasoning,
                    },
                    {
                        "role": "user",
                        "content": EXTRACTION_PROMPT,
                    },
                ],
            )

            raw = extraction_resp.choices[0].message.content or ""

            # Detect refusal in extraction turn
            if any(raw.lower().startswith(p) for p in REFUSAL_PREFIXES):
                logger.warning("Vision refused page %d (content filter — extraction turn)", page_num)
                return VisionPageResult(page_num=page_num, text_content="", refused=True)

            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                # response_format=json_object should prevent this, but handle defensively
                logger.warning("Page %d: extraction turn returned non-JSON despite json_object mode", page_num)
                return VisionPageResult(
                    page_num=page_num,
                    text_content=reasoning,  # use reasoning text as fallback content
                    extraction_confidence="low",
                    error="non-json extraction response",
                )

            # Blank template guard — discard hallucinated text
            if parsed.get("is_blank_template") or parsed.get("page_type") == "blank_template":
                logger.warning(
                    "Page %d: identified as blank/template — discarding text_content to prevent hallucination",
                    page_num
                )
                parsed["text_content"] = ""
                parsed["extraction_confidence"] = "low"

            # Enforce extractable=false for inherently visual types regardless of model output
            ALWAYS_UNEXTRACTABLE = {"ecg_strip", "ultrasound", "vitals_graph", "body_diagram", "photo"}
            for el in parsed.get("visual_elements", []):
                if el.get("type") in ALWAYS_UNEXTRACTABLE:
                    if el.get("extractable", True):
                        logger.debug(
                            "Page %d: forcing extractable=false for type=%s", page_num, el.get("type")
                        )
                        el["extractable"] = False

            return VisionPageResult(
                page_num=page_num,
                text_content=parsed.get("text_content", ""),
                visual_elements=parsed.get("visual_elements", []),
                page_type=parsed.get("page_type", "unknown"),
                extraction_confidence=parsed.get("extraction_confidence", "medium"),
            )

        except (RateLimitError, APIConnectionError) as e:
            logger.warning("Page %d: transient API error — %s", page_num, e)
            time.sleep(3)
            return VisionPageResult(page_num=page_num, text_content="", error=str(e))
        except APIError as e:
            logger.error("Page %d: API error — %s", page_num, e)
            return VisionPageResult(page_num=page_num, text_content="", error=str(e))

    def process_page(self, pdf_path: str, page_num: int) -> VisionPageResult:
        """Process a single page — check cache first."""
        cached = self.cache.load(pdf_path, page_num)
        if cached and cached.get("method") == "vision_structured":
            logger.info("Pass 2 page %d: cache hit", page_num)
            return VisionPageResult(
                page_num=page_num,
                text_content=cached.get("text_content", ""),
                visual_elements=cached.get("visual_elements", []),
                page_type=cached.get("page_type", "unknown"),
                extraction_confidence=cached.get("extraction_confidence", "medium"),
                full_page_path=cached.get("full_page_path"),
                crop_paths=cached.get("crop_paths", []),
                from_cache=True,
            )

        logger.info("Pass 2 page %d: calling Vision API", page_num)
        image_b64 = self._page_to_base64(pdf_path, page_num)
        if not image_b64:
            return VisionPageResult(page_num=page_num, text_content="", error="image conversion failed")

        result = self._call_vision(image_b64, page_num)

        # Save images for pages with visual elements
        if not result.refused and not result.error and result.visual_elements:
            from .image_saver import save_page_images
            saved = save_page_images(
                pdf_path=pdf_path,
                page_num=page_num,
                visual_elements=result.visual_elements,
                patient_id=self.patient_id,
                images_dir=self.images_dir,
            )
            result.full_page_path = saved.full_page_path
            result.crop_paths = saved.crops

        # Cache successful non-refused results
        if not result.refused and not result.error:
            self.cache.save(pdf_path, page_num, {
                "method":               "vision_structured",
                "page":                 page_num,
                "text_content":         result.text_content,
                "visual_elements":      result.visual_elements,
                "page_type":            result.page_type,
                "extraction_confidence": result.extraction_confidence,
                "full_page_path":       result.full_page_path,
                "crop_paths":           result.crop_paths,
            })

        return result

    def run(self, pdf_path: str, page_nums: List[int]) -> Dict[int, VisionPageResult]:
        """
        Run Vision on a list of pages.

        Args:
            pdf_path:  Path to PDF
            page_nums: Pages to process (minimal + empty from Pass 1)

        Returns:
            Dict mapping page_num → VisionPageResult
        """
        results = {}
        logger.info("Pass 2: running Vision on %d pages", len(page_nums))

        for page_num in page_nums:
            results[page_num] = self.process_page(pdf_path, page_num)

        refused = [p for p, r in results.items() if r.refused]
        errors = [p for p, r in results.items() if r.error]
        logger.info(
            "Pass 2 complete — processed: %d, refused: %d, errors: %d",
            len(results), len(refused), len(errors)
        )

        return results
