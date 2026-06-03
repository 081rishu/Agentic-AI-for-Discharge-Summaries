"""
Data Ingestion Engine

Loads patient PDFs using the two-pass pipeline and structures
them for agent processing.

Pass 1: pdfplumber on ALL pages → rich/minimal/empty buckets
Pass 2: Vision on minimal+empty → structured text + visual metadata
Merge:  best text per page, flags for unreadable content
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

from .pdf_processor import process_pdf

logger = logging.getLogger(__name__)


class PatientData:
    """Represents a single patient's clinical data."""

    def __init__(self, patient_id: str, pdf_path: str):
        self.patient_id = patient_id
        self.pdf_path = pdf_path
        self.raw_pages: Dict[int, str] = {}          # page_num → text
        self.page_meta: Dict[int, Dict] = {}         # page_num → {method, visual_elements, page_type, flags}
        self.chunks: List[Dict] = []                 # classified chunks for agent retrieval
        self.metadata: Dict = {}
        self.issues: List[Dict] = []

    def add_issue(self, section: str, reason: str, severity: str = "medium"):
        self.issues.append({"section": section, "reason": reason, "severity": severity})

    def to_dict(self) -> Dict:
        method_counts: Dict[str, int] = {}
        for m in self.page_meta.values():
            method = m.get("method", "unknown")
            method_counts[method] = method_counts.get(method, 0) + 1

        return {
            "patient_id":      self.patient_id,
            "pdf_path":        self.pdf_path,
            "pages_processed": len(self.raw_pages),
            "page_methods":    method_counts,
            "chunks":          len(self.chunks),
            "issues":          self.issues,
            "metadata":        self.metadata,
        }


class DataIngestionEngine:
    """Orchestrates two-pass PDF ingestion and chunking."""

    def __init__(self, cache_dir: str = "output/cache", api_key: Optional[str] = None,
                 images_dir: str = "output/images"):
        self.cache_dir = cache_dir
        self.api_key = api_key
        self.images_dir = images_dir
        self.patients: Dict[str, PatientData] = {}

    def ingest_patient_pdf(self, pdf_path: str, patient_id: Optional[str] = None) -> PatientData:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        if patient_id is None:
            patient_id = Path(pdf_path).stem

        logger.info("Ingesting patient %s: %s", patient_id, pdf_path)

        patient = PatientData(patient_id, pdf_path)

        # Two-pass extraction + model classification
        pages = process_pdf(
            pdf_path,
            cache_dir=self.cache_dir,
            api_key=self.api_key,
            patient_id=patient_id,
            images_dir=self.images_dir,
        )

        for page_num, page_data in pages.items():
            patient.raw_pages[page_num] = page_data["content"]
            patient.page_meta[page_num] = {
                "method":                page_data["method"],
                "visual_elements":       page_data["visual_elements"],
                "page_type":             page_data["page_type"],
                "extraction_confidence": page_data.get("extraction_confidence", "medium"),
                "section":               page_data.get("section", "unknown"),
                "full_page_path":        page_data.get("full_page_path"),
                "crop_paths":            page_data.get("crop_paths", []),
            }

            for flag in page_data.get("flags", []):
                patient.add_issue(
                    section=page_data.get("section", "unknown"),
                    reason=f"Page {page_num}: {flag}",
                    severity="medium" if "manual review" in flag.lower() else "low",
                )

        self._parse_patient_data(patient, pages)
        self.patients[patient_id] = patient

        logger.info(
            "✓ Ingested patient %s: %d pages, %d chunks, %d issues",
            patient_id, len(patient.raw_pages), len(patient.chunks), len(patient.issues)
        )
        return patient

    def _parse_patient_data(self, patient: PatientData, pages: Dict[int, Dict]) -> None:
        for page_num, page_data in sorted(pages.items()):
            text    = page_data.get("content", "")
            method  = page_data.get("method", "unknown")
            section = page_data.get("section", "unknown")

            if not text.strip():
                patient.chunks.append({
                    "page":            page_num,
                    "section":         "unreadable",
                    "content":         "",
                    "length":          0,
                    "confidence":      "MISSING",
                    "method":          method,
                    "visual_elements": page_data.get("visual_elements", []),
                    "page_type":       page_data.get("page_type", "unknown"),
                    "full_page_path":  page_data.get("full_page_path"),
                    "crop_paths":      page_data.get("crop_paths", []),
                })
                continue

            if method == "vision":
                confidence = page_data.get("extraction_confidence", "medium").upper()
            elif method == "rich_text":
                confidence = "HIGH"
            else:
                confidence = "MEDIUM"

            patient.chunks.append({
                "page":            page_num,
                "section":         section,
                "content":         text,
                "length":          len(text),
                "confidence":      confidence,
                "method":          method,
                "visual_elements": page_data.get("visual_elements", []),
                "page_type":       page_data.get("page_type", "unknown"),
                "full_page_path":  page_data.get("full_page_path"),
                "crop_paths":      page_data.get("crop_paths", []),
            })

            logger.debug("Page %d: section=%s method=%s length=%d", page_num, section, method, len(text))

    # ── Retrieval helpers ─────────────────────────────────────────────────────

    def get_patient(self, patient_id: str) -> Optional[PatientData]:
        return self.patients.get(patient_id)

    def get_chunk_by_section(self, patient_id: str, section: str) -> List[Dict]:
        patient = self.get_patient(patient_id)
        return [c for c in patient.chunks if c["section"] == section] if patient else []

    def search_sections(self, patient_id: str, keywords: List[str]) -> List[Dict]:
        patient = self.get_patient(patient_id)
        if not patient:
            return []
        kws = [k.lower() for k in keywords]
        return [c for c in patient.chunks if any(kw in c["content"].lower() for kw in kws)]

    def export_patient_data(self, patient_id: str, output_path: str) -> None:
        patient = self.get_patient(patient_id)
        if not patient:
            logger.error("Patient %s not found", patient_id)
            return

        data = {
            "patient_id":     patient.patient_id,
            "pdf_path":       patient.pdf_path,
            "pages_processed": len(patient.raw_pages),
            "total_chunks":   len(patient.chunks),
            "chunks":         patient.chunks,
            "issues":         patient.issues,
            "metadata":       patient.metadata,
        }
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2, default=str)

        logger.info("✓ Exported patient data to %s", output_path)
