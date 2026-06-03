"""
Discharge summary compiler.

Takes a completed AgentState and renders:
  - Structured markdown discharge summary draft with embedded images
  - JSONL trace file (one line per agent step)

Visual elements:
  - Cropped images for unextractable visuals embedded inline in relevant section
  - Full page PNGs appended as an appendix for clinician reference
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.agent.state import AgentState

logger = logging.getLogger(__name__)

_CONFIDENCE_LABEL = {
    "HIGH":    "",
    "MEDIUM":  "⚠ LOW CONFIDENCE — verify with source",
    "MISSING": "❌ MISSING — FLAG FOR CLINICIAN REVIEW",
    "PENDING": "🕐 PENDING — CLINICIAN REVIEW REQUIRED",
}


def _render_field(field_dict: Dict, label: str) -> str:
    val        = field_dict.get("value")
    confidence = field_dict.get("confidence", "MISSING")
    source     = field_dict.get("source")
    note       = field_dict.get("note", "")

    confidence_tag = _CONFIDENCE_LABEL.get(confidence, "")
    source_str     = f" *(source: {source})*" if source else ""
    note_str       = f" — {note}" if note else ""

    if val is None:
        return f"**{label}:** ❌ MISSING — FLAG FOR CLINICIAN REVIEW — {note_str or 'agent did not reach this section'}\n"
    if confidence in ("MISSING", "PENDING"):
        return f"**{label}:** {val}{note_str}\n"
    return f"**{label}:** {val}{source_str}{note_str} {confidence_tag}\n"


def _render_flags(flags: List[Dict]) -> str:
    if not flags:
        return "*No flags raised.*\n"

    # Deduplicate by (section, first 80 chars of reason)
    seen = set()
    unique_flags = []
    for f in flags:
        key = (f.get("section", ""), f.get("reason", "")[:80])
        if key not in seen:
            seen.add(key)
            unique_flags.append(f)
    flags = unique_flags

    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    sorted_flags   = sorted(flags, key=lambda f: severity_order.get(f.get("severity", "low"), 3))

    lines = []
    for f in sorted_flags:
        sev     = f.get("severity", "medium").upper()
        section = f.get("section", "general")
        reason  = f.get("reason", "")
        lines.append(f"- **[{sev}]** `{section}` — {reason}")

    return "\n".join(lines) + "\n"


def _collect_visual_pages(state: AgentState) -> List[Dict]:
    """
    Collect all pages that have saved images (full page or crops).
    Returns list of {page_num, full_page_path, crops, page_type, section}.
    """
    visual_pages = []
    seen = set()

    for page_num, meta in state.patient.page_meta.items():
        full_path  = meta.get("full_page_path")
        crop_paths = meta.get("crop_paths", [])

        if not full_path and not crop_paths:
            continue
        if page_num in seen:
            continue

        seen.add(page_num)
        visual_pages.append({
            "page_num":       page_num,
            "full_page_path": full_path,
            "crop_paths":     crop_paths,
            "page_type":      meta.get("page_type", "unknown"),
            "section":        meta.get("section", "unknown"),
        })

    return sorted(visual_pages, key=lambda x: x["page_num"])


def _render_inline_visuals(page_num: int, crop_paths: List[Dict], output_dir: str) -> str:
    """Render cropped images inline for a specific page."""
    if not crop_paths:
        return ""

    lines = []
    for crop in crop_paths:
        img_path    = crop.get("path", "")
        el_type     = crop.get("type", "visual")
        description = crop.get("description", "")
        relevance   = crop.get("clinical_relevance", "low")

        if not img_path or not Path(img_path).exists():
            continue

        # Use relative path from output dir for markdown portability
        try:
            rel_path = Path(img_path).relative_to(Path(output_dir).parent)
        except ValueError:
            rel_path = Path(img_path)

        lines.append(f"\n**{el_type.replace('_', ' ').title()} (page {page_num})** — {description}")
        lines.append(f"![{el_type} page {page_num}]({rel_path})")
        lines.append(f"*⚠ [{relevance.upper()} RELEVANCE] Visual not fully extractable — clinician review required*\n")

    return "\n".join(lines)


def _render_appendix(visual_pages: List[Dict], output_dir: str) -> str:
    """Render appendix section with full page images."""
    if not visual_pages:
        return ""

    lines = [
        "---",
        "",
        "## Appendix: Pages Requiring Visual Review",
        "",
        "> The following pages contain clinical visuals (ECG strips, ultrasound images, handwritten charts) "
        "that could not be fully extracted as text. Clinician must review original images before finalising.",
        "",
    ]

    for vp in visual_pages:
        page_num       = vp["page_num"]
        full_path      = vp.get("full_page_path")
        page_type      = vp.get("page_type", "unknown")
        section        = vp.get("section", "unknown")
        crop_paths     = vp.get("crop_paths", [])

        lines.append(f"### Page {page_num} — {page_type.replace('_', ' ').title()} ({section})")

        # Crops first (specific regions)
        for crop in crop_paths:
            img_path  = crop.get("path", "")
            el_type   = crop.get("type", "visual")
            desc      = crop.get("description", "")
            relevance = crop.get("clinical_relevance", "low")

            if not img_path or not Path(img_path).exists():
                continue

            try:
                rel_path = Path(img_path).relative_to(Path(output_dir).parent)
            except ValueError:
                rel_path = Path(img_path)

            lines.append(f"**{el_type.replace('_', ' ').title()}** [{relevance.upper()}] — {desc}")
            lines.append(f"![{el_type} crop page {page_num}]({rel_path})")
            lines.append("")

        # Full page
        if full_path and Path(full_path).exists():
            try:
                rel_path = Path(full_path).relative_to(Path(output_dir).parent)
            except ValueError:
                rel_path = Path(full_path)

            lines.append(f"**Full page {page_num}:**")
            lines.append(f"![Full page {page_num}]({rel_path})")
            lines.append("")

        lines.append("")

    return "\n".join(lines)


def compile_summary(state: AgentState, output_dir: str = "output") -> str:
    e              = state.extracted
    patient_id     = state.patient.patient_id
    generated_at   = datetime.now().strftime("%Y-%m-%d %H:%M")
    steps_taken    = state.step
    flag_count     = len(state.flags)
    critical_count = len(state.critical_flags())

    visual_pages   = _collect_visual_pages(state)

    # Build section → crop map for inline embedding
    section_crops: Dict[str, List] = {}
    for vp in visual_pages:
        section = vp.get("section", "unknown")
        if vp["crop_paths"]:
            section_crops.setdefault(section, []).append(vp)

    def inline_for_section(section: str) -> str:
        pages = section_crops.get(section, [])
        parts = []
        for vp in pages:
            rendered = _render_inline_visuals(vp["page_num"], vp["crop_paths"], output_dir)
            if rendered:
                parts.append(rendered)
        return "\n".join(parts)

    lines = [
        "# DISCHARGE SUMMARY DRAFT",
        f"**Patient ID:** {patient_id}  ",
        f"**Generated:** {generated_at}  ",
        f"**Status:** DRAFT — FOR CLINICIAN REVIEW ONLY  ",
        f"**Agent steps:** {steps_taken}/20  |  **Flags:** {flag_count}  |  **Critical:** {critical_count}",
        "",
        "> ⚠ This is an AI-generated draft. All fields marked MISSING or PENDING require clinician "
        "verification before finalisation. Images embedded below require direct clinical review.",
        "",
        "---",
        "",
        "## 1. Patient Demographics",
        _render_field(e.patient_name, "Name"),
        _render_field(e.dob, "Date of Birth"),
        _render_field(e.admission_date, "Admission Date"),
        _render_field(e.discharge_date, "Discharge Date"),
        inline_for_section("demographics"),
        "",
        "## 2. Diagnoses",
        _render_field(e.principal_diagnosis, "Principal Diagnosis"),
        _render_field(e.secondary_diagnoses, "Secondary Diagnoses"),
        inline_for_section("diagnoses"),
        "",
        "## 3. Hospital Course",
        _render_field(e.hospital_course, "Summary"),
        inline_for_section("hospital_course"),
        "",
        "## 4. Procedures & Investigations",
        _render_field(e.procedures, "Procedures"),
        inline_for_section("procedures"),
        "",
        "## 5. Laboratory Results",
        _render_field(e.lab_results, "Results"),
        _render_field(e.pending_results, "Pending Results"),
        inline_for_section("labs"),
        "",
        "## 6. Medications",
        _render_field(e.medications_admission, "On Admission"),
        _render_field(e.medications_discharge, "On Discharge"),
        _render_field(e.medication_changes, "Changes & Reconciliation Notes"),
        inline_for_section("medications_admission"),
        inline_for_section("medications_discharge"),
        "",
        "## 7. Allergies",
        _render_field(e.allergies, "Known Allergies"),
        "",
        "## 8. Discharge Condition",
        _render_field(e.discharge_condition, "Condition at Discharge"),
        "",
        "## 9. Follow-up Instructions",
        _render_field(e.followup, "Follow-up"),
        "",
        "---",
        "",
        "## 10. Flags for Clinician Review",
        _render_flags(state.flags),
        "",
        _render_appendix(visual_pages, output_dir),
        "---",
        f"*Draft compiled by discharge-summary-agent | {generated_at} | "
        "All clinical decisions remain with the treating clinician.*",
    ]

    return "\n".join(lines)


def write_summary(state: AgentState, output_dir: str = "output") -> str:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    path    = out / f"{state.patient.patient_id}_discharge_summary.md"
    content = compile_summary(state, output_dir=output_dir)
    path.write_text(content, encoding="utf-8")

    logger.info("Summary written → %s", path)
    return str(path)


def write_trace(state: AgentState, output_dir: str = "output") -> str:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    path = out / f"{state.patient.patient_id}_trace.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for entry in state.trace:
            f.write(json.dumps(entry, default=str) + "\n")

    logger.info("Trace written → %s (%d steps)", path, len(state.trace))
    return str(path)
