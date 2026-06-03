"""
Discharge Summary Agent — entry point.

Usage:
  # Single patient
  python main.py --pdf "data/patient 2.pdf"
  python main.py --pdf "data/patient 2.pdf" --patient-id patient_002

  # All patients in a folder (batch mode)
  python main.py --data-dir data/
  python main.py --data-dir data/ --no-cache

Output per patient:
  output/<patient_id>/
      discharge_summary.md
      trace.jsonl
      state.json
      images/
          page_029_full.png
          page_029_ecg_strip_0.png
          ...
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ingestion.data_ingestion import DataIngestionEngine
from agent.state import AgentState
from agent.loop import run_agent
from compiler import write_summary, write_trace

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clinical Discharge Summary Agent")

    source = p.add_mutually_exclusive_group()
    source.add_argument("--pdf",      default=None, help="Path to a single patient PDF")
    source.add_argument("--data-dir", default=None, help="Directory containing patient PDFs (batch mode)")

    p.add_argument("--patient-id", default=None,    help="Patient ID — single mode only (defaults to filename stem)")
    p.add_argument("--output-dir", default="output", help="Root output directory (default: output/)")
    p.add_argument("--no-cache",   action="store_true", help="Clear cache before processing")
    return p.parse_args()


def _collect_pdfs(args: argparse.Namespace) -> List[Tuple[str, str]]:
    """
    Return list of (pdf_path, patient_id) tuples to process.
    """
    if args.data_dir:
        data_dir = Path(args.data_dir)
        if not data_dir.is_dir():
            logger.error("--data-dir not found: %s", data_dir)
            sys.exit(1)

        pdfs = sorted(data_dir.glob("*.pdf"))
        if not pdfs:
            logger.error("No PDF files found in %s", data_dir)
            sys.exit(1)

        return [
            (str(pdf), pdf.stem.replace(" ", "_").lower())
            for pdf in pdfs
        ]

    # Single mode — default to the known patient if no --pdf given
    pdf_path = args.pdf or "data/patient 2.pdf"
    if not Path(pdf_path).exists():
        logger.error("PDF not found: %s", pdf_path)
        sys.exit(1)

    patient_id = args.patient_id or Path(pdf_path).stem.replace(" ", "_").lower()
    return [(pdf_path, patient_id)]


def process_patient(
    pdf_path: str,
    patient_id: str,
    output_dir: str,
    no_cache: bool,
) -> bool:
    """
    Run full pipeline for one patient.
    Returns True on success, False on failure.
    """
    patient_out = Path(output_dir) / patient_id
    patient_out.mkdir(parents=True, exist_ok=True)

    cache_dir  = str(patient_out / "cache")
    images_dir = str(patient_out / "images")

    logger.info("=" * 60)
    logger.info("PATIENT: %s", patient_id)
    logger.info("PDF    : %s", pdf_path)
    logger.info("Output : %s", patient_out)
    logger.info("=" * 60)

    if no_cache:
        import shutil
        if Path(cache_dir).exists():
            shutil.rmtree(cache_dir)
            logger.info("Cache cleared for %s", patient_id)

    # ── Ingest ────────────────────────────────────────────────────────────────
    engine = DataIngestionEngine(cache_dir=cache_dir, images_dir=images_dir)
    try:
        patient = engine.ingest_patient_pdf(pdf_path, patient_id=patient_id)
    except Exception as e:
        logger.error("Ingestion failed for %s: %s", patient_id, e)
        return False

    logger.info(
        "Ingestion complete — %d pages, %d chunks, %d issues",
        len(patient.raw_pages), len(patient.chunks), len(patient.issues),
    )
    for issue in patient.issues:
        logger.warning("[%s] %s — %s", issue["severity"], issue["section"], issue["reason"])

    # ── Agent loop ────────────────────────────────────────────────────────────
    state = AgentState(patient=patient)
    for issue in patient.issues:
        state.flags.append(issue)

    state = run_agent(state)

    # ── Write outputs ─────────────────────────────────────────────────────────
    summary_path  = write_summary(state, output_dir=str(patient_out))
    trace_path    = write_trace(state, output_dir=str(patient_out))
    snapshot_path = patient_out / "state.json"

    with open(snapshot_path, "w") as f:
        json.dump(state.to_dict(), f, indent=2, default=str)

    # ── Result summary ────────────────────────────────────────────────────────
    logger.info("─" * 60)
    logger.info("DONE  %s", patient_id)
    logger.info("Steps : %d/20  |  Flags : %d  |  Critical : %d  |  Complete : %s",
                state.step, len(state.flags), len(state.critical_flags()), state.done)
    logger.info("Summary  → %s", summary_path)
    logger.info("Trace    → %s", trace_path)
    logger.info("State    → %s", snapshot_path)

    if state.critical_flags():
        logger.warning("CRITICAL FLAGS for %s:", patient_id)
        for f in state.critical_flags():
            logger.warning("  [CRITICAL] %s — %s", f["section"], f["reason"])

    return True


def main() -> None:
    args   = parse_args()
    pdfs   = _collect_pdfs(args)
    total  = len(pdfs)

    logger.info("Discharge Summary Agent — %d patient(s) to process", total)

    results = {"success": [], "failed": []}

    for i, (pdf_path, patient_id) in enumerate(pdfs, 1):
        logger.info("Processing %d/%d: %s", i, total, patient_id)
        ok = process_patient(
            pdf_path   = pdf_path,
            patient_id = patient_id,
            output_dir = args.output_dir,
            no_cache   = args.no_cache,
        )
        (results["success"] if ok else results["failed"]).append(patient_id)

    # ── Batch summary ─────────────────────────────────────────────────────────
    if total > 1:
        logger.info("=" * 60)
        logger.info("BATCH COMPLETE")
        logger.info("Success : %d — %s", len(results["success"]), results["success"])
        if results["failed"]:
            logger.warning("Failed  : %d — %s", len(results["failed"]), results["failed"])
        logger.info("Outputs : %s/<patient_id>/", args.output_dir)
        logger.info("=" * 60)

    if results["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
