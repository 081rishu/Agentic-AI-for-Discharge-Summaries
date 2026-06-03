"""
Quick test of PDF ingestion pipeline.
Run with: python test_ingestion.py
"""

import os
import sys
import logging
from pathlib import Path

# Add project root src to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ingestion.data_ingestion import DataIngestionEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def main():
    """Test data ingestion."""
    
    # Check if PDF exists
    pdf_path = str(PROJECT_ROOT / "data" / "patient 2.pdf")
    if not os.path.exists(pdf_path):
        logger.error(f"PDF not found: {pdf_path}")
        data_dir = PROJECT_ROOT / "data"
        if data_dir.exists():
            logger.info("Available files in data/:")
            for f in data_dir.iterdir():
                logger.info(f"  - {f.name}")
        return
    
    logger.info("=" * 80)
    logger.info("PATIENT PDF INGESTION TEST")
    logger.info("=" * 80)
    
    # Initialize ingestion engine
    engine = DataIngestionEngine()
    
    # Ingest patient PDF
    try:
        patient = engine.ingest_patient_pdf(pdf_path, patient_id="patient_002")
    except Exception as e:
        logger.error(f"Ingestion failed: {e}", exc_info=True)
        return
    
    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("INGESTION SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Patient ID: {patient.patient_id}")
    logger.info(f"Pages processed: {len(patient.raw_pages)}")
    logger.info(f"Chunks created: {len(patient.chunks)}")
    logger.info(f"Issues flagged: {len(patient.issues)}")
    
    # Show chunk breakdown by section
    logger.info("\nChunks by section:")
    sections = {}
    for chunk in patient.chunks:
        section = chunk["section"]
        sections[section] = sections.get(section, 0) + 1
    
    for section, count in sorted(sections.items()):
        logger.info(f"  {section}: {count}")
    
    # Export for inspection
    output_dir = PROJECT_ROOT / "output"
    output_dir.mkdir(exist_ok=True)
    output_file = str(output_dir / "patient_002_ingestion.json")
    engine.export_patient_data(patient.patient_id, output_file)
    logger.info(f"\n✓ Full data exported to {output_file}")
    
    # Show sample chunk
    if patient.chunks:
        logger.info("\nSample chunk (first one):")
        chunk = patient.chunks[0]
        logger.info(f"  Page: {chunk['page']}")
        logger.info(f"  Section: {chunk['section']}")
        logger.info(f"  Length: {chunk['length']} chars")
        logger.info(f"  Preview: {chunk['content'][:200]}...")


if __name__ == "__main__":
    main()
