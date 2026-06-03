"""
Image saver — crops visual element regions from PDF pages and saves PNGs.

Called during Pass 2 for any page where Vision identifies visual elements.

Produces two types of images per flagged page:
  - Cropped region:  patient_002_page_029_ecg_strip_0.png
  - Full page:       patient_002_page_029_full.png

Paths are stored in page_data and carried through to the compiler.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from pdf2image import convert_from_path
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class SavedImages:
    page_num: int
    full_page_path: Optional[str] = None          # always saved if any visual element exists
    crops: List[Dict] = field(default_factory=list)  # [{path, type, description, clinical_relevance, extractable}]


def save_page_images(
    pdf_path: str,
    page_num: int,
    visual_elements: List[Dict],
    patient_id: str,
    images_dir: str = "output/images",
    dpi: int = 150,
) -> SavedImages:
    """
    Save full page PNG and cropped regions for visual elements.

    Only saves crops for elements where extractable=false — those are the ones
    the clinician needs to see. Extractable=true elements are already in text.

    Args:
        pdf_path:         Path to source PDF
        page_num:         0-indexed page number
        visual_elements:  List of visual element dicts from Vision response
        patient_id:       Used in filename prefix
        images_dir:       Output directory for images
        dpi:              Render resolution (150 is good quality, low memory)

    Returns:
        SavedImages with paths to saved files
    """
    result = SavedImages(page_num=page_num)

    # Only process pages that have at least one unextractable visual element
    unextractable = [el for el in visual_elements if not el.get("extractable", True)]
    if not unextractable:
        logger.debug("image_saver: page %d — all visuals extractable, skipping image save", page_num)
        return result

    out = Path(images_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Convert page to image only when needed
    try:
        images = convert_from_path(
            pdf_path, dpi=dpi,
            first_page=page_num + 1,
            last_page=page_num + 1,
        )
        if not images:
            logger.warning("image_saver: page %d — no image rendered", page_num)
            return result
        page_img = images[0]
        del images
    except Exception as e:
        logger.error("image_saver: page %d — render failed: %s", page_num, e)
        return result

    img_w, img_h = page_img.size

    # Save full page — only reaches here if at least one element is unextractable
    full_path = out / f"{patient_id}_page_{page_num:03d}_full.png"
    try:
        page_img.save(str(full_path), format="PNG", optimize=True)
        result.full_page_path = str(full_path)
        logger.info("image_saver: page %d full page saved → %s", page_num, full_path.name)
    except Exception as e:
        logger.error("image_saver: page %d — full page save failed: %s", page_num, e)

    # Crop only unextractable elements — extractable ones are already in text
    for idx, el in enumerate(unextractable):
        bbox = el.get("bbox", {})
        el_type = el.get("type", "visual")
        description = el.get("description", "")
        clinical_relevance = el.get("clinical_relevance", "low")
        extractable = False  # guaranteed by unextractable list

        if not bbox:
            logger.debug("image_saver: page %d element %d — no bbox, skipping crop", page_num, idx)
            continue

        try:
            x = int(bbox.get("x", 0) * img_w)
            y = int(bbox.get("y", 0) * img_h)
            w = int(bbox.get("w", 1) * img_w)
            h = int(bbox.get("h", 1) * img_h)

            # Clamp to image bounds
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)

            if x2 <= x1 or y2 <= y1:
                logger.warning("image_saver: page %d element %d — invalid bbox after clamp", page_num, idx)
                continue

            crop = page_img.crop((x1, y1, x2, y2))
            safe_type = el_type.replace(" ", "_").replace("/", "_")
            crop_path = out / f"{patient_id}_page_{page_num:03d}_{safe_type}_{idx}.png"
            crop.save(str(crop_path), format="PNG", optimize=True)

            result.crops.append({
                "path":               str(crop_path),
                "type":               el_type,
                "description":        description,
                "clinical_relevance": clinical_relevance,
                "extractable":        extractable,
                "bbox":               bbox,
            })

            logger.info(
                "image_saver: page %d crop saved → %s (relevance=%s)",
                page_num, crop_path.name, clinical_relevance
            )

        except Exception as e:
            logger.error("image_saver: page %d element %d crop failed: %s", page_num, idx, e)

    del page_img
    return result
