"""
Page extraction cache — read/write JSON cache entries per page.
"""

import json
import logging
from pathlib import Path
from typing import Optional, Dict

logger = logging.getLogger(__name__)


class PageCache:
    def __init__(self, cache_dir: str = "output/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, pdf_path: str, page_num: int) -> Path:
        pdf_name = Path(pdf_path).stem
        return self.cache_dir / f"{pdf_name}_page_{page_num:03d}.json"

    def load(self, pdf_path: str, page_num: int) -> Optional[Dict]:
        p = self._path(pdf_path, page_num)
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception as e:
                logger.warning("Cache load failed page %d: %s", page_num, e)
        return None

    def save(self, pdf_path: str, page_num: int, data: Dict) -> None:
        p = self._path(pdf_path, page_num)
        try:
            p.write_text(json.dumps(data, indent=2))
        except Exception as e:
            logger.warning("Cache save failed page %d: %s", page_num, e)
