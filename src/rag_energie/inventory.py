"""Quick inventory of the raw corpus: pages, extractable text, likely scanned pages."""

from __future__ import annotations

import csv
from pathlib import Path

from pypdf import PdfReader

# A page with fewer extractable characters than this is probably an image (scan)
# or a figure-only page, and will need OCR or a layout-aware parser later.
LOW_TEXT_THRESHOLD = 200


def inventory_pdf(path: Path) -> dict[str, str | int | float]:
    reader = PdfReader(path)
    chars_per_page = [len(page.extract_text() or "") for page in reader.pages]
    n_pages = len(chars_per_page)
    low_text = sum(c < LOW_TEXT_THRESHOLD for c in chars_per_page)
    return {
        "id": path.stem,
        "pages": n_pages,
        "chars": sum(chars_per_page),
        "low_text_pages": low_text,
        "low_text_share": round(low_text / n_pages, 3) if n_pages else 0.0,
    }


def inventory_dir(raw_dir: Path, out_csv: Path) -> list[dict[str, str | int | float]]:
    rows = [inventory_pdf(p) for p in sorted(raw_dir.glob("*.pdf"))]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "pages", "chars", "low_text_pages", "low_text_share"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows
