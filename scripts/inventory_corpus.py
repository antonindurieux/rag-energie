"""Write data/interim/inventory.csv: pages and extractable text per document."""

from __future__ import annotations

from pathlib import Path

from rag_energie.inventory import inventory_dir

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    rows = inventory_dir(ROOT / "data/raw", ROOT / "data/interim/inventory.csv")
    total_pages = sum(r["pages"] for r in rows)
    print(f"{len(rows)} documents, {total_pages} pages")
    for r in rows:
        flag = "  <- check: many low-text pages" if r["low_text_share"] > 0.3 else ""
        print(f"{r['id']:<40} {r['pages']:>4} p. {r['chars']:>9,} chars{flag}")


if __name__ == "__main__":
    main()
