"""Download the corpus listed in data/sources.yaml into data/raw/.

Usage: python scripts/download_corpus.py [--force] [--allow-missing]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from rag_energie.corpus import download_corpus, load_sources

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/sources.yaml")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--lock", type=Path, default=ROOT / "data/corpus.lock.json")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    parser.add_argument(
        "--allow-missing", action="store_true", help="exit 0 even if some downloads fail"
    )
    args = parser.parse_args()

    sources = load_sources(args.manifest)
    records = download_corpus(sources, args.out_dir, args.lock, force=args.force)

    for r in records:
        detail = r.error or f"{r.size_bytes:,} bytes"
        print(f"[{r.status:>17}] {r.id}: {detail}")
    counts = Counter(r.status for r in records)
    print(f"\n{dict(counts)} -> lock file: {args.lock}")

    problems = counts["failed"] + counts["checksum_mismatch"]
    return 0 if problems == 0 or args.allow_missing else 1


if __name__ == "__main__":
    sys.exit(main())
