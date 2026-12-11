"""Validate data/eval/questions.jsonl and print its distribution.

Usage: python scripts/validate_eval.py [--questions PATH] [--skip-extraits]

Checks the schema of each line, unique ids, known document ids, and that each
excerpt appears on the cited page of data/raw/<doc>.pdf. Exits 1 on any error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_energie.corpus import load_sources
from rag_energie.eval_set import distribution, pdf_page_loader, validate_file

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=ROOT / "data/eval/questions.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/sources.yaml")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--skip-extraits", action="store_true", help="do not read the PDFs (schema only)"
    )
    args = parser.parse_args()

    if not args.questions.exists():
        print(f"No such file: {args.questions}")
        return 1
    known_docs = [s.id for s in load_sources(args.manifest)]
    pages_of = None if args.skip_extraits else pdf_page_loader(args.raw_dir)
    report = validate_file(args.questions, set(known_docs), pages_of)

    n = len(report.questions)
    for name, counts in distribution(report.questions, known_docs).items():
        print(f"\n{name}")
        for key, count in sorted(counts.items()):
            share = f"{count / n:6.1%}" if n else ""
            print(f"  {key:<40} {count:>4} {share}")

    for w in report.warnings:
        print(f"WARNING {w}")
    for e in report.errors:
        print(f"ERROR   {e}")
    status = "OK" if report.ok else "FAILED"
    print(
        f"\n{status}: {n} questions, {len(report.errors)} errors, {len(report.warnings)} warnings"
    )
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
