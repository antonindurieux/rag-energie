"""Corpus manifest loading and document download."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests
import yaml

USER_AGENT = "rag-energie-corpus/0.1 (research project)"
PDF_MAGIC = b"%PDF-"


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    publisher: str
    topic: str
    doc_type: str
    url: str
    sha256: str | None = None


@dataclass
class DownloadRecord:
    id: str
    url: str
    status: str  # "downloaded" | "cached" | "failed" | "checksum_mismatch"
    path: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    retrieved_at: str | None = None
    error: str | None = None


def load_sources(manifest_path: Path) -> list[Source]:
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    sources = [Source(**entry) for entry in data["sources"]]
    ids = [s.id for s in sources]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate source ids in manifest: {sorted(duplicates)}")
    return sources


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_pdf(
    url: str, session: requests.Session, retries: int = 3, timeout: float = 60.0
) -> bytes:
    """Download a URL and check that the payload is a PDF."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = session.get(url, timeout=timeout)
            response.raise_for_status()
            content = response.content
            if not content.startswith(PDF_MAGIC):
                raise ValueError(
                    f"Not a PDF (content-type={response.headers.get('content-type')!r})"
                )
            return content
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(2**attempt)
    assert last_error is not None
    raise last_error


def download_source(
    source: Source, out_dir: Path, session: requests.Session, force: bool = False
) -> DownloadRecord:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{source.id}.pdf"
    now = datetime.now(UTC).isoformat(timespec="seconds")

    if path.exists() and not force:
        status = "cached"
    else:
        try:
            content = fetch_pdf(source.url, session)
        except Exception as exc:  # noqa: BLE001 - reported in the lock file
            return DownloadRecord(source.id, source.url, "failed", error=str(exc))
        tmp = path.with_suffix(".pdf.part")
        tmp.write_bytes(content)
        tmp.replace(path)
        status = "downloaded"

    digest = sha256_of(path)
    if source.sha256 and digest != source.sha256:
        status = "checksum_mismatch"
    return DownloadRecord(
        id=source.id,
        url=source.url,
        status=status,
        path=str(path),
        sha256=digest,
        size_bytes=path.stat().st_size,
        retrieved_at=now,
    )


def download_corpus(
    sources: list[Source], out_dir: Path, lock_path: Path, force: bool = False
) -> list[DownloadRecord]:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    records = [download_source(s, out_dir, session, force=force) for s in sources]
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps([asdict(r) for r in records], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return records
