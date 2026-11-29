from pathlib import Path

import pytest
import requests

from rag_energie import corpus
from rag_energie.corpus import Source, download_source, load_sources

ROOT = Path(__file__).resolve().parents[1]


class FakeResponse:
    def __init__(self, content: bytes, status: int = 200):
        self.content = content
        self.status_code = status
        self.headers = {"content-type": "application/pdf"}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, response: FakeResponse):
        self.response = response
        self.calls = 0

    def get(self, url, timeout):
        self.calls += 1
        return self.response


def make_source(**overrides) -> Source:
    base = dict(
        id="doc", title="t", publisher="p", topic="dpe", doc_type="guide", url="https://x/doc.pdf"
    )
    return Source(**{**base, **overrides})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(corpus.time, "sleep", lambda s: None)


def test_manifest_is_valid():
    sources = load_sources(ROOT / "data/sources.yaml")
    assert len(sources) >= 10
    assert all(s.url.startswith("https://") for s in sources)


def test_download_writes_pdf_and_checksum(tmp_path):
    session = FakeSession(FakeResponse(b"%PDF-1.7 fake"))
    record = download_source(make_source(), tmp_path, session)
    assert record.status == "downloaded"
    assert (tmp_path / "doc.pdf").read_bytes() == b"%PDF-1.7 fake"
    assert record.sha256 and len(record.sha256) == 64


def test_existing_file_is_not_downloaded_again(tmp_path):
    (tmp_path / "doc.pdf").write_bytes(b"%PDF-1.7 cached")
    session = FakeSession(FakeResponse(b"%PDF-1.7 new"))
    record = download_source(make_source(), tmp_path, session)
    assert record.status == "cached"
    assert session.calls == 0


def test_html_page_is_rejected(tmp_path):
    session = FakeSession(FakeResponse(b"<html>moved</html>"))
    record = download_source(make_source(), tmp_path, session)
    assert record.status == "failed"
    assert "Not a PDF" in record.error
    assert not (tmp_path / "doc.pdf").exists()


def test_checksum_mismatch_is_flagged(tmp_path):
    session = FakeSession(FakeResponse(b"%PDF-1.7 changed"))
    record = download_source(make_source(sha256="0" * 64), tmp_path, session)
    assert record.status == "checksum_mismatch"
