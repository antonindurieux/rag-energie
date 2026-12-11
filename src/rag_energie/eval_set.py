"""Evaluation set: schema of data/eval/questions.jsonl and its validation.

One JSON object per line. Each passage points to a page of a PDF in data/raw/
(``doc`` is the source id from data/sources.yaml, ``page`` is 1-based, as shown
by a PDF viewer) and quotes an excerpt that must appear in the text that pypdf
extracts from that page, up to the normalisation done by ``normalize``.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pypdf import PdfReader


class TypeQuestion(StrEnum):
    FACTUELLE = "factuelle"  # one fact, stated in one place
    CHIFFREE = "chiffree"  # threshold, deadline, value from a table
    MULTI_DOCUMENTS = "multi_documents"  # needs passages from at least two documents


class Difficulte(StrEnum):
    FACILE = "facile"
    MOYENNE = "moyenne"
    DIFFICILE = "difficile"


class Origine(StrEnum):
    MANUELLE = "manuelle"
    LLM_RELUE = "llm_relue"  # proposed by an LLM, then read and corrected by hand


class Split(StrEnum):
    DEV = "dev"
    TEST = "test"  # held out: not looked at before the final evaluation


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    doc: str = Field(min_length=1, description="source id in data/sources.yaml")
    page: int = Field(ge=1, description="1-based page number in the PDF")
    section: str | None = Field(
        default=None, description="article, question number or heading, for humans"
    )
    extrait: str = Field(min_length=10, description="exact excerpt of the page text")


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    question: str = Field(min_length=10)
    reponse_attendue: str | None = None
    passages: list[Passage] = Field(default_factory=list)
    type: TypeQuestion
    repondable: bool
    difficulte: Difficulte
    origine: Origine
    split: Split
    commentaire: str | None = None

    @model_validator(mode="after")
    def _coherence(self) -> Question:
        if self.repondable:
            if not self.reponse_attendue or not self.reponse_attendue.strip():
                raise ValueError("a repondable question needs a reponse_attendue")
            if not self.passages:
                raise ValueError("a repondable question needs at least one passage")
            if self.type is TypeQuestion.MULTI_DOCUMENTS and len(self.docs) < 2:
                raise ValueError("a multi_documents question needs passages from 2+ documents")
        else:
            if self.reponse_attendue is not None:
                raise ValueError("an unanswerable question must have reponse_attendue = null")
            if self.passages:
                raise ValueError("an unanswerable question must have no passages")
        return self

    @property
    def docs(self) -> set[str]:
        return {p.doc for p in self.passages}


# --- Text normalisation --------------------------------------------------------

_TRANSLATE = str.maketrans(
    {
        "’": "'",  # right single quote (typographic apostrophe)
        "‘": "'",
        "ʼ": "'",
        "“": '"',
        "”": '"',
        "«": '"',  # « »
        "»": '"',
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",  # en dash
        "—": "-",  # em dash
        "−": "-",  # minus sign
        "­": None,  # soft hyphen
        "​": None,  # zero-width space
    }
)
_IGNORED = re.compile(r"[\s-]+")


def normalize(text: str) -> str:
    """Make an excerpt comparable with pypdf output.

    NFKC (ligatures, non-breaking spaces), one form for quotes and dashes, case
    folded, then all whitespace and hyphens removed. Dropping them, rather than
    collapsing them, absorbs the usual pypdf artefacts: words cut at a line break
    ("perfor-\nmance"), missing or extra spaces between words. On excerpts of
    10+ characters the risk of a false match is negligible.
    """
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE).casefold()
    return _IGNORED.sub("", text)


# --- Loading and validation ----------------------------------------------------


@dataclass
class Report:
    questions: list[Question] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def load_questions(path: Path, report: Report) -> list[Question]:
    """Parse the JSONL file; schema errors go to the report with their line number."""
    questions = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            questions.append(Question.model_validate_json(line))
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(x) for x in err["loc"]) or "<question>"
                report.errors.append(f"line {lineno}: {loc}: {err['msg']}")
    return questions


PageLoader = Callable[[str], list[str]]


def pdf_page_loader(raw_dir: Path) -> PageLoader:
    """Return a cached function doc_id -> normalised text of each page."""

    @cache
    def load(doc_id: str) -> list[str]:
        reader = PdfReader(raw_dir / f"{doc_id}.pdf")
        return [normalize(page.extract_text() or "") for page in reader.pages]

    return load


def check_passage(passage: Passage, pages: list[str]) -> str | None:
    """Return an error message, or None if the excerpt is found on its page."""
    n = len(pages)
    if passage.page > n:
        return f"page {passage.page} > {n} pages"
    needle = normalize(passage.extrait)
    i = passage.page - 1
    if needle in pages[i]:
        return None
    if i + 1 < n and needle in pages[i] + pages[i + 1]:
        return None  # excerpt runs over to the next page
    elsewhere = [k + 1 for k, text in enumerate(pages) if needle in text]
    if elsewhere:
        return f"excerpt not on page {passage.page}, found on page(s) {elsewhere}"
    return f"excerpt not found on page {passage.page}: {passage.extrait[:60]!r}"


def validate(
    questions: list[Question],
    known_docs: set[str],
    pages_of: PageLoader | None,
    report: Report,
) -> None:
    """Cross-question checks, and excerpt checks when ``pages_of`` is given."""
    ids = Counter(q.id for q in questions)
    for qid, n in ids.items():
        if n > 1:
            report.errors.append(f"{qid}: id used {n} times")

    seen: dict[str, str] = {}
    for q in questions:
        key = normalize(q.question)
        if key in seen:
            report.warnings.append(f"{q.id}: same question as {seen[key]}")
        seen.setdefault(key, q.id)

        for k, p in enumerate(q.passages):
            where = f"{q.id}: passages.{k} ({p.doc} p.{p.page})"
            if p.doc not in known_docs:
                report.errors.append(f"{where}: unknown doc id")
                continue
            if pages_of is None:
                continue
            try:
                pages = pages_of(p.doc)
            except FileNotFoundError:
                report.errors.append(
                    f"{where}: PDF missing from the raw dir (run `uv run dvc repro`)"
                )
                continue
            if msg := check_passage(p, pages):
                report.errors.append(f"{where}: {msg}")


def validate_file(path: Path, known_docs: set[str], pages_of: PageLoader | None) -> Report:
    """Load ``path`` and run every check. ``pages_of=None`` skips excerpt checks."""
    report = Report()
    report.questions = load_questions(path, report)
    validate(report.questions, known_docs, pages_of, report)
    return report


def distribution(questions: list[Question], known_docs: Iterable[str]) -> dict[str, Counter]:
    """Counts by type, repondable, difficulty, origin, split and cited document.

    Every known document appears in the ``doc`` counter, with 0 if no question
    cites it, so that gaps in coverage are visible.
    """
    docs = Counter({d: 0 for d in known_docs})
    for q in questions:
        docs.update(q.docs)  # a question counts once per document it cites
    return {
        "type": Counter(q.type.value for q in questions),
        "repondable": Counter("oui" if q.repondable else "non" for q in questions),
        "difficulte": Counter(q.difficulte.value for q in questions),
        "origine": Counter(q.origine.value for q in questions),
        "split": Counter(q.split.value for q in questions),
        "split x repondable": Counter(
            f"{q.split.value} / {'oui' if q.repondable else 'non'}" for q in questions
        ),
        "doc": docs,
    }
