import json

import pytest
from pydantic import ValidationError

from rag_energie.eval_set import (
    Passage,
    Question,
    check_passage,
    distribution,
    normalize,
    validate_file,
)

# Fake corpus: doc id -> pages as pypdf would return them (before normalisation).
FAKE_PAGES = {
    "doc-a": [
        "Page de garde",
        "Le seuil de la classe G est fixé à 420 kWh/m².an d’énergie\nprimaire.",
        "Suite du texte sans rapport.",
    ],
    "doc-b": [
        "Les assujettis déclarent leurs consom-\nmations sur la plateforme avant le 30 septembre."
    ],
}
KNOWN_DOCS = set(FAKE_PAGES) | {"doc-jamais-cite"}


def pages_of(doc_id: str) -> list[str]:
    return [normalize(p) for p in FAKE_PAGES[doc_id]]


def make_question(**overrides) -> dict:
    base = {
        "id": "q001",
        "question": "Question factice sur le seuil de la classe G ?",
        "reponse_attendue": "420 kWh/m².an (réponse factice)",
        "passages": [{"doc": "doc-a", "page": 2, "extrait": "fixé à 420 kWh/m².an"}],
        "type": "chiffree",
        "repondable": True,
        "difficulte": "facile",
        "origine": "manuelle",
        "split": "dev",
    }
    return {**base, **overrides}


def unanswerable(**overrides) -> dict:
    base = {
        "id": "q900",
        "question": "Question factice hors corpus sur la RE2020 ?",
        "reponse_attendue": None,
        "passages": [],
        "type": "factuelle",
        "repondable": False,
    }
    return make_question(**{**base, **overrides})


def write_jsonl(path, rows) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")


# --- schema --------------------------------------------------------------------


def test_valid_questions_parse():
    Question.model_validate(make_question())
    Question.model_validate(unanswerable())


@pytest.mark.parametrize(
    "overrides",
    [
        {"passages": []},  # answerable without evidence
        {"reponse_attendue": None},
        {"reponse_attendue": "  "},
        {"type": "inconnu"},
        {"split": "train"},
        {"repondable": "oui"},  # must be a JSON boolean
        {"id": "Q 1"},
        {"auteur": "x"},  # unknown field, probably a typo
        {"type": "multi_documents"},  # only one document cited
    ],
)
def test_invalid_answerable_question(overrides):
    with pytest.raises(ValidationError):
        Question.model_validate(make_question(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"reponse_attendue": "quelque chose"},
        {"passages": [{"doc": "doc-a", "page": 2, "extrait": "fixé à 420 kWh/m².an"}]},
    ],
)
def test_unanswerable_question_has_no_answer_nor_passage(overrides):
    with pytest.raises(ValidationError):
        Question.model_validate(unanswerable(**overrides))


def test_multi_documents_needs_two_documents():
    q = Question.model_validate(
        make_question(
            type="multi_documents",
            passages=[
                {"doc": "doc-a", "page": 2, "extrait": "fixé à 420 kWh/m².an"},
                {"doc": "doc-b", "page": 1, "extrait": "avant le 30 septembre"},
            ],
        )
    )
    assert q.docs == {"doc-a", "doc-b"}


# --- normalisation and excerpts ------------------------------------------------


def test_normalize_absorbs_pdf_artefacts():
    assert normalize("d’énergie\nprimaire") == normalize("d'énergie  primaire")
    assert normalize("consom-\nmations") == normalize("consommations")
    assert normalize("l a  performance") == normalize("la performance")  # nbsp, spaces
    assert normalize("« Éco Énergie »") == normalize('"éco énergie"')
    assert normalize("ﬁxé") == normalize("fixé")  # ligature


def passage(doc="doc-a", page=2, extrait="fixé à 420 kWh/m².an") -> Passage:
    return Passage(doc=doc, page=page, extrait=extrait)


def test_excerpt_found_despite_apostrophe_and_line_break():
    assert check_passage(passage(extrait="kWh/m².an d'énergie primaire"), pages_of("doc-a")) is None
    assert check_passage(passage("doc-b", 1, "leurs consommations sur"), pages_of("doc-b")) is None


def test_excerpt_spanning_two_pages_is_accepted():
    assert (
        check_passage(passage(page=2, extrait="primaire. Suite du texte"), pages_of("doc-a"))
        is None
    )


def test_excerpt_on_wrong_page_says_where_it_is():
    msg = check_passage(passage(page=3), pages_of("doc-a"))
    assert "found on page(s) [2]" in msg


def test_missing_excerpt_and_page_out_of_range():
    assert "not found" in check_passage(passage(extrait="seuil de 330 kWh"), pages_of("doc-a"))
    assert "> 3 pages" in check_passage(passage(page=9), pages_of("doc-a"))


# --- whole file ----------------------------------------------------------------


def test_valid_file(tmp_path):
    path = tmp_path / "questions.jsonl"
    write_jsonl(path, [make_question(), unanswerable(split="test")])
    report = validate_file(path, KNOWN_DOCS, pages_of)
    assert report.ok, report.errors
    assert len(report.questions) == 2


def test_file_level_errors(tmp_path):
    path = tmp_path / "questions.jsonl"
    rows = [
        make_question(),
        make_question(question="Autre question factice, même id ?"),  # duplicate id
        make_question(id="q002", passages=[{"doc": "doc-x", "page": 1, "extrait": "0123456789"}]),
        make_question(
            id="q003", passages=[{"doc": "doc-a", "page": 2, "extrait": "absent du texte"}]
        ),
        {"id": "q004"},  # schema error
    ]
    write_jsonl(path, rows)
    report = validate_file(path, KNOWN_DOCS, pages_of)
    text = "\n".join(report.errors)
    assert "q001: id used 2 times" in text
    assert "q002: passages.0 (doc-x p.1): unknown doc id" in text
    assert "q003: passages.0 (doc-a p.2): excerpt not found" in text
    assert "line 5: question: Field required" in text
    assert any("same question as" in w for w in report.warnings)


def test_skip_excerpt_checks(tmp_path):
    path = tmp_path / "questions.jsonl"
    rows = [make_question(passages=[{"doc": "doc-a", "page": 2, "extrait": "absent du texte"}])]
    write_jsonl(path, rows)
    assert validate_file(path, KNOWN_DOCS, pages_of=None).ok


def test_distribution_lists_uncited_documents():
    questions = [Question.model_validate(make_question()), Question.model_validate(unanswerable())]
    dist = distribution(questions, sorted(KNOWN_DOCS))
    assert dist["doc"]["doc-jamais-cite"] == 0
    assert dist["doc"]["doc-a"] == 1
    assert dist["repondable"] == {"oui": 1, "non": 1}
    assert dist["split x repondable"]["dev / non"] == 1
