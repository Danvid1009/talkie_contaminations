"""Deterministic tests for temporal contamination audit (no model inference)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from talkie.contamination.pipeline import (
    ContaminationConfig,
    Document,
    clean_corpus,
    clean_document,
    clean_prompt_context,
    is_near_cutoff_for_manual_review,
    load_documents,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PRE = FIXTURES / "sample_pre1931.jsonl"
FUTURE = FIXTURES / "sample_post1931_future.jsonl"


def test_metadata_rejects_post_cutoff_publication_year() -> None:
    cfg = ContaminationConfig(cutoff_year=1930, future_shingle_threshold=0.0)
    doc = Document(id="x", text="Short harmless body text here.", publication_date=date(1940, 1, 1))
    r = clean_document(doc, cfg, None)
    assert not r.accepted
    assert any(x.code == "metadata_date" for x in r.reasons)


def test_forward_year_flag() -> None:
    cfg = ContaminationConfig(cutoff_year=1930, future_shingle_threshold=0.0)
    doc = Document(id="x", text="The fair opened in 1960 with much fanfare.", publication_date=date(1925, 1, 1))
    r = clean_document(doc, cfg, None)
    assert not r.accepted
    assert any(x.code == "forward_year" for x in r.reasons)


def test_forward_phrase_flag() -> None:
    cfg = ContaminationConfig(cutoff_year=1930, future_shingle_threshold=0.0)
    doc = Document(
        id="x",
        text="The armistice followed weeks of negotiation. In retrospect the terms were severe.",
        publication_date=date(1920, 1, 1),
    )
    r = clean_document(doc, cfg, None)
    assert not r.accepted
    assert any(x.code == "forward_phrase" for x in r.reasons)


def test_transcriber_strip_then_accept() -> None:
    cfg = ContaminationConfig(cutoff_year=1930, future_shingle_threshold=0.0)
    raw = (
        "Transcriber's note: modern spelling applied. "
        "The treaty negotiations continued through the winter of 1924."
    )
    doc = Document(id="x", text=raw, publication_date=date(1925, 1, 1))
    r = clean_document(doc, cfg, None)
    assert r.accepted
    assert "treaty negotiations" in r.cleaned_text.lower()


def test_future_word_similarity_rejects_duplicate() -> None:
    cfg = ContaminationConfig(cutoff_year=1930, future_shingle_threshold=0.2, shingle_size=8, future_sample_size=50)
    future_docs = load_documents(FUTURE)
    doc = Document(
        id="dup",
        text="The motor carriage has altered the pace of city life. Merchants report brisk trade along the new boulevards.",
        publication_date=date(1928, 1, 1),
    )
    r = clean_document(doc, cfg, [d.text for d in future_docs])
    assert not r.accepted
    assert any(x.code == "future_similarity_word" for x in r.reasons)


def test_clean_corpus_fixture_counts() -> None:
    cfg = ContaminationConfig(cutoff_year=1930, future_shingle_threshold=0.25, future_sample_size=50)
    docs = load_documents(PRE)
    future = load_documents(FUTURE)
    results = clean_corpus(docs, cfg, future, seed=42)
    accepted = sum(1 for r in results if r.accepted)
    assert len(results) == 5
    assert accepted == 2


def test_near_cutoff_manual_review_flag() -> None:
    cfg = ContaminationConfig(cutoff_year=1930, future_shingle_threshold=0.0, near_cutoff_window_years=5)
    near = Document(id="n", text="Council debated tariffs through autumn.", publication_date=date(1929, 6, 1))
    old = Document(id="o", text="Council debated tariffs through autumn.", publication_date=date(1910, 6, 1))
    assert is_near_cutoff_for_manual_review(near, cfg) is True
    assert is_near_cutoff_for_manual_review(old, cfg) is False


def test_clean_prompt_context_matches_clean_document() -> None:
    cfg = ContaminationConfig(cutoff_year=1930, future_shingle_threshold=0.0)
    text = "In retrospect the plan was ambitious."
    a = clean_prompt_context(text, cfg, publication_date=date(1920, 1, 1))
    b = clean_document(Document(id="prompt", text=text, publication_date=date(1920, 1, 1)), cfg, None)
    assert a.accepted == b.accepted
    assert a.cleaned_text == b.cleaned_text


@pytest.mark.parametrize(
    "year,expected_ok",
    [
        (1928, True),
        (1929, True),
        (1930, True),
        (1931, False),
    ],
)
def test_metadata_year_boundary(year: int, expected_ok: bool) -> None:
    cfg = ContaminationConfig(cutoff_year=1930, future_shingle_threshold=0.0)
    doc = Document(id="b", text="Enough clean body text for the pipeline.", publication_date=date(year, 6, 15))
    r = clean_document(doc, cfg, None)
    assert r.accepted == expected_ok
