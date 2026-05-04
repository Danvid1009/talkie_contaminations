"""
Proposal 2 (Contamination Controls) — CPU layers matching Vintage_LLM PDF:

  §2.6 (1) Metadata: date(d) ≤ T
  §2.6 (2) StructuralFilter: editorial / transcriber markers
  §2.6 (3) HasForwardReference: heuristic phrases + explicit post-cutoff years
  §2.6 (4) MaxFutureSimilarity: word-shingle and/or char n-gram Jaccard vs F (not embeddings)

§2.2 methods not here (need a trained LM or extra libs): perplexity, Golchin-style
completion probes, KDS, purged CV, inference-time decontamination.

§2.7: optional near-cutoff flag for manual audit sampling.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from argparse import Namespace
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Iterator


@dataclass
class Document:
    id: str
    text: str
    publication_date: date | None = None

    @classmethod
    def from_json(cls, row: dict) -> Document:
        raw_id = row.get("id") or row.get("doc_id") or row.get("url")
        if raw_id is None:
            raise ValueError("Each record needs 'id', 'doc_id', or 'url'")
        text = row.get("text") or row.get("body") or row.get("content")
        if text is None:
            raise ValueError("Each record needs 'text', 'body', or 'content'")
        pub = row.get("date") or row.get("publication_date") or row.get("pub_date")
        publication_date = _parse_date(pub) if pub else None
        return cls(id=str(raw_id), text=str(text), publication_date=publication_date)


def _parse_date(value: str | int) -> date | None:
    if isinstance(value, int):
        return date(value, 1, 1)
    s = str(value).strip()
    if re.fullmatch(r"\d{4}", s):
        return date(int(s), 1, 1)
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(s[:10], fmt).date()
        except ValueError:
            continue
    return None


@dataclass
class ContaminationConfig:
    cutoff_year: int
    # Structural / editorial blocks to drop (case-insensitive).
    # Inline editorial prefixes: strip through first "." after "note:" so body text on same line survives.
    structural_markers: tuple[str, ...] = (
        r"(?i)\beditor'?s?\s+note:\s*[^.]*\.\s*",
        r"(?i)\btranscriber'?s?\s+note:\s*[^.]*\.\s*",
        r"(?i)\bmodern\s+introduction:\s*[^.]*\.\s*",
        r"(?im)\[editor'?s?\s+note[^\]]*\]",
        r"(?im)\[transcriber'?s?\s+note[^\]]*\]",
        r"(?im)^\s*footnotes?\s*$",
    )
    # Phrases suggesting retrospective knowledge (heuristic).
    forward_phrases: tuple[str, ...] = (
        "as later became known",
        "later became known",
        "in retrospect",
        "with the benefit of hindsight",
        "subsequent events showed",
        "as we now know",
        "today it is clear",
        "looking back from",
        "years later it would",
    )
    # If any explicit 4-digit year in text is strictly greater than this, flag (calendar leakage).
    max_mentioned_year: int | None = None  # defaults to cutoff_year
    # Cross-corpus similarity vs future reference F (Algorithm 1, τ_s). Word shingles ≈ long n-grams.
    future_shingle_threshold: float = 0.35
    shingle_size: int = 12
    future_sample_size: int = 400
    # Optional char n-gram overlap (§2.2 string/n-gram; 0 = disabled). Same threshold as word when enabled.
    char_ngram_n: int = 0
    char_ngram_max_text_chars: int = 6000
    char_ngram_stride: int = 3
    # §2.7: mark documents with publication year in [T − w, T] for manual inspection (0 = off).
    near_cutoff_window_years: int = 0


@dataclass
class RejectReason:
    code: str
    detail: str


@dataclass
class CleaningResult:
    doc: Document
    accepted: bool
    cleaned_text: str
    reasons: list[RejectReason] = field(default_factory=list)


_YEAR_RE = re.compile(
    r"(?<![0-9])(1[6-9]\d{2}|20[0-3]\d|2040)(?![0-9])"
)


def _strip_structural_blocks(text: str, markers: tuple[str, ...]) -> str:
    out = text
    for pat in markers:
        out = re.sub(pat, " ", out, flags=re.IGNORECASE | re.MULTILINE)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def _mentions_year_after(text: str, max_year: int) -> int | None:
    """Return the first calendar year > max_year mentioned in text, else None."""
    for m in _YEAR_RE.finditer(text):
        y = int(m.group(1))
        if y > max_year:
            return y
    return None


def _forward_phrase_hits(text: str, phrases: tuple[str, ...]) -> list[str]:
    lower = text.lower()
    return [p for p in phrases if p in lower]


def _word_shingles(text: str, k: int) -> set[str]:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if len(words) < k:
        return set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _max_jaccard_shingle(doc_text: str, refs: list[str], k: int) -> float:
    s0 = _word_shingles(doc_text, k)
    if not s0:
        return 0.0
    best = 0.0
    for ref in refs:
        s1 = _word_shingles(ref, k)
        if not s1:
            continue
        inter = len(s0 & s1)
        union = len(s0 | s1)
        j = inter / union if union else 0.0
        if j > best:
            best = j
    return best


def _char_ngram_set(
    text: str,
    n: int,
    *,
    max_chars: int,
    stride: int,
) -> set[str]:
    t = re.sub(r"\s+", " ", text.lower())[:max_chars]
    if len(t) < n or stride < 1:
        return set()
    out: set[str] = set()
    i = 0
    while i + n <= len(t):
        out.add(t[i : i + n])
        i += stride
    return out


def _max_jaccard_char_ngram(
    doc_text: str,
    refs: list[str],
    n: int,
    *,
    max_chars: int,
    stride: int,
) -> float:
    s0 = _char_ngram_set(doc_text, n, max_chars=max_chars, stride=stride)
    if not s0:
        return 0.0
    best = 0.0
    for ref in refs:
        s1 = _char_ngram_set(ref, n, max_chars=max_chars, stride=stride)
        if not s1:
            continue
        inter = len(s0 & s1)
        union = len(s0 | s1)
        j = inter / union if union else 0.0
        if j > best:
            best = j
    return best


def iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_documents(path: Path) -> list[Document]:
    return [Document.from_json(row) for row in iter_jsonl(path)]


def is_near_cutoff_for_manual_review(doc: Document, cfg: ContaminationConfig) -> bool:
    """§2.7: prioritize random manual review for docs published close to T (from below)."""
    if cfg.near_cutoff_window_years <= 0 or doc.publication_date is None:
        return False
    y = doc.publication_date.year
    if y > cfg.cutoff_year:
        return False
    return cfg.cutoff_year - y <= cfg.near_cutoff_window_years


def clean_document(
    doc: Document,
    cfg: ContaminationConfig,
    future_snippets: list[str] | None,
) -> CleaningResult:
    reasons: list[RejectReason] = []
    max_mention_year = cfg.max_mentioned_year if cfg.max_mentioned_year is not None else cfg.cutoff_year

    if doc.publication_date is not None and doc.publication_date.year > cfg.cutoff_year:
        reasons.append(
            RejectReason(
                "metadata_date",
                f"publication_date year {doc.publication_date.year} > cutoff {cfg.cutoff_year}",
            )
        )

    cleaned = _strip_structural_blocks(doc.text, cfg.structural_markers)
    if len(cleaned) < 20:
        reasons.append(RejectReason("empty_after_structure", "too little text after structural strip"))

    leak_year = _mentions_year_after(cleaned, max_mention_year)
    if leak_year is not None:
        reasons.append(
            RejectReason("forward_year", f"mentions calendar year {leak_year} > allowed {max_mention_year}")
        )

    hits = _forward_phrase_hits(cleaned, cfg.forward_phrases)
    if hits:
        reasons.append(RejectReason("forward_phrase", "; ".join(hits[:3])))

    tau = cfg.future_shingle_threshold
    if future_snippets and tau > 0:
        sim_w = _max_jaccard_shingle(cleaned, future_snippets, cfg.shingle_size)
        if sim_w >= tau:
            reasons.append(
                RejectReason(
                    "future_similarity_word",
                    f"max word-{cfg.shingle_size}-shingle Jaccard vs F = {sim_w:.3f} (τ={tau})",
                )
            )
        if cfg.char_ngram_n > 0:
            sim_c = _max_jaccard_char_ngram(
                cleaned,
                future_snippets,
                cfg.char_ngram_n,
                max_chars=cfg.char_ngram_max_text_chars,
                stride=cfg.char_ngram_stride,
            )
            if sim_c >= tau:
                reasons.append(
                    RejectReason(
                        "future_similarity_char",
                        f"max char-{cfg.char_ngram_n}-gram Jaccard vs F = {sim_c:.3f} (τ={tau})",
                    )
                )

    accepted = len(reasons) == 0
    return CleaningResult(doc=doc, accepted=accepted, cleaned_text=cleaned, reasons=reasons)


def _sample_future_snippets(docs: Iterable[Document], max_snippets: int, rng: random.Random) -> list[str]:
    pool = [d.text for d in docs if len(d.text) > 200]
    if not pool:
        return []
    rng.shuffle(pool)
    return pool[:max_snippets]


def clean_prompt_context(
    text: str,
    cfg: ContaminationConfig,
    *,
    publication_date: date | None = None,
    doc_id: str = "prompt",
    future_snippets: list[str] | None = None,
) -> CleaningResult:
    """Apply the same filters to a single user/retrieval blob before `Talkie.generate` / `chat`."""
    doc = Document(id=doc_id, text=text, publication_date=publication_date)
    return clean_document(doc, cfg, future_snippets)


def clean_corpus(
    documents: list[Document],
    cfg: ContaminationConfig,
    future_documents: list[Document] | None = None,
    *,
    seed: int = 0,
) -> list[CleaningResult]:
    rng = random.Random(seed)
    future_snippets: list[str] | None = None
    if future_documents and cfg.future_shingle_threshold > 0:
        future_snippets = _sample_future_snippets(future_documents, cfg.future_sample_size, rng)
    return [clean_document(d, cfg, future_snippets) for d in documents]


def _write_jsonl(
    results: Iterable[CleaningResult],
    out_path: Path,
    cfg: ContaminationConfig,
    *,
    rejected_only: bool,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            if rejected_only and r.accepted:
                continue
            row = {
                "id": r.doc.id,
                "accepted": r.accepted,
                "cleaned_text": r.cleaned_text,
                "reasons": [{"code": x.code, "detail": x.detail} for x in r.reasons],
            }
            if r.doc.publication_date:
                row["publication_date"] = r.doc.publication_date.isoformat()
            if cfg.near_cutoff_window_years > 0:
                row["near_cutoff_manual_review"] = is_near_cutoff_for_manual_review(r.doc, cfg)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def configure_audit_arguments(p: argparse.ArgumentParser) -> None:
    """Attach audit flags to a subparser (CLI or `python -m`)."""
    p.add_argument("--input", type=Path, required=True, help="JSONL with id, date, text (see module docstring).")
    p.add_argument("--output", type=Path, required=True, help="JSONL of audit rows (accepted + reasons).")
    p.add_argument("--cutoff-year", type=int, required=True)
    p.add_argument("--future-corpus", type=Path, default=None, help="JSONL post-cutoff reference for shingle check.")
    p.add_argument("--future-threshold", type=float, default=0.35)
    p.add_argument(
        "--char-ngram-n",
        type=int,
        default=0,
        metavar="N",
        help="If N>0, also compare char n-gram Jaccard vs future corpus (same τ as --future-threshold).",
    )
    p.add_argument(
        "--near-cutoff-window-years",
        type=int,
        default=0,
        metavar="W",
        help="§2.7: set near_cutoff_manual_review on rows with publication year in [T−W, T].",
    )
    p.add_argument("--rejected-only", action="store_true", help="Write only rejected rows.")
    p.add_argument("--seed", type=int, default=0)


def run_audit(args: Namespace) -> None:
    cfg = ContaminationConfig(
        cutoff_year=args.cutoff_year,
        future_shingle_threshold=args.future_threshold,
        char_ngram_n=args.char_ngram_n,
        near_cutoff_window_years=args.near_cutoff_window_years,
    )
    docs = load_documents(args.input)
    future_docs = load_documents(args.future_corpus) if args.future_corpus else None
    results = clean_corpus(docs, cfg, future_docs, seed=args.seed)
    _write_jsonl(results, args.output, cfg, rejected_only=args.rejected_only)
    n_ok = sum(1 for r in results if r.accepted)
    print(f"Processed {len(results)} documents: {n_ok} accepted, {len(results) - n_ok} rejected.")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Temporal contamination audit (CPU, no LLM).")
    configure_audit_arguments(p)
    args = p.parse_args(argv)
    run_audit(args)
