# Initial experiment: temporal contamination framework

This branch adds an **elementary, CPU-only** framework to audit text for **temporal leakage** relative to a cutoff year \(T\) (for example, pre-1931 vintage LMs). It is meant to be **testable without retraining** and to support a **prompt-time** deployment path as well as a future **corpus-time** path.

## Research questions (pilot)

1. **Correctness:** On **synthetic** documents with known leak types, does the pipeline assign the intended **reject reasons**?
2. **Sensitivity / specificity (small manual audit):** On a stratified sample (including documents flagged `near_cutoff_manual_review`), how often are rejections **obviously correct** vs false positives (e.g. fiction mentioning a future year)?
3. **Prompt-level A/B (optional, frozen model):** For the same question and **same** Talkie weights, does inserting a **cleaned** vs **dirty** passage in the prompt change answers in the expected direction (fewer post-\(T\) factual anchors)?

## Pipeline layers (implementation)

| Layer | Intent |
|--------|--------|
| Metadata | Reject when `publication_date.year > T`. |
| Structural | Strip common editor / transcriber prefixes and bracketed notes. |
| Forward reference | Flag heuristic “hindsight” phrases and explicit calendar years **>** `T`. |
| Cross-corpus | Optional Jaccard overlap of word shingles (and optional char *n*-grams) vs a user-supplied **post-\(T\)** reference JSONL. |
| Audit | Optional `near_cutoff_manual_review` for manual QA near the boundary. |

## Procedure

### Phase A — Automated (always)

1. Install the package (`uv sync` or `pip install -e ".[dev]"`).
2. Run tests: `uv run pytest` (from repo root).
3. Run audit on bundled fixtures:

```bash
uv run talkie contam audit \
  --input tests/fixtures/sample_pre1931.jsonl \
  --output /tmp/audit.jsonl \
  --cutoff-year 1930 \
  --future-corpus tests/fixtures/sample_post1931_future.jsonl \
  --future-threshold 0.25 \
  --near-cutoff-window-years 5
```

4. Inspect `/tmp/audit.jsonl`: each line has `accepted`, `reasons` (codes + details), and optional `near_cutoff_manual_review`.

### Phase B — Manual audit (small *n*)

1. Take 20–50 rows with `near_cutoff_manual_review: true` and 20–50 random accepted rows.
2. Label “clear leak / unclear / clean” **without** looking at model output.
3. Summarize precision of rejections (when the pipeline fires, were we glad?) and note systematic false positives to tune rules.

### Phase C — Frozen-model A/B (optional)

1. Pick one **dirty** passage (leaky year or retrospective phrasing) and run `clean_prompt_context` (or the corpus cleaner) to produce a **cleaned** variant.
2. Build two prompts that differ only in that passage; call `Talkie.generate` / `chat` with identical decoding settings.
3. Compare outcomes (human readout or simple string checks). **Claim:** effect of **context sanitation** at inference, **not** a counterfactual about re-pretraining.

## Limitations (explicit)

- Heuristic rules will **false positive** on deliberate fiction, counterfactuals, or legitimate discussion of future dates.
- N-gram overlap **misses** heavy paraphrase; stronger methods (perplexity, completion probes) need a loaded LM and are out of scope for default CI here.
- This does **not** prove a cleaner **pretraining** run without actually retraining.

## Fixtures

See `tests/fixtures/*.jsonl`: minimal positive/negative cases for pytest and for manual inspection.
