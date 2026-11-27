
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Proposal: decoration and non-word diagnostics before embedding

Status: proposal and bounded report-only checks, 2026-11-11. No production policy, quarantine, source, segmentation, page, vector, or map was changed. No inference weights were loaded.

## Problem and current behavior

`preflight.py` currently reports whole inputs above the embedding context limit and zero-token inputs. It does not report excessive Unicode decoration or drawing-dominated inputs that fit the context. `audit_context_risks.py` already measures combining-mark and Braille fractions, but only for sources selected by the context-risk report.

Satisfactory review 153423546 fits the context while receiving 40.32% of its game's source-token pooling weight. Most of its characters are combining marks. Mortal Kombat 11 has three standalone Braille-art reviews totaling 38.86% of its weight. Both are source quality issues that occur before pooling and projection, and neither requires an LLM to identify as a candidate.

## Three independent diagnostics

Use a union of signals, with separate reason codes and measurements:

| Reason | Candidate condition, all listed criteria required | Purpose |
|---|---|---|
| `stacked_combining_marks` | At least 100 combining marks, at least 50% of characters are marks, and a consecutive mark run of at least 8 | Catch exaggerated marks layered onto otherwise ordinary letters |
| `drawing_dominated_review` | At least 100 characters from Braille/box-drawing/block ranges, at least 75% of non-whitespace characters from those ranges, and at least four nonempty lines | Catch grid pictures and distinguish their encoding from stacked decoration |
| `nonword_dominated_review` | At least 40 non-whitespace grapheme clusters, more than 50% not associated with Unicode letters/numbers | General candidate flag for emoji/symbol/punctuation-heavy material, including some ASCII art |

These are starting thresholds, not a deployed classifier or catalogue-wide calibration. The generic majority-nonword condition should be diagnostic evidence, not sufficient proof by itself that a source is useless. Genuine Braille writing, equations, code, and mixed prose/art need consideration in the report-only audit. Character-block membership alone cannot distinguish all Braille writing from pictures.

For measurements, normalize a temporary copy to NFC. Preserve raw database text and its exact hash. NFC does not remove the exaggerated mark stacks. Unicode normalization may also change individual codepoint counts, so diagnostics must identify whether a count is raw or normalized.

For the word-content ratio, count user-perceived characters (grapheme clusters), not bytes or tokenizer pieces. A cluster containing a Unicode letter or number counts as word-associated, including ordinary attached marks; pictographic, flag, and keycap emoji remain non-word. Ignore whitespace in the denominator. This preserves accented/decomposed text and non-Latin scripts while preventing multi-codepoint emoji sequences from being counted as several independent symbols. It also means decorated letters can still pass the generic ratio; the stacked-mark signal is deliberately independent.

Keep both codepoint and grapheme measurements, along with token count when available. No single ratio measures semantic information.

## Bounded check

A report-only prototype scanned 2,065 distinct reviews from the existing Satisfactory/factory-game/MK11 and Stanley Parable diagnostic artifacts. It flagged exactly four distinct reviews:

- Satisfactory 153423546: stacked combining marks.
- MK11 148675942 and 149181560: drawing-dominated and non-word-dominated; zero word-associated graphemes.
- MK11 150200501: drawing-dominated and non-word-dominated; about 5% word-associated graphemes, including its brief caption.

Ten synthetic controls were also exercised. Ordinary accented Latin, decomposed accents, Devanagari, vowel-marked Arabic, CJK, checklist formatting, prose containing emoji, and a short three-emoji reaction were not flagged. Large emoji grids and keycap-emoji grids were flagged by the generic rule. The short-reaction minimum is a conservative starting choice, not a guarantee that small sources cannot cause weight problems; token inflation and game-level contribution should also appear in the audit.

This is a known diagnostic panel, not a random sample, held-out validation set, precision estimate, or proof of safety for all writing systems. The controls are illustrative strings, not a multilingual benchmark.

Artifacts: `13_review-pipeline/outputs/unicode-policy-proposal-v1/audit_panel.py` and `bounded-diagnostics.json`. Reproduce with the existing `02_embeddingdataset/.venv/bin/python`; it uses the already installed `regex` package for Unicode graphemes. The JSON includes candidate thresholds, normalized measurements, reasons, source text, and controls. The script does not open or write the production database.

## Suggested integration

1. Extend preflight with a separate input-quality JSONL report, rather than folding these sources silently into the old context-risk manifest. Each item should carry the review ID, exact raw-text SHA-256, app ID, reason codes, measurements, policy version, and thresholds. Existing context checks continue separately.
2. Run a report-only catalogue audit. Summarize counts by reason, affected games, source tokens, largest individual pooling weights, borderline cases, and a small representative evidence panel. This should support a policy discussion, not individual annotation of every flagged review. Mixed prose/art and legitimate non-Latin/Braille sources should be visible in that panel.
3. Apply an agreed conservative exclusion rule through the existing reversible `quarantine.py` mechanism. Preserve raw text, diagnostics, attempts, and vectors; do not silently rewrite sources or remove reviews from the fetched database. Broad non-word candidates can remain report-only when the evidence is ambiguous.
4. Make subsequent quality checks incremental by review ID, raw-text hash, and policy version. Check newly imported/edited reviews and audit old sources once. A changed text or changed policy must be reevaluated; a dataset-level completed flag must not suppress checks for new arrivals.

Existing quarantine decisions match an exact text hash, so a changed review body becomes eligible again. Keep the input-quality policy/version in the evidence manifest even though the existing quarantine registry ultimately stores explicit review ID/hash decisions.

Applying quarantine invalidates affected games' packed pages and pooled profiles. Since removing a source changes deterministic shuffled page composition, rebuilding can require several new page embeddings for each affected game, not merely deletion of the single offending page. Existing content-addressed vectors remain reusable whenever the rebuilt rendered page text matches. Coordinate changes remain part of the normal later export.

A later normalization experiment could preserve the factory sentence while removing its decoration, or remove art blocks while retaining substantive prose. That requires explicit derived-text provenance and source-offset mapping plus new embeddings; stripping marks globally would alter legitimate writing. It should be evaluated separately from the simpler reversible quarantine experiment.

This proposal does not catch all low-information text. Repeated plain words, copied recipes, generic checklist spam, and other letter-heavy off-topic material need separate diagnostics. More segmentation alone does not remove their total token weight.

## Implementation follow-up

The report-only checks are implemented and the first catalogue scan is complete. See [the catalogue audit](65_unicode-input-quality-catalogue-audit.md) for the 30,286 candidates, preserved quarantine state, and concrete mixed-content/error-log cases to discuss before any exclusion policy is applied. The candidate thresholds above remain unchanged; no automatic quarantine was added.

## Version-two follow-up

The generic non-word threshold is now strictly greater than 75%, and separate sanitized mark-stack drafts are available for inspection. See [v2 results and provenance](66_unicode-threshold-and-sanitization-drafts.md). The counts above describe the original >50% audit; no final quarantine policy has been applied.
