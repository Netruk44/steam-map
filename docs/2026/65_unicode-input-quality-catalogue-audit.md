
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# First catalogue Unicode input-quality audit

Completed 2026-11-11. The implemented version-one checks are **report only**. No new quarantines, source changes, segmentation, repacking, embedding, pooling, or map generation was performed. The existing embedding process continued independently.

## Run and population

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/preflight.py \
  --run datasets/2026-mid-refresh/outputs/catalogue-v1 --checks quality
```

The scan checked **7,618,069 primary review occurrences** in **9.2 minutes** (553.1 seconds). Its scope is the full currently eligible source-review bank, including apps outside the map's game/type/content eligibility policy. The existing **72 quarantined review versions** were excluded and remained unchanged; their two quarantine batches were also unchanged. The source stayed at revision 3 throughout the scan.

**30,286 candidates (0.3976%)** were flagged across **16,994 titles/app IDs**. These are review occurrences, not unique texts or confirmed bad sources.

| Signal | Flagged review occurrences |
|---|---:|
| Majority non-word visible graphemes | 30,079 |
| Drawing-dominated review | 22,286 |
| Excessive stacked combining marks | 213 |

Reason counts overlap. An exclusive grouping gives **213 stacked-mark candidates**, **22,286 drawing candidates**, and **7,787 generic non-word-only candidates**. The candidate bank contains **16,348 exact distinct text hashes**, with **13,938 repeated occurrences** beyond the first copy. One identical picture appears **2,387 times** across review IDs, so grouping copied templates is a useful way to review this population.

All four previously investigated sources were flagged: Satisfactory 153423546 and MK11 148675942, 149181560, and 150200501.

## What the initial examples show

1. **Pure or captioned pictures:** The MK11 reviews are clear examples. The drawing detector finds many similar Braille/block pictures, often copied across unrelated games. These are a strong starting group for an eventual conservative exclusion policy, but drawing fraction alone still does not prove every review is disposable.
2. **Exaggerated stacked marks:** The Satisfactory example is caught even though its word-associated grapheme ratio remains high. This confirms why the combining-mark check must be independent of the generic word-content ratio.
3. **Substantive prose plus art:** Shapik: The Quest review 167913500 discusses its hand-drawn point-and-click presentation, music, and related title, then includes decorative material. It lands just above the 50% non-word threshold. Dropping the whole source would discard game-specific evidence.
4. **Useful error reports:** The Spike review 123395144 says it cannot run and pastes a GameMaker error. Separator lines of underscores and hashes push it just above 50% non-word. Desolate Wastes: Vendor Chronicles review 131939185 is a second similar example. Symbol-heavy diagnostic output is not automatically useless evidence about performance or compatibility.
5. **Rating/checklist formats:** Some combined prose/checklist/art reviews, such as Contraband Police: Prologue 134250554, cross the broad threshold. The simple checklist controls passed unit checks, but a full mixed-format review can still be flagged.
6. **Normal prose mixed with exaggerated marks:** The stacked-mark bank also contains reviews with several hundred word-associated characters before or alongside decorated text. For example, `b` review 40675556 has substantial readable prose. Blanket whole-review quarantine would be broader than removing decorative content.

The report deliberately does not assign a per-review good/bad annotation. These cases expose policy questions for discussion, without requiring judgment on all 30,286 rows. They are illustrative observations, not measured precision/recall or catalogue-wide false-positive rates.

## Suggested refinement discussion before quarantine

- Keep the broad majority-nonword condition as a candidate signal, especially near its threshold.
- Distinguish almost-pure pictures/decoration from sources that retain substantial prose. Counting retained prose helps triage, but repeated words and generic prose still do not automatically equal useful information.
- Preserve error reports and structured diagnostic content when they carry relevant evidence; treating long separators specially in the diagnostic ratio deserves a bounded comparison rather than an immediate blanket exception.
- Consider a later derived-text experiment for mixed reviews: remove art blocks or excessive marks while keeping meaningful prose. That needs explicit raw/derived provenance, source-offset mapping, and new embeddings. This audit has not rewritten text or tested normalized embeddings.
- Evaluate the conservative candidate groups and a few representative retained/ambiguous cases before selecting an exact ID/hash quarantine panel. No rule is applied automatically by this version.

## Implementation and incremental use

`input_quality.py` contains the versioned Unicode measurements and rules. `quality_audit.py` reads bounded source batches and stores a separate exact-text-hash cache keyed by policy, implementation, regex, and normalization runtime. It does not write pipeline tables. `quality_report.py` generates standalone HTML evidence with representative extremes, threshold-adjacent cases, and 100 candidates per page.

The first scan evaluated **7,005,868 distinct text bodies** and reused **612,201 review checks** for exact duplicate bodies. The cache file is about **545 MiB**. Reruns rebuild the current report and reuse checks for unchanged text; new/edited text or a changed policy gets reevaluated. No completed-stage flag suppresses new arrivals. The default preflight CLI runs quality and context checks; `--checks quality` omits tokenization, and `--checks context` keeps the previous tokenizer-only scan.

Flags carry the original review ID/hash, app ID, reason codes, measurements, and policy hash. The code uses temporary NFC normalization for measurement only. The report cache is derived data; raw sources are preserved. Partial reports and fresh terminal progress are written on interruption/error; completed per-text checks remain reusable. A concurrent import can require a rerun to refresh earlier IDs; quarantine revalidates every text hash before application.

## Reports and validation

- Main report: `datasets/2026-mid-refresh/outputs/catalogue-v1/input-quality-audit/index.html`.
- All candidate occurrences: `candidates.jsonl` in that report directory, with summary and policy in `summary.json`.
- Curated discussion cases: `13_review-pipeline/outputs/input-quality-catalogue-v1/review-cases.html`.
- Supplemental counts, copied-text grouping, known-case links and validation: `analysis.json` in the same output directory.
- The previous quarantine registry was compared before/after and is byte-for-byte equal as ordered rows. All 30,286 candidate IDs are distinct and their raw-text hashes were checked; all carry the expected policy hash. The source revision is unchanged and the known four examples are present.
- **105 existing regression tests** pass in the map environment. **17 new quality tests** pass in the existing embedding environment. The map environment skips those 17 explicitly because it lacks `regex`; no dependencies were installed.

The scan completed while embedding was live. Its duration is an observation of this run, not an isolated throughput benchmark.

## Version-two follow-up

The generic non-word threshold is now strictly greater than 75%, and separate sanitized mark-stack drafts are available for inspection. See [v2 results and provenance](66_unicode-threshold-and-sanitization-drafts.md). The counts above describe the original >50% audit; no final quarantine policy has been applied.
