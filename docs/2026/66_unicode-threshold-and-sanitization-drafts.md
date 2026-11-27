
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Unicode audit v2: >75% non-word threshold and sanitized mark-stack drafts

Completed 2026-11-11. This is a report-only refinement and derived-text preparation step. No quarantine, source review, source segmentation, production page, embedding recipe, vector, or map was changed. Existing embedding continued independently. No new embedding vectors were generated.

## Threshold change

The generic non-word condition is now **strictly greater than 75%**, with the same minimum of 40 non-whitespace grapheme clusters. Exactly 75% is not flagged. The separate drawing rule remains at least 75% drawing characters, and the whole-review stacked-mark detector is unchanged.

A fresh scan checked all **7,618,069 primary reviews**, with the same source/quarantine versions as v1. It took **9.1 minutes** (544.9 seconds), including source/cache work while embedding was live; this is not an isolated benchmark.

| Measure | v1 (>50%) | v2 (>75%) |
|---|---:|---:|
| Distinct review occurrences flagged by any quality rule | 30,286 | **25,831** |
| Generic non-word rule | 30,079 | **25,622** |
| Drawing rule | 22,286 | **22,286** |
| Whole-review excessive-mark rule | 213 | **213** |

Reason counts overlap. The changed condition removes **4,455 review flags (14.7%)** and adds none. The v2 flagged population spans **14,885 app IDs** and is about **0.3391%** of primary reviews. It exactly matches reclassifying the v1 metrics with the stricter threshold.

The previously discussed error report in The Spike, prose-plus-art review in Shapik: The Quest, and mixed prose/checklist/art review in Contraband Police: Prologue are no longer flagged. This is useful evidence of improvement for these cases, not a measured catalogue-wide false-positive rate. High non-word ratios can still occur in meaningful structured content, so candidate reports remain separate from final decisions.

## Automatic mark-stack sanitation drafts

The scan independently detects potentially removable raw runs of **eight or more consecutive Unicode marks**, even when most of the review is ordinary prose and the whole-review quality rules do not flag it.

A removable run of at least eight is still required to identify an affected review. Sanitizer v2 then cleans the long runs **and shorter runs carrying the same U+0334–U+0338 overlay-stroke signature**. The first sanitizer left these shorter decorative stacks behind, including `Ophelì̷̧̺̆̇a`; they are now removed. Eligible marks are restricted to these blocks:

- U+0300–U+036F
- U+1AB0–U+1AFF
- U+1DC0–U+1DFF
- U+FE20–U+FE2F

Every codepoint outside those removals remains verbatim, including whitespace and line breaks. There is no NFC/NFD transformation of the output. Ordinary accents in unrelated runs, script-specific marks outside these blocks, emoji variation selectors, keycap marks, flags and joiners remain untouched. Accents within a long targeted decorative stack may be removed along with its other marks; this is a provisional conservative rule, not a guarantee of semantic fidelity.

The result contains **318 sanitized source drafts**, all distinct source texts. **126** are mixed reviews that do not trigger any whole-review quality flag. One draft becomes empty and is explicitly marked `empty_after_sanitization`; it must not be sent for embedding. There is no automatic quarantine or restoration decision for that source.

Twenty-one of the 213 whole-review stacked-mark candidates have no sanitation draft under this conservative rule. Some use script-specific Thai marks; others have raw stack structures outside the current rule even though normalized measurements trigger the whole-review diagnostic. They remain candidates for discussion; the code does not silently broaden its removal ranges or declare them clean.

## Tokenization checks, not embedding results

Using the frozen Qwen3-Embedding-4B tokenizer without loading model weights:

| Source | Original tokens | First draft | Refined draft |
|---|---:|---:|---:|
| Satisfactory review 153423546 | **4,751** | **10** | **10** |
| `b` review 40675556 (prose plus decoration) | **4,535** | **717** | **322** |
| Blood: Fresh Supply review 152825273 | **1,345** | **215** | **119** |

Satisfactory's draft is exactly:

> I must expand the factory
>
> it calls for me

Across all 318 drafts, the content token total falls from **431,490 to 64,573** (about 85.0% fewer). The first sanitizer produced 97,730 tokens, so the refinement removes another 33,157 tokens. Every draft has fewer content tokens than its source. This is a token-count measurement; no sanitized embedding similarities, game rankings, or maps have been evaluated. The called-out combining marks in `b` and Blood are gone. Ordinary accents and protected or non-matching marks can remain by design. The original eight-mark detection gate is unchanged: the 318 existing raw sources were refreshed directly after checking current hashes and recipe compatibility, without another full scan. Previous drafts and policy identity are archived under the report's `history/` directory. The report records this derivation and the previous classification cache separately rather than claiming a new full-cache population.

## Provenance and possible embedding integration

`sanitized-reviews.jsonl` retains the original raw text/hash, derived text/hash, exact removed codepoint spans, retained raw-to-sanitized spans, before/after metrics, and the policy/implementation/runtime identity. Offset units are Python Unicode codepoints, matching the existing segmentation evidence.

`text_sanitization.project_partition` can project an existing raw-source partition into sanitized coordinates. Boundaries inside removed spans collapse; zero-length derived sections are omitted. The concatenated projected sections must equal the full sanitized text. All available stored partitions in this draft panel were checked for that property.

These are **embedding-input drafts**, not automatic production input replacement. Before production adoption or a bounded embedding comparison:

1. Bind the transform/version to the embedding/packing recipe and the exact raw text hash.
2. Use sanitized token counts for both packing budgets and pooling weights; retaining the raw 4,751-token weight would preserve the original weighting error even after cleaning the text.
3. Repack and re-embed changed page documents. Preserve old vectors as controls/caches; reuse only exactly compatible rendered inputs.
4. Keep raw source offsets and the derived mapping as evidence, and handle empty derived text explicitly.

This step does not strip Unicode pictures, suppress ordinary-word repetition, or remove recipes. Those remain separate candidate-policy questions.

## Run, reports, and tests

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/preflight.py \
  --run datasets/2026-mid-refresh/outputs/catalogue-v1 --checks quality \
  --quality-output datasets/2026-mid-refresh/outputs/catalogue-v1/input-quality-audit-v2
```

The v1 report remains intact in `input-quality-audit/`. The v2 overview is `input-quality-audit-v2/index.html`, and original/derived comparisons are in `input-quality-audit-v2/sanitization/index.html`. New policy/sanitizer identity uses a separate text cache. As before, scans are incremental by exact source text and policy, produce final/error/interruption progress, and apply no exclusions.

`13_review-pipeline/outputs/input-quality-catalogue-v2/analysis.json` contains the threshold comparison, token counts for every draft, and source/mapping validation. The candidate IDs/hashes were verified against v1; all draft hashes, removals, retained text, available partitions, and current source hashes were checked. The existing 72 quarantine rows remained exactly unchanged.

**105 existing regression tests, 20 audit tests, and 8 sanitizer tests passed** across the existing map and embedding environments. The map environment explicitly skips the 28 regex-dependent tests; no dependencies were installed. Tests cover strict >75% boundaries, ordinary accents/non-Latin scripts/emoji preservation, protected marks, exact source mappings, collapsed cuts, empty drafts, mixed sources without quality flags, cache reuse, interruption and source immutability.
