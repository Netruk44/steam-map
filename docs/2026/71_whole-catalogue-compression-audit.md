
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Whole-catalogue compression audit: upper-tail false-positive examples

2026-11-12. Report-only follow-up to the [compression pilot](70_fast-compression-input-screening-pilot.md). The production database was opened read-only, and no policy, quarantine, source, sanitization, segmentation, page, vector or map was changed. Existing quarantines were honored; this scans the whole **current primary** population rather than already excluded raw sources.

## Scan scope and results

Run: `datasets/2026-mid-refresh/outputs/catalogue-v1`. Source revision 3 and quarantine revision 3 were unchanged across the scan. Every current primary review was visited using short rowid-ordered read batches, avoiding a catalogue-wide read transaction while embedding continues.

- **7,592,447** primary review occurrences scanned.
- **856,448** had at least **1,024 UTF-8 bytes**; 6,735,999 were shorter.
- **847,871** distinct eligible bodies measured, with 8,577 occurrence-level measurement reuses.
- **4,429** occurrences below a **10%** compressed/original ratio (**1,451** unique bodies).
- **277** occurrences above **70%** (**266** unique bodies).
- **4,706** total candidate occurrences across **4,279** app IDs.
- The scan recorded approximately **79 seconds** before report generation. This is this invocation's timing, not a general throughput guarantee.

The algorithm is Python `zlib` level 1, runtime 1.2.12, raw UTF-8 with no normalization. Compressed size includes the zlib wrapper. The eligible review population totals about **2.02 GB** of UTF-8 source text. Counts preserve review occurrences even when text is identical across sources.

## The upper threshold does flag legitimate reviews

The concern is supported by source inspection. The upper tail is rare, but includes substantive real reviews. For example:

| Review | Ratio | UTF-8 bytes | Content |
|---|---:|---:|---|
| Lamentum, **98734144** | **76.68%** | 1,149 | Chinese/English criticism of controller aiming, mouse aiming, cursor visibility and combat |
| Replicat, **213513317** | **76.68%** | 1,042 | Chinese/English discussion of card matching, progression, translation and restarting |
| Farm to Table, **226234007** | **75.82%** | 1,063 | Chinese/English pros/cons covering shop upgrades, earning money, recipes, price and bugs |
| Herald, **194190536** | **70.01%** | 1,594 | Story/visual assessment plus concrete issues with manual saves, letter readability and controls |
| I Am Future, **183623501** | **70.01%** | 1,364 | Late-game repetition, material requirements and abrupt story ending |
| Known DDLC PNG-like source, **152733180** | **76.57%** | 12,374 | Binary-looking PNG data with many control characters |

These representative cases establish overlap; they do not estimate precision across all 277 upper flags. In particular, bilingual/multilingual text can retain useful game information while compressing less efficiently in this length range. Long URLs, encoded data and technical examples also occur in the upper tail. Some review sources belong to apps that would not pass map eligibility; the audit deliberately covers all primary reviews, not only exported games.

| Upper ratio cutoff, minimum 1 KiB | Flagged occurrences |
|---|---:|
| >65% | 1,195 |
| >70% | **277** |
| >75% | **18** |
| >80% | **0** |
| >85% / >90% / >95% | **0** |

Raising the cutoff to 75% still flags real reviews. Raising it to 80% misses the known DDLC PNG-like source. A universal upper ratio alone does not separate them.

## Length matters strongly

| UTF-8 source size | Eligible reviews | Median ratio | 99th percentile | 99.9th percentile | >70% flags |
|---|---:|---:|---:|---:|---:|
| 1–2 KiB | 509,850 | 54.82% | 60.87% | 67.99% | **272** |
| 2–4 KiB | 241,429 | 51.81% | 56.90% | 64.01% | **4** |
| 4–8 KiB | 104,716 | 49.12% | 54.06% | 60.20% | **0** |
| 8–16 KiB | 447 | 48.64% | 57.76% | 69.90% | **1** |
| 16–32 KiB | 6 | 46.33% | 55.43% | 55.56% | **0** |

At a 2 KiB minimum, >70% flags only five sources: the DDLC PNG-like review, a serialized/object-looking Bloons review, technical badge/markdown material in a Pixel Composer review, and two prose reviews. At a **4 KiB minimum**, >70% isolates **only the known DDLC PNG-like source** in this snapshot. This is a useful diagnostic control, not an independently validated replacement rule: it would miss smaller binary-looking inputs and future data may include different text.

The typical ratio near 50% therefore does not mean the bulk of reviews sit close to 70%. The actual overlap is concentrated in a small, mostly 1–2 KiB tail. Even rare outliers can be legitimate, so rarity alone is insufficient for quarantine.

## The lower tail is useful, but mixed sources need preservation

The <10% screen catches all the previously identified repetitive examples. All **19** prior suspicious-cluster sources are present in the candidate evidence with unchanged exact source hashes.

Lower-tail counts at the same 1 KiB minimum are **4,262 below 5%**, **4,429 below 10%**, and **4,540 below 15%**. Repeated exact bodies explain much of the occurrence count; the 4,429 <10% occurrences have only 1,451 distinct raw bodies.

Inspection also shows that a flagged source need not be wholly disposable:

- **Fargone 184468833 (9.96%)** starts with specific gameplay criticism, then contains extensive whitespace padding.
- **Narita Boy 128548149 (9.77%)** has meaningful criticism around a long repeated “on and on” passage, including a clear statement about linear progression.
- **Project Highrise 191925828 (9.50%)** describes building upward/downward, with a long “up and up” repetition in the middle.

This supports using compression as a flag to identify sources requiring inspection or a preservation-oriented normalization rule. It does not authorize automatic whole-review quarantine at either tail. No new exclusion/sanitization policy was activated.

## Reproduction and evidence

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/compression_audit.py \
  --run datasets/2026-mid-refresh/outputs/catalogue-v1
```

The command is repeatable and cached by exact text hash plus compressor/runtime identity. It rescans available current sources on each invocation and reuses unchanged measurements. It has no upstream completion gate, loads no model weights, uses `tqdm(smoothing=0)`, and throttles JSON progress to the shared interval while writing final status on completion, error or interruption. Its separate report/cache directory is not part of the active production input policy. Options include `--minimum-bytes`, `--low`, `--high`, `--output` and `--batch-size`.

- [Full audit overview](../../datasets/2026-mid-refresh/outputs/catalogue-v1/compression-audit-v1/index.html): distributions, thresholds and all 4,706 candidates in static pages/JSONL.
- [Representative inspected cases](../../experiments/2026/input-quality/outputs/compression-catalogue-v1/evidence.html): useful upper-tail reviews, binary-looking sources and lower-tail mixed-content examples.
- [Upper threshold-adjacent samples](../../datasets/2026-mid-refresh/outputs/catalogue-v1/compression-audit-v1/upper-examples.html): deterministic text-hash examples and band edges from 60% upward, including unflagged comparison text.
- `13_review-pipeline/outputs/compression-catalogue-v1/analysis.json` and `validation.json`: independent SQL counts, exact-hash/recompression checks and the length controls.

All **4,706 candidate bodies were independently rehashed and recompressed** against the saved metrics. An independent SQL aggregation of cached source measurements matched eligible/low/high counts. Primary and length-bin populations balance exactly; all 19 previous known sources were recovered. Five synthetic audit tests passed, covering UTF-8 sizing and strict cutoffs, cache reuse and edits, pipeline-table preservation, interruption/recovery, report/output/runtime guards and terminal failure status after rendering errors. No inference benchmarks were run and the live embedding process was not interrupted.
