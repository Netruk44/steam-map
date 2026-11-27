
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Fast compression as a review-quality screening signal

2026-11-12. Bounded, report-only follow-up to the [repetitive review diagnosis](69_suspicious-map-cluster-repetition-diagnosis.md). No production review, policy, quarantine, sanitization, packing, embedding or map was changed.

## Metric and trial rule

Use the standard-library fast compression setting, `zlib.compress(text.encode('utf-8'), level=1)`, and measure **compressed byte length / original UTF-8 byte length**. This includes the zlib wrapper and does not normalize or rewrite source text.

For an exploratory screen, require **at least 1,024 UTF-8 bytes** and flag either **ratio <0.10** (extremely compressible) or **ratio >0.70** (poorly compressible). These are candidate thresholds for review, not an enabled production policy. Short strings need a minimum size or length-conditioned rules: compression headers can make even normal short reviews larger than their input.

## Pilot results

The saved panel has **7,044 review occurrences**, **5,971 unique bodies**, from 24 games in the preceding investigation. Of 6,941 primary/nonquarantined occurrences, **417** meet the 1 KiB minimum. The trial flags **26**: all **19** previously identified problematic sources and **7** additional sources. Inspection of those seven shows repeated “Get out of my head”, “help me”, “Just Monika”, “deer”, “I LOVE THIS GAME”, and a long mostly-blank BBCode review. These are examples selected for inspection, not independently established relevance labels or a catalogue-wide false-positive measurement.

| Example | Original UTF-8 bytes | Fast-compressed bytes | Ratio |
|---|---:|---:|---:|
| Shared `69` repetition | 8,000 | 60 | **0.75%** |
| TABS elongated `UHHH…` | 5,088 | 48 | **0.94%** |
| Gorilla Tag repeated praise | 5,939 | 72 | **1.21%** |
| DEEEER repeated phrase | 7,997 | 111 | **1.39%** |
| DDLC PNG-like source | 12,374 | 9,475 | **76.57%** |

The other primary reviews of 2,048–4,095 UTF-8 bytes have a median ratio **50.44%**, and those of 4,096–8,191 bytes have a median **48.08%**. The 1,024–2,047 byte bin has median **54.13%**. Those are unlabelled comparison distributions, not proof that all of these reviews are substantive. The PNG-like source is the sole high-ratio candidate among the 417 eligible primary reviews. A threshold above 80% would miss it, even though it looks like binary data: its textual/UTF-8 representation remains partly compressible.

A more conservative 2 KiB minimum flags 22 sources (the same 19 known cases plus three additional repetitions), missing four of the useful shorter candidates. The full low/high/minimum-size threshold grid is retained in the evidence.

## Practical interpretation

This is a cheap, useful feature for identifying both extremes. The low-ratio side surfaces repeated characters, digits, phrases and blank padding without language-specific word rules. It can also identify meaningful game quotes/memes, mixed text, tables or code, so the outcome should initially remain a review flag. Repetition can deserve truncation/collapse rather than losing all meaningful text in the source.

The high-ratio side is less universal: language/script, length, URLs, unique identifiers, code/logs or obfuscated text can change the expected ratio. The current sample is game-specific and dominated by short reviews; it does not establish a multilingual or catalogue-wide upper threshold. A full report-only scan should retain source hashes/raw text, byte counts, compression/runtime version, separate low/high reasons and threshold-adjacent examples before approving production changes. Compression alone does not establish semantic relevance, and it should not replace the existing mark/drawing checks.

Three in-process traversals of the 5,971 unique already-loaded byte strings had a median duration of approximately **41 ms**. The unique input bodies total about **1.89 MB**. This excludes database I/O, UTF-8 encoding, hashing and report output, and is not a forecast for the full catalogue. It is sufficient evidence that the compression operation itself is inexpensive for this bounded sample.

## Evidence

[Static candidate report](../../experiments/2026/input-quality/outputs/compression-screen-v1/evidence.html) contains all 26 candidates, source hashes/text, length distributions and algorithm details. `analysis.json` retains all trial counts, known-source measurements, comparison examples and timing. `analyze.py` and `write_report.py` reproduce the pilot using only the standard library and the saved 24-game source panel. Full-dataset scanning and production integration have not been performed or enabled.
