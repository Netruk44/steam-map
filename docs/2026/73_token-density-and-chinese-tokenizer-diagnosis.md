
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Token density and Chinese tokenizer coverage

2026-11-12. Report-only experiment before repacking and resuming embedding. No new exclusion policy was activated, no production rows were written, and no packing, embedding or map generation was started.

Subsequent decision: the user approved whole-review exclusion of the >0.5 tokens/UTF-8-byte, >=1 KiB candidates, including the numerical/technical counterexamples. See [the approved implementation and application](74_approved-token-density-quarantine.md). The measurements below describe the pre-application audit.

## Chinese coverage

The frozen encoder is `Qwen/Qwen3-Embedding-4B`, revision `5cf2132abc99cad020ac570b19d031efec650f2b`. Its [pinned model card](https://huggingface.co/Qwen/Qwen3-Embedding-4B/blob/5cf2132abc99cad020ac570b19d031efec650f2b/README.md) documents multilingual support and Chinese retrieval evaluation. The [official language list](https://github.com/QwenLM/Qwen3-Embedding/blob/main/README.md) explicitly includes Simplified Chinese, Traditional Chinese and Cantonese.

The actual frozen tokenizer is Chinese-aware. Its 151,643-entry vocabulary includes `这款游戏` as one token (ID 112746), along with words such as `战斗`, `系统`, `控制器` and `瞄准`. Direct probes:

| Content | Codepoints | UTF-8 bytes | Tokens | Tokens/codepoint | Tokens/byte |
|---|---:|---:|---:|---:|---:|
| This game's combat system is fun, but controller aiming is not very accurate. | 77 | 77 | 16 | 0.208 | 0.208 |
| 这款游戏的战斗系统很有趣，但控制器瞄准不太准确。 | 24 | 72 | 13 | 0.542 | 0.181 |

Coverage does not prove equal embedding quality across languages, but Chinese is not being treated uniformly as unknown characters. Conversely, a character-based threshold would penalize ordinary Chinese: similar meaning uses fewer characters than English.

## Full current-source audit

The [HTML report](../../experiments/2026/input-quality/outputs/token-density-catalogue-v1/index.html) includes source text, bilingual controls, distributions, threshold counts and representative edge cases. It uses the frozen tokenizer without model weights, special tokens, headings, padding or truncation.

The scan visited **852,019** current primary raw reviews of at least **1,024 UTF-8 bytes**. It measured the exact effective text after existing approved sanitization: **851,918** remained above the minimum, **101** fell below it, and **50** measured long inputs were sanitized. There were **846,319** unique effective bodies. Existing quarantines were honored. This population includes all app types; it is not restricted to map-eligible games.

All production reads used a read-only connection; measurements were written to a separate sidecar database. Source revision **3** and quarantine revision **4** stayed unchanged during the scan. Eight CPU tokenizer workers completed measurement and summary in **116.7 seconds**, without loading embedding weights. This is an observation for this scan, not an embedding-throughput estimate.

### Character count versus byte count

| Coarse script pattern | Reviews | Median tokens/codepoint | Median tokens/UTF-8 byte |
|---|---:|---:|---:|
| ASCII | 647,978 | 0.221 | 0.221 |
| Han-dominant | 776 | 0.632 | 0.224 |
| Han/Latin mixed | 2,954 | 0.251 | 0.221 |
| Kana present | 3,522 | 0.265 | 0.237 |
| Other Unicode | 196,688 | 0.225 | 0.221 |

These are script patterns, not language identification. Han can occur in Chinese or Japanese, and a Kana emoticon can cause an otherwise Russian or English review to enter the Kana group. The other-Unicode group also contains normal Latin prose with accents or emoji.

Normalizing by UTF-8 bytes substantially reduces the English/Chinese discrepancy in these observations. It is a more useful candidate signal here than a universal tokens-per-character limit, but it is not language-neutral by definition.

### Known cases

| Source | Review ID | Tokens | UTF-8 bytes | Tokens/byte |
|---|---|---:|---:|---:|
| DDLC PNG-like content | 698780-152733180 | 7,552 | 12,374 | **0.610** |
| Bloons object/serialized content | 979060-204895435 | 2,755 | 3,595 | **0.766** |
| Pixel Composer encoded URL/badge | 2299510-167504404 | 1,680 | 2,403 | **0.699** |
| Lamentum bilingual control | 1033950-98734144 | 268 | 1,149 | 0.233 |
| Replicat bilingual control | 3509430-213513317 | 225 | 1,042 | 0.216 |
| Farm to Table bilingual control | 3582250-226234007 | 231 | 1,063 | 0.217 |
| Herald bilingual control | 2199510-194190536 | 353 | 1,594 | 0.221 |
| I Am Future bilingual control | 1658040-183623501 | 284 | 1,364 | 0.208 |

Whole-review token totals differ from sums over previously split/page-tokenized text because tokenization changes at boundaries. These counts are a source-quality proxy, not a recreation of page accounting or a measurement of resulting cosine changes.

## Candidate thresholds and caveats

The report displays sources with **strictly more than 0.5 tokens per UTF-8 byte**, retaining the **1 KiB minimum**:

| Strict tokens/byte cutoff | Candidate review occurrences |
|---|---:|
| >0.3 | 7,312 |
| >0.4 | 1,913 |
| >0.5 | **1,018** |
| >0.6 | 735 |
| >0.7 | 572 |
| >0.8 | 351 |

The >0.5 display threshold catches all three target examples and none of the five bilingual controls. Its 1,018 sources comprise 926 other-Unicode, 69 ASCII, 16 Han/Latin mixed, one Han-dominant and six Kana-present cases. Inspection of all 23 Han/Kana-pattern candidates found substantial Braille art in 22 and excessive combining marks in the other one. This is descriptive evidence about these candidates, not a measured precision score or a guarantee for every language.

There are meaningful high-density inputs. **SnowRunner - Jack of All Treads Tire Pack**, review `2353722-151025088`, contains prose and a useful tire-performance table: **1,217 tokens / 1,884 bytes = 0.646**, higher than the PNG-like review's 0.610. It is a DLC review and would not itself enter the games-only map, but it demonstrates a general failure mode. Raising a single cutoff cannot retain this table while rejecting the PNG. **Dust to the End**, review `1074070-100500506`, combines a genuine crash complaint with a Unity register dump and reaches 0.507. Chinese/English **CHANGE**, review `926140-115991120`, reaches 0.529 because it also contains a large Braille picture.

High token density does not specifically mean uncommon graphemes. The tokenizer's pre-tokenization regex isolates individual digits; numeric sequences can reach one token per character even with entirely common characters. Encoded data, numeric tables, crash dumps, uncommon scripts and visual art can all produce high density for different reasons. The backend also applies NFC normalization and byte-level BPE; individual decoded byte-token pieces may display a replacement character even when the complete token sequence decodes correctly to normalized text.

**Recommendation:** retain tokens/UTF-8-byte density as a candidate-screening signal, rather than using raw token count or a universal tokens/character cutoff. The >0.5, >=1 KiB panel is small enough for representative discussion and catches the motivating examples. A production exclusion still requires a decision about useful numerical/technical text and mixed prose/art. This experiment makes no such exclusions automatically.

## Reproduction and validation

The independent pilot sampled **10,000** eligible review occurrences uniformly with seed 42, with separate enriched multilingual/known-source diagnostics. The full scan was then run across the complete current long-input population. Exact token counts agreed for all **9,998** pilot sources still above the effective minimum; two sanitized below it. All **1,018** candidate input hashes, lengths and threshold measurements were verified. Three target inclusions and five bilingual exclusions were asserted. See [validation](../../experiments/2026/input-quality/outputs/token-density-catalogue-v1/validation.json), [scan summary](../../experiments/2026/input-quality/outputs/token-density-catalogue-v1/summary.json), and [Chinese token spans](../../experiments/2026/input-quality/outputs/token-density-v1/tokenizer-probe.json).

Research scripts and raw evidence are under `13_review-pipeline/outputs/token-density-v1/` and `13_review-pipeline/outputs/token-density-catalogue-v1/` (ignored experiment outputs). From the repository root:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/outputs/token-density-catalogue-v1/scan.py
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/outputs/token-density-catalogue-v1/report.py
```

The scanner reuses exact-body tokenizer measurements from its sidecar, recounts current membership and rewrites its report evidence. Historical results should be copied before rerunning against a changed catalogue. Production input policies, pages, vectors and exported maps remain untouched; the user retains control of packing and embedding resumption.
