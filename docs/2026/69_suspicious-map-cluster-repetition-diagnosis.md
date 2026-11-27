
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Repetition and binary-looking inputs behind the suspicious map cluster

Analyzed 2026-11-12 against `datasets/2026-mid-refresh/outputs/catalogue-v1/plotly-neighbor100-refresh1`: **102,228 games**, UMAP neighbors 100, seeds 0/1/2. Source revision 3, quarantine revision 3: this is the map after the approved Unicode quarantine. No production rows, embeddings, weights or maps were changed; no model was loaded or UMAP refitted.

## Findings

The concern is supported by the source reviews. These games receive disproportionate weight from repeated digits/phrases/characters or binary-looking text. This is a separate failure mode from the combining marks/Braille checks: all 19 identified source reviews pass the current Unicode rules.

| Game | Identified source material | Share of exported source-token weight |
|---|---|---:|
| FIFA 22 | `69` repeated 4,000 times, review **190901234** | **46.06%** |
| Nine Zup games | The exact same 8,000-character repeated-digit text | **35.91–56.40%** per game |
| Doki Doki Literature Club! | Pasted PNG-like data plus three long `I LOVE YURI` reviews | **69.39%** |
| DEEEER Simulator | Two repeated `SHIKANOKO NOKONOKO KOSHITANTAN` reviews plus one elongated game-name review | **58.43%** |
| Gorilla Tag | `best game ever` repeated, review **171514593** | **50.06%** |
| Totally Accurate Battle Simulator | `UHHHH…` (5,088 characters), review **171134450** | **56.66%** |

The nine Zup titles are **Zup!, Zup! 3, Zup! 4, Zup! 6, Zup! 8, Zup! 9, Zup! F, Zup! X and Zup! XS**. Their repeat reviews and FIFA’s have identical raw-text hashes, identical rendered page hashes and therefore the exact same vector. Each contributes an **8,000-token standalone page**. The other Zup titles remain useful controls: Zup! 2, 5 and 7 do not contain this exact page and are much less similar to FIFA.

The same exact page currently occurs in 12 games in the catalogue, including **RIDE 4** and **Dead Rising 4**. This checks content identity, not author identity.

DDLC review **152733180** starts with a PNG signature and recognizable `IHDR`, `pHYs` and `IDAT` strings, with **995 non-whitespace control characters**. Its embedded sections supply **7,529 tokens / 33.65%** of the profile. Reviews **150678669, 152664415 and 153054587** repeat `I LOVE YURI` and supply another **7,996 tokens / 35.74%**. A separate repeated `Just Monika` source was retained in the main diagnostic, so that omission is not an exhaustive cleanup.

DEEEER reviews **185041048** and **185043520** contain the same repeated phrase, contributing **4,127 tokens each / 53.35% combined**. Review **157539955** adds **786 tokens / 5.08%** mostly from elongated `E` characters. The detector measures digits and letters as word-associated; repetition has a zero or near-zero non-word fraction. Even the PNG-like review has only **40.12%** non-word graphemes, below the approved >75% threshold. Lowering the Unicode threshold would not address the alphanumeric cases.

## Controlled existing-vector omissions

The diagnostic drops only existing pages wholly composed of the explicitly identified source reviews, then recomputes the normalized source-token-weighted game mean. All removals have **zero co-packed collateral sources**. No snippet is subtracted from a joint page embedding. Nearest-neighbor comparisons hold every other game profile fixed unless a table explicitly says both sides change.

| Game | Exact neighbors after identified artifact pages are omitted |
|---|---|
| FIFA 22 | **FIFA 21, EA SPORTS FC 25, FIFA 23, FC 26, FC 24, eFootball** |
| DDLC | **DDLC Plus**, YOU and ME and HER, Otome Legends, NEEDY STREAMER OVERLOAD |
| DEEEER | **Oh Deer**, The Deer God, Deer Man, Deer Journey, The Deer, **Goat Simulator** |
| TABS | **Ultimate Epic Battle Simulator 2**, Rising Front, Warbox Sandbox, Ultimate Epic Battle Simulator, Front Lines, Ancient Warfare 3 |

The football and battle-simulator lists provide strong illustrative evidence that the long artifacts were suppressing useful game-specific information. This remains a post-hoc sensitivity check rather than an independent relevance evaluation. The DEEEER result also includes literal deer-theme matches, so it should not be read as uniformly perfect gameplay retrieval.

| Pair | Exported cosine | Both named profiles after omissions |
|---|---:|---:|
| FIFA 22 / Zup! | 0.8065 | **0.5194** |
| FIFA 22 / Zup! 9 | 0.8631 | **0.5401** |
| DDLC / DEEEER | 0.8100 | **0.7164** |
| Gorilla Tag / TABS | 0.7757 | **0.7301** |
| TABS / DDLC | 0.7675 | **0.6711** |

DDLC and DEEEER are already close in original space: DEEEER is DDLC’s **#5**, and DDLC is DEEEER’s **#3**. FIFA’s first five exact neighbors are Zup! F, 9, 4, XS and 3. These are representation problems before projection, not solely misleading UMAP coordinates.

## Gorilla Tag, TABS and the sparse-review sea

Gorilla Tag’s 100 closest map points contain **74, 60 and 67 games with at most one Steam-summary review**, across seeds 0, 1 and 2. These counts use the export’s recorded `total_reviews`, not an assumption that every game has only one stored source. Source inspection confirms single primary reviews in the representative examples below.

The exact original-space neighbors independently show a generic-praise problem:

- Chicken TESTROOMS: one source, `the best game`.
- Weggye’s Adventures: one source, `this is the best game I've ever played`.
- VR Wilderness Survival: one source, `yeaaaaaah best game ever`.
- Axiel: one source, `the best game I have ever played`.
- Fan Fun: one source, `BEST GAME`.

The closest plotted points are different, with short generic descriptions of fun, missing content or rough edges. Across all three seeds, **zero of Gorilla Tag’s exact top ten survive in its plotted top ten**. Thus the map amplifies a broad/generic representation and does not preserve its closest individual matches.

TABS is Gorilla Tag’s nearest plotted game with at least **1,000 Steam-summary reviews** in all three seeds, matching the reported bridge. Its exact original-space rank for Gorilla Tag is **132**, so it is not its nearest original-space game. TABS has its own repeated-character issue; before omission its #1 exact neighbor is **Sekiro**, whose current embedded pages also include a standalone **3,446-token `AHHHH…` review (149004100)**.

Omitting Gorilla Tag’s repeated source leaves three embedded pages. Its neighbors become a broader multiplayer/action list (Catto Pew Pew!, GRANDMA, PUBG, Play Together, NARAKA, Animal Company). The generic single-review praise entries no longer dominate its closest matches, but this does **not** establish that its remaining representation is satisfactory or predict a corrected 2-D position.

## Coverage and limits

The named map is still partial: DDLC **22/39**, FIFA **21/51**, DEEEER **18/36**, Gorilla Tag **4/9**, and TABS **5/7** pages embedded. To avoid attributing a different live state to the displayed map, we reconstructed the exact exported page subsets by page count, total token weight and exported-vector agreement. All **24** studied game subsets had a unique match with cosine error below **1e-10**. For example, two ordinary DDLC pages had been embedded since export and were excluded from the diagnostic.

Completing outstanding embeddings can dilute the artifacts, but their weight in the currently packed population remains substantial: shared digits are **25.36%** of FIFA’s full packed token mass; identified DDLC artifacts are **54.15%**; Gorilla Tag’s repeated praise is **25.76%**; TABS’ character run is **49.43%**. These are token-weight measurements, not forecasts of full-profile cosine or final map placement. Newly imported and newly segmented reviews will change the population again.

This suggests a separate report-only audit of excessive repeated characters, words/phrases/digits and binary/control-heavy inputs, followed by review of candidates before changing quarantine or sanitization. Compressibility can help surface repetition but should not alone determine exclusion. Brief legitimate praise, natural emphasis, scripts and meaningful long reviews need controls. No new policy was applied in this investigation.

## Evidence and validation

[Static browsable evidence](../../experiments/2026/map-diagnostics/outputs/suspicious-cluster-v1/evidence.html) includes source IDs/full raw text, current quality metrics, exact and map neighbors, coverage, page weight and one-/both-side sensitivity controls. Reproduction scripts are `analyze.py`, `sensitivity.py` and `write_report.py` in the same output directory; `nearby-source-evidence.json`, `quality-checks.json` and `shared-spam-occurrences.json` retain the additional bounded read-only checks.

The profile-bank checksum and all three map checksums were verified. Raw text hashes, current rendered page hashes, page member token sums, stored vector checksums and derived source slicing were checked. Export subsets reconstruct the original means; all omission vectors are finite and normalized. `validation.json` records the mechanical checks. No CPU/GPU throughput claim follows from this read-only analysis, and the embedding run was not interrupted.
