
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Skyrim Special Edition: source skew and lost map neighbors

2026-11-15. Read-only investigation of `datasets/2026-mid-refresh/map`, after the single-database migration. Original Skyrim looks appropriately placed; Special Edition is the suspect placement. No production source, policy, page, embedding, profile or map was changed. No inference was run.

## Main finding: the map exaggerates the separation

In the exact exported 2,560-dimensional profile bank, **original Skyrim is Special Edition's closest neighbor**, with cosine **0.779264**. In the reverse direction, Special Edition ranks **34th** for original Skyrim. Ranks differ because each game has a different set of closer alternatives; cosine itself is symmetric.

| Special Edition's original-space rank | Game | Cosine |
|---|---|---:|
| 1 | The Elder Scrolls V: Skyrim | 0.7793 |
| 2 | Starfield: Creation Kit | 0.7461 |
| 3 | Skyrim VR | 0.7312 |
| 4 | Baldur's Gate 3 Playtest | 0.6987 |
| 5 | Starfield | 0.6959 |
| 6 | Teardown | 0.6936 |
| 7 | Fallout 76 | 0.6814 |

Original Skyrim's first three neighbors are Oblivion (0.8931), Oblivion Deluxe (0.8870) and Morrowind (0.8783). Its neighborhood therefore remains strongly about Elder Scrolls/RPG gameplay. Special Edition still recognizes Skyrim, but has a much more mixed surrounding neighborhood.

The two-dimensional maps lose even Special Edition's strongest relationships:

| Map seed | Original Skyrim's displayed-distance rank from Special Edition | Original top ten retained in displayed top ten | Closest displayed game | That game's original-space rank |
|---|---:|---:|---|---:|
| 0 | 40,839 | 0 / 10 | Megatect | 2,875 |
| 1 | 28,097 | 0 / 10 | Unconventional Warfare | 6,145 |
| 2 | 29,010 | 0 / 10 | Fey | 79,831 |

Ranks exclude the anchor. These are exact cosine ranks across **107,775 exported games**, and Euclidean ranks measured directly from each exported map's coordinates. The script verifies identical app membership/order across seeds and that both map-bank vectors match their database profiles byte-for-byte. This is not inferred from screenshots or label proximity.

Thus the distant placement is **not evidence that the embeddings consider these editions unrelated**. It is a severe local-neighborhood preservation failure for Special Edition. Different seeds put it in quite different neighborhoods, while consistently separating it from Skyrim.

The export uses UMAP 0.6, 500 neighbors, parallel Adam, repulsion 8, min distance 0.01 and 500 epochs. A weaker connection to the broader RPG neighborhood could contribute to this behavior, but that is an interpretation rather than a controlled projection experiment. The invocation-local approximate-neighbor graph was not retained, so this audit cannot distinguish missed approximate neighbors from graph/layout optimization effects. Repeating seeds alone does not establish that the relationship is absent from the input geometry.

## Special Edition's stored review bank is very different

| Measure | Original Skyrim (72850) | Special Edition (489830) |
|---|---:|---:|
| Stored reviews | 577 | 100 |
| Eligible primary reviews | 576 | 98 |
| Embedded pages used by map | 101 / 111 | 16 / 17 |
| Embedded source tokens used by map | 47,556 / 52,128 | 7,445 / 7,847 |
| Packed token coverage | 91.2% | **94.9%** |

At inspection, original Skyrim had advanced to 102 embedded pages / 48,049 tokens. Its map still uses the recorded 101-page pooled profile. Special Edition's live and mapped coverage agree. Its missing page is 402 tokens and also contains mod/update complaints. Finishing that one page is unlikely to resolve this source imbalance.

A reproducible keyword count over the primary reviews shows:

| Reviews matching terms | Original Skyrim | Special Edition |
|---|---:|---:|
| Modding / SKSE / Nexus | 161 / 576 (28.0%) | 76 / 98 (77.6%) |
| Paid mods / monetization / Creation Club or Creations | 23 / 576 (4.0%) | 54 / 98 (55.1%) |
| Updates | 10 / 576 (1.7%) | 47 / 98 (48.0%) |
| Selected fantasy/gameplay terms | 156 / 576 (27.1%) | 5 / 98 (5.1%) |

These overlapping English keyword groups are descriptive proxies, not sentiment labels or an exhaustive semantic classification. Exact regexes, counts and full source texts are saved with the diagnostic. Reviews matching the paid-mod group contribute **64.7% of Special Edition's packed source tokens**, versus **6.2% for original Skyrim**. This counts the entire matching review's token mass, not only matching words or passages.

Representative Special Edition sources include:

- `489830-152936270`: “Paid mods are back. Dont buy it.”
- `489830-152970097`: “DAWG NOBODY WANTED THIS UPDATE”
- `489830-153549263`: “Over 500 hours of playtime, gone overnight with a single update. Thanks, Bethesda.”
- `489830-152972097`: a longer complaint explicitly referring to `12/5/2023`, a corrupted save, forced updates and paid “creations.”
- `489830-152983905`: a complaint followed by Steam console/depot downgrade instructions.

There are gameplay-focused exceptions, including `489830-151018383`, discussing open-world exploration, quests, storytelling and fantasy. They are sparse in this bank. Original Skyrim's sources contain much more discussion of quests, combat, factions, skills, exploration and the game world.

Several Special Edition sources refer explicitly to December 2023. **The migrated raw review payloads have no creation timestamps or `voted_up` fields for either game**, so these references do not establish an exact date distribution or Steam sentiment split. Nor does this audit establish why the captured bank stopped at 100 reviews. The review text supports a strong controversy-specific source skew; representativeness relative to today's Steam review population remains unverified.

## Not a single corrupt or overwhelmingly weighted page

Both profiles were rebuilt from their actual page vectors using production pooling: normalize each page, multiply by its source-token count, sum in page order, normalize, then cast to float32. Both reconstructed profiles have **exactly the stored/exported SHA**. Page input hashes match the pinned template, embedded vector hashes and dimensions validate, and page members point to eligible source reviews. No evidence of an app/vector mismatch from the refactor was found.

The embedding template is review-only (`Game Review:` plus page content), using pinned Qwen3-Embedding-4B. Store descriptions/tags are not present. It cannot rely on a shared store synopsis to counterbalance different review topics.

Removing each of Special Edition's 16 pooled pages in turn changes its cosine to original Skyrim only from **0.7739 to 0.7838**, around the actual 0.7793. Its largest individual review contributes **6.17%** of all packed source tokens. This differs from the earlier Satisfactory recipe case: the shift is spread across the bank, with high embedding coverage, rather than one unrelated review dominating a nearly empty profile. The ablation is over pages, which mix reviews; it is not whole-review resampling.

## Next investigation

Two separate questions remain:

1. **Projection:** preserve or inspect the approximate-neighbor graph for this exact bank, check whether the Skyrim edge is present, and measure local neighbor retention while varying the layout settings. Special Edition is a useful regression case because its true nearest neighbor is known but displayed far away. This should precede concluding that its map neighbors describe its embedding neighbors.
2. **Source representation:** check acquisition coverage and obtain a broader review sample for Special Edition, then compare the ordinary incremental pooling/export result. The current 98-review primary bank describes modding and update grievances much more than general gameplay. These are legitimate opinions; this diagnosis does not justify quarantining them merely to move the game toward an expected location.

No production changes or follow-up runs were started.

## Reproduction and evidence

The [diagnostic script](../../experiments/2026/map-diagnostics/skyrim-editions/analyze.py) opens only the active migrated database with SQLite `mode=ro` / `query_only`; it does not open the live-fetch archive. It memory-maps the exported profile bank and scans bounded CPU chunks, with no all-pairs matrix. Run from the repository root:

```sh
08_map-export/.venv/bin/python experiments/2026/map-diagnostics/skyrim-editions/analyze.py
```

Outputs alongside it include [analysis.json](../../experiments/2026/map-diagnostics/skyrim-editions/analysis.json), complete primary source-review evidence for each edition, and all current page bodies/members with embedding coverage and anchor cosines. The JSON records the inspected export identity; source coverage can advance on a later run. The exact-pooling replay deliberately fails if it can no longer recover the map's inputs from the current pages.
