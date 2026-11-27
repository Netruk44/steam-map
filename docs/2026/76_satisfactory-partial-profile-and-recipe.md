
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Satisfactory's partial profile and off-topic recipe

2026-11-12. Read-only investigation of Satisfactory appearing near business/food simulators after the recent quarantines. No production policy, source, page, vector, pooled profile or map was modified, and no model inference was run.

## Coverage in the inspected map

The latest `plotly-neighbor100-refresh1` export uses source revision 3 and quarantine revision 888, with 101,674 eligible games. The exported Satisfactory vector matches the current pooled vector byte-for-byte. Coverage recorded in that export:

| Game | Embedded/current pages in map | Embedded source tokens |
|---|---:|---:|
| Satisfactory | **2 / 14** | **1,137** |
| Factorio | 11 / 112 | 5,209 |
| Dyson Sphere Program | 119 / 119 | 56,486 |
| TCG Card Shop Simulator | 101 / 102 | 48,521 |

Satisfactory has 100 stored reviews, 99 remaining primary reviews and 6,795 total packed source tokens. Its mapped vector therefore represents only **16.7% of currently packed token mass**, across 13 distinct source reviews. Live embedding coverage at inspection had advanced to **4 / 14 pages, 2,013 tokens**, while the latest pooled/exported profile still used two. The distinction matters: new vectors do not update pooled profiles or exported coordinates automatically.

## One recipe supplies most of the current weight

The two page vectors were recombined using production pooling (normalize page vectors, weight by source tokens, normalize the sum). The resulting float32 vector has exactly the same SHA as the exported vector, identifying the actual mapped inputs:

- Page `526870:8`: **644 tokens**, one complete review `526870-152819789`, an unrelated **chicken-shawarma recipe**, including ingredients, sauce and cooking instructions.
- Page `526870:12`: **493 tokens**, snippets from 12 other reviews, including substantive factory-building/optimization discussion and some generic short comments.

The recipe receives **644 / 1,137 = 56.64%** of the source-token weight before final vector normalization. At full current coverage it would receive **644 / 6,795 = 9.48%**. Thus sparse coverage amplifies an off-topic source. The recipe is ordinary readable English, with **644 / 2,598 = 0.248 tokens per UTF-8 byte**, below the approved >0.5 threshold; token-density screening does not establish semantic relevance.

## Original-space evidence and diagnostic ablation

Cosine neighbors computed from the exact exported bank put **Shawarma Legend first (0.633)** and **Wrap House Simulator second (0.605)**. This independently supports the recipe's influence beyond the observed two-dimensional placement.

For a bounded diagnostic only, using the other mapped page by itself gives:

| Comparison game | Actual mapped profile: rank / cosine | Other page only: rank / cosine |
|---|---:|---:|
| Factorio | 40 / 0.551 | 12 / 0.725 |
| Dyson Sphere Program | 327 / 0.515 | 13 / 0.724 |
| TCG Card Shop Simulator | 585 / 0.504 | 2,211 / 0.593 |

The other-page-only top four are **Alchemy Factory, FOUNDRY, Evospace and Captain of Industry**. The recipe visibly changes the profile's semantic direction. This is a diagnostic ablation of the same two embedded pages, not a prediction of the fully embedded result or a recommendation to represent a game with one page.

TCG Card Shop Simulator is not one of Satisfactory's closest original-space neighbors in the actual bank; its rank is 585. The displayed broad business/food-simulator neighborhood also reflects the projection. Cosines change in scale when the recipe is removed, so ranks and neighbor composition are more useful here than comparing the TCG cosine alone.

## Interpretation and follow-up

Low post-repacking embedding coverage is a strong contributor, with a directly identified off-topic review dominating the current token weights. Factorio's profile is also very incomplete. Finish embedding the current pages, then rerun normal pooling/export before treating the displayed placement as stable. Further imports may broaden the local Satisfactory review bank as well.

Keep the recipe as an identified semantic-noise case for later discussion; this investigation does not add a new quarantine or relevance heuristic. Existing numerical/Unicode screening cannot remove every readable but irrelevant source. The user previously requested waiting for embedding completion before making adjustments based on provisional map placement.

Reproducible analysis, full source/page evidence and exact vector reconstruction are under [satisfactory-post-quarantine-coverage-v1](../../experiments/2026/map-diagnostics/outputs/satisfactory-post-quarantine-coverage-v1/analysis.json), with its `analyze.py` script alongside. The exported profile bank is memory-mapped and read in bounded CPU batches. Cosines were checked for finite values and computed without BLAS to avoid spurious backend floating-point warnings observed in the initial calculation. Database queries use a read-only connection and release their short snapshot before the diagnostic comparison.
