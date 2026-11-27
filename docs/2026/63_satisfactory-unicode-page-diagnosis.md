
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Satisfactory: one decorated review dominating its game profile

Analyzed 2026-11-11. This is a read-only investigation of existing review/page embeddings and the current exported map banks. No production review, segmentation, page, vector, weight, or map was changed. No embedding model was loaded and no map was refitted.

## Finding

One Satisfactory review, **153423546**, contributes **4,751 of 11,784 source tokens (40.32%)** to its game profile. It is a single unsplit Unicode-decorated section on zero-based page **2**. Its 2,429 characters contain **2,387 Unicode combining marks**. Removing those marks for inspection reveals:

> I must expand the factory
>
> it calls for me

This stripped text was not re-embedded. The experiment below removes its existing single-review page to isolate its effect. The underlying words concern factories, but its original embedding is much closer to Mortal Kombat 11's profile than to either factory game:

| Decorated page versus game profile | Cosine |
|---|---:|
| Mortal Kombat 11 | 0.763485 |
| Factorio | 0.540520 |
| Dyson Sphere Program | 0.491890 |

The model supplies no reliable semantic interpretation of this decorated text from these numbers alone. They do establish that source-token pooling gives a largely decorative input enormous weight in a direction unlike the rest of Satisfactory's reviews.

A second isolated review, **152819789**, is a chicken shawarma recipe. It contributes **644 tokens (5.47%)**, on page 5. It is mostly off topic, but removing it alone has little effect on the MK relationship. The decorated review is the main observed driver.

## Existing-vector sensitivity

Computed exact cosine neighbors over the **96,210-game** exported population. Only Satisfactory's profile is modified for each diagnostic; all other game profiles stay fixed.

| Satisfactory construction | Factorio cosine / rank | DSP cosine / rank | MK11 cosine / rank |
|---|---|---|---|
| Current source-token pooling | 0.840489 / **30** | 0.786891 / **1,423** | 0.806468 / **529** |
| Omit decorated page only | 0.912753 / **1** | 0.866682 / **11** | 0.665983 / **11,294** |
| Omit recipe only | 0.842093 / **20** | 0.790282 / **1,198** | 0.806419 / **496** |
| Omit decorated page and recipe | 0.917080 / **1** | 0.874194 / **8** | 0.661705 / **11,820** |
| Cap each page weight at 512 tokens | 0.915319 / **1** | 0.867884 / **17** | 0.698991 / **7,185** |
| Equal weight per existing page | 0.913268 / **1** | 0.867489 / **17** | 0.706721 / **6,970** |

Without the decorated page, Satisfactory's top neighbors begin **Factorio, Alchemy Factory, Captain of Industry, Evospace, FOUNDRY, Sandustry**, followed by other automation/factory games. Some other games still have partial coverage, so these are ranks against the current bank, not a final complete-catalogue quality verdict.

These checks do not establish a general filtering or weighting policy. A 512-token page cap is a pooling diagnostic, not a hard text split or re-embedding experiment. Equal-page weighting changes short final-page weights too, and is not equal-review pooling.

## Why it moved after the refresh

All **100** imported Satisfactory reviews still belong to the initial source import; no review-text revisions were archived for this game. Both fetched source copies also contain 100 reviews. The visible change is not explained by newly imported Satisfactory reviews.

The earlier `plotly` export used **12/17 pages**, totaling **5,089 source tokens**. The refreshed exports use **17/17 pages**, totaling **11,784 tokens**. We recovered the old subset by enumerating combinations matching its page count and token total, then comparing each pooled vector against the old exported profile. Of three count-matching candidates, one reproduces that profile to cosine **0.9999999999999998**; the next best is 0.990105.

Old page numbers: **0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 15, 16**.

Newly embedded page numbers: **2, 6, 10, 13, 14**. The 4,751-token decorated review was absent from the earlier profile and is present now. The shawarma recipe was already included before.

The old map's game-profile cosines were **0.899055 to Factorio, 0.855159 to DSP, and 0.654082 to MK11**. Those comparisons involve the older profiles for all games, so the single-page sensitivity above is the cleaner controlled comparison.

## Why Mortal Kombat 11 specifically

MK11 also has only **100 imported reviews**, all **13 pages embedded**. Three standalone Unicode-art reviews contribute **2,732/7,030 tokens (38.86%)**; their review IDs are **149181560, 148675942, and 150200501**. Another review repeats “I LOVE VIOLENCE” for 888 tokens (12.63%).

The Satisfactory decorated page's cosine to those three art pages is **0.762668, 0.735308, and 0.652359**, respectively. These are stronger evidence of a shared formatting/content artifact than of a gameplay relationship. We did not normalize and re-embed the art or decorated text, so we cannot disentangle exact Unicode/codepoint effects from other encoder behaviors.

## The projection amplifies the problem

Both refreshed `n_neighbors=10` and `n_neighbors=100` exports use the same exact game profile bank. Satisfactory's displayed top ten retains **0/10** of its exact original-space top ten, across all three seeds in both exports.

For the 100-neighbor map, seed 0 places MK11 at map-distance rank **35**, Factorio at **83,809**, and DSP at **83,225**, despite Factorio having the stronger original-space cosine. For the 10-neighbor map, seed 0 gives ranks **403**, **72,145**, and **71,482**, respectively. These are projected-distance ranks, not gameplay similarity scores.

Thus review weighting already damages the source representation, and projection compounds the visual separation. The existing vectors do not make MK11 Satisfactory's closest game overall: it is #529 in exact original-space neighbors. We have not rebuilt or audited UMAP's approximate graph in this investigation, so the projection mechanism remains a separate question.

## Interpretation and follow-up

The page target is soft: an unsplit coherent section can exceed 512 tokens, up to the embedding context limit, and pooling weights it by all original source tokens. A decorated 42-character base message becomes a 4,751-token input and outweighs many ordinary reviews. This is evidence that token count is a poor proxy for information content in some reviews. It is not evidence that every Unicode or short review should be discarded.

The prior explicit quarantine targeted selected context-risk reviews. This review fits the context limit, so its inclusion does not violate that policy. Its accepted zero-cut partition is also not inherently an incorrect segmentation: decorative characters are not logical sections. Splitting it into more sections would retain its total token weight under the current pooling rule.

Retain this as a fully embedded per-game diagnostic alongside the Stanley Parable case. A later bounded comparison can test repetition/decoration-aware source weighting or normalization, with exact neighbors measured before map projection. No global policy or map adjustment follows automatically from this one case.

## Artifacts and validation

`13_review-pipeline/outputs/satisfactory-diagnosis-v1/evidence.html` contains expandable raw review/page evidence and comparison tables. `analysis.json` includes full source evidence, exact neighbors, per-page leave-out checks, map-distance neighbors, profile identities, and old-subset reconstruction. `analyze.py` and `write_report.py` reproduce the analysis from the named current and previous exports; the prose above records the specific 2026-11-11 findings.

Validation checks include the exported profile-bank checksum, current pooled-profile agreement for all four games, raw review hashes, page input hashes using the frozen embedding template, stored vector checksums, finite cosine scores, and exact reconstruction of the old partial profile. This analysis does not measure new embedding throughput or benchmark the concurrently running embedding process.
