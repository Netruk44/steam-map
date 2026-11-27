
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Restore the original explicit-content exclusion

Date: 2026-11-05

The legacy embedding pipeline excludes apps with Steam content descriptor **3 or 4**, using `banned_descriptors = set([3, 4])` in `02_embeddingdataset/sqlite_helpers.py`. The new exporter had restored the separate game-type restriction but omitted this content restriction. The displayed game-only map still contained **3,063 apps** with one or both banned descriptors.

The shared eligibility predicate now requires both:

- Stored Steam app type is `game`.
- Its `content_descriptors.ids` list contains neither 3 nor 4.

The predicate is applied before map profile selection/UMAP, and to original-space neighbor anchors and candidates. Mixed descriptor lists are excluded if either banned ID occurs; numeric-string representations are also recognized. Descriptors **1, 2 and 5 alone remain allowed**, preserving the original restriction rather than broadening it to all mature-rated games. Names/tags are not substituted for the descriptor policy.

`excluded-games.json` identifies content exclusions, and `export.json` records the banned descriptor IDs alongside the game-type policy. Source metadata changes are reevaluated by the same normal export command. If the last eligible game is excluded, the current output becomes empty instead of retaining its old point, and can refill normally when eligible data appears.

The ordinary three-seed export was regenerated in the existing `catalogue-v1/plotly` directory from the current pooled bank: **45,696 eligible games**, with the descriptor-flagged apps omitted from both coordinates and the geometry used to place the remaining games. The working database's raw source records, segmentation/vector caches and pooled profiles are retained. This restores output eligibility without interrupting the live embedding process or changing the embedding model/recipe. Partial embedding coverage remains allowed.

**104 tests pass**, including direct parity with the legacy ban's descriptor IDs, independent 3/4 exclusions, mixed lists, numeric strings, preservation of descriptors 1/2/5, neighbor filtering, metadata-driven membership refresh and empty-output replacement/refill. Python 3.9 compilation checks passed.

Production verification checks every exported ID against its stored Steam type and descriptor list, verifies matching profile/coordinate/shared-metadata membership and projection checksums, and confirms that none of the 3,063 prohibited IDs from the prior map remain in any of seeds 0, 1 or 2. The ordinary viewer is refreshed at `http://127.0.0.1:8765/`.

Artifacts: [content-policy verification](../../experiments/2026/pipeline-incremental/outputs/available-data-v1/content-ban-validation.json), [normal export manifest](../../datasets/2026-mid-refresh/outputs/catalogue-v1/plotly/export.json). Earlier type-only findings are in [document 59](59_game-only-map-eligibility.md).
