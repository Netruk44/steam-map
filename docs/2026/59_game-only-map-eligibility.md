
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Restore game-only map eligibility

Date: 2026-11-05

Follow-up: [document 60](60_restore-explicit-content-exclusions.md) restores the separate legacy content-descriptor ban as well. The 48,759-game count below describes the type-only correction before that follow-up.

The new map included DLC, soundtracks and other non-game Steam apps because the legacy app-type restriction was missing from the new exporter. This applies to both partial and complete data; review/page completeness is independent of app eligibility.

## Where the difference originated

The old `02_embeddingdataset/sqlite_helpers.py` selects review IDs by joining `appreviews` to `appdetails` and requiring **`type = 'game'`**. It applies the same restriction to description and single-document review embedding selection. Consequently, the original `12_plotly-map/make_data_json.py` could consume its available embeddings without repeating the app-type check: the upstream embedding bank was already game-only.

The new pipeline's `source_sync.py` imports the union of listed/reviewed Steam app IDs and retains their raw metadata. The table called `games` therefore also contains DLC, demos, soundtracks, and other app types. New segmentation, packing and pooling operate on available records across that bank. The first `export_map.py` implementation selected **every pooled profile**, omitting the legacy eligibility restriction.

At diagnosis, the first export's 56,119 pooled app profiles comprised:

| Stored type | Profiles |
|---|---:|
| `game` | 48,094 |
| `dlc` | 6,084 |
| `music` | 517 |
| Other known non-game types | 726 |
| Type metadata missing | 698 |

Examples included Killing Floor character packs (`dlc`), the Bastion original soundtrack (`music`), demos, videos, hardware and community items. Sampled missing-type entries had no fetched `appdetails` record in the source database, rather than a discrepancy between the dedicated source type column and stored JSON.

## Correction

Normal map export now selects only profiles whose stored Steam metadata satisfies:

```sql
json_extract(g.details, '$.type') = 'game'
```

The same predicate controls profile count, projected input rows and game metadata export. Filtering occurs **before UMAP**, so non-game items no longer influence game coordinates. Original-space `neighbors.py` uses the same restriction for anchors/candidates, keeping its comparison population consistent with the map.

Unknown types are excluded until a normal source refresh supplies metadata confirming `game`. Names are not used as classifiers: an actual game with “DLC” or “Soundtrack” in its title remains eligible. Demos, mods, music, advertising, video and other types are excluded just as they were by the legacy exact-type filter.

Raw reviews, segmentations, page vectors and pooled profiles remain stored. No source fetch, segmentation or embedding rerun is required to apply this correction. `excluded-games.json` now records non-game type and unavailable-type reasons, and `export.json` records the eligibility policy. A metadata-only type change is rechecked on the next normal export and updates membership/refits maps using existing profiles.

If a previously populated map loses all eligible games, it is replaced with an empty coordinate/metadata bank; it does not retain now-ineligible points. The same output can populate again when eligible game data appears. An initially empty export still returns without prematurely pinning dimensions/settings.

## Production verification

The ordinary pooling/export commands were rerun against the same working dataset and the same `plotly` output, while embedding continued. Pooling refreshed **4,982 app profiles** and reused **51,996 unchanged app profiles**. The resulting game-only export contains:

- **48,759 confirmed games**, including **45,169 with partial current-page embedding coverage**.
- UMAP seeds **0, 1 and 2**, refitted from the filtered profile bank.
- Matching membership across `profiles.npy`, map coordinate files and shared metadata.
- Finite normalized profiles, finite coordinates and matching profile/projection checksums.

Every exported app ID was checked against its stored `type == 'game'`. The ordinary viewer at `http://127.0.0.1:8765/` was refreshed to the corrected output. Earlier maps/shared metadata were archived by the normal export history mechanism.

**101 tests pass**, including mixed-type projection filtering, metadata-driven eligibility changes, preservation of non-game caches, game names containing misleading words, matching neighbor eligibility, empty-map replacement and later refill. Python 3.9 compilation checks passed. The broader available-data behavior from [document 58](58_available-data-pipeline.md) remains in effect: an eligible game can be placed using any currently embedded subset of its pages, without waiting for a previous stage to finish.

Artifacts: [game-only verification](../../experiments/2026/pipeline-incremental/outputs/available-data-v1/game-only-validation.json), [normal export manifest](../../datasets/2026-mid-refresh/outputs/catalogue-v1/plotly/export.json).
