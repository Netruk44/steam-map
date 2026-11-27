
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Mixed reviews: saved boundaries and preservation direction

2026-11-11. Read-only inspection after the first input-quality audit. No new whole-review or span quarantine, text normalization, repacking, inference, or map change was applied. Existing quarantine row count at inspection: 72.

The user clarified that image/art reviews and The Spike-like error-log reviews are acceptable quarantine categories across the dataset, rather than merely authorizing exclusion of four specific example IDs. Mixed reviews with useful prose, including Shapik, Contraband Police, and b, motivate a preservation strategy. The broad candidate list remains a report, not a final automatic exclusion policy.

## Saved segmentations

All eight discussion-panel sources have saved segmentation outcomes. The three mixed examples are accepted selections:

| Review | Sections | What remains mixed |
|---|---:|---|
| Shapik: The Quest, 167913500 | 3 | Section 3 combines an explicit recommendation/link with the emoji picture |
| Contraband Police: Prologue, 134250554 | 14 | Section 14 combines the final numeric rating, point solicitation, image, and footer |
| b, 40675556 | 6 | Sections 4 and 6 contain decorated prose; section 6 is overwhelmingly combining marks |

Satisfactory 153423546 has an accepted zero-cut partition (one section). The three MK11 picture reviews and The Spike error-log review retain unresolved zero-cut partitions (one section each). A completed segmentation pass does not mean every review has multiple sections or an accepted quality outcome.

The saved mixed boundaries are only partially aligned with decoration boundaries. Excluding existing sections alone could discard useful text, particularly Shapik's explicit recommendation. Existing semantic segmentation remains reusable; a separate source-span inclusion/exclusion layer can clip sections more precisely before packing.

## Proposed next implementation boundary

- Preserve raw review text and its hash. Produce an explicitly versioned derived representation when cleaning is enabled.
- Restrict mark removal to detected excessive stacks/affected graphemes, rather than stripping accents from every review. Record raw-to-derived span provenance; do not alter the canonical source or pretend existing embeddings describe the cleaned input.
- Represent exclusions with review ID, exact raw-text hash, character interval `[start,end)`, reason and policy/decision identity. Use intervals rather than section numbers, which can change after resegmentation.
- Intersect existing selected sections with retained intervals before page packing. Track both retained and deliberately excluded source coverage so span validation still accounts for the whole original review.
- Keep whole-review quarantine for sources excluded in their entirety, including accepted global categories once the concrete classification rule is settled. Do not equate every broad non-word candidate with an image/error-log-only source; mixed reviews need the preservation layer.
- Repack only affected games and embed changed rendered page inputs. Existing content-addressed page vectors are reusable where the text is unchanged, but old jointly encoded pages cannot be edited mathematically to remove only one member.

This is a design direction and recorded user preference, not a new database schema or enabled normalization policy. Technical support for span quarantine and derived-text normalization is not yet implemented.

## Evidence

`13_review-pipeline/outputs/input-quality-catalogue-v1/segmented-cases.html` shows all eight saved partitions with source offsets and optional mark-stripped reading aids. The accompanying JSON preserves exact source hashes, selected boundaries, statuses and raw sections. Reading aids are diagnostic and have not been embedded or written back to the source database.
