
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Thinking prompt revisions and the earlier segmentation experiments

Date: 2026-10-28. Both revised Qwen3.8-27B thinking runs completed all 30 reviews with both output methods. All **120 new results** preserve the original source exactly, and their saved traces end reasoning naturally before constrained final generation. The saved system/copy templates match the user's `-revised.txt` and `-revised2.txt` files byte for byte.

[Open the unified comparison](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/comparison/index.html). It includes 26 conditions: the four revised arms, the two partial original thinking arms, all 12 earlier local zero/one/four-shot arms, all six DeepSeek arms, and BERT/BART EDU. Choose a review and up to four conditions; there are no annotation forms. Full sources, saved thinking instructions, rejected/unavailable results, and links to reasoning traces are retained. Span-ASTE is linked separately because it extracts aspect/opinion spans rather than partitioning the review; SegBot only has the earlier smoke set.

Revision 2 is the stronger working prompt in the examples inspected, especially for copying. It resolves the immediate art-review failure and separates more individual topics without returning to the extreme fragmentation of the 9B ID or BART results. It still makes inconsistent choices about whether a list is one topic or several, and long reasoning remains expensive. This is an exploratory judgment about these cases, not an accuracy score.

## Completion, sections and reasoning cost

All counts below use the same 30 frozen reviews. A whole review is a single section, not an empty output.

| 27B condition | Copy sections / whole reviews | ID sections / whole reviews | Copy / ID reasoning tokens | Copy / ID case minutes |
| --- | ---: | ---: | ---: | ---: |
| Revised thinking | 130 / 12 | 147 / 8 | 118,164 / 145,037 | 47.9 / 52.4 |
| Revised thinking 2 | 148 / 9 | 158 / 7 | 95,298 / 124,678 | 38.5 / 43.9 |

Revision 2 uses **16.4% fewer reasoning tokens** overall and **17.8% less recorded case time**. Copy reasoning drops 19.4%; ID reasoning drops 14.0%. Timing excludes model loading and is observational, with no claim of controlled throughput measurement. Reasoning-token counts include the native closing token.

The median ID reasoning count falls from 2,146 to 600.5, but long cases still dominate: revision 2's long Loddlenaut review takes 18,989 reasoning tokens and about 409 seconds in the ID arm. Six revision-2 arms still exceed 10,000 reasoning tokens, compared with nine in revision 1. The long Loddlenaut copy trace still rehearses review text and formatting despite the revised instruction to focus on boundary placement; that instruction helps in aggregate but does not eliminate the behavior.

The original thinking run remains partial: five completed copy results and four completed ID results. Its saved `running` status is stale after the user stopped it, and its uncompleted Stardew ID attempt is not counted as an accepted partition. The 9B thinking run has no completed arm, so it cannot contribute to a segmentation comparison.

For context, the completed earlier experiments produced:

| Model and mode | Shots | Copy sections / whole reviews | ID sections / whole reviews |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B, no thinking | 0 | 90 / 15 | 739 / 4 |
| Qwen3.5-9B, no thinking | 1 | 52 / 24 | 502 / 4 |
| Qwen3.5-9B, no thinking | 4 | 67 / 22 | 458 / 4 |
| Qwen3.8-27B, no thinking | 0 | 115 / 16 | 65 / 26 |
| Qwen3.8-27B, no thinking | 1 | 92 / 19 | 162 / 9 |
| Qwen3.8-27B, no thinking | 4 | 110 / 15 | 121 / 16 |
| DeepSeek, provider reasoning | 0 | 127 / 3, accepted 23/30 | 150 / 6, accepted 29/30 |
| DeepSeek, provider reasoning | 1 | 140 / 6, accepted 25/30 | 156 / 7, accepted 30/30 |
| DeepSeek, provider reasoning | 4 | 128 / 9, accepted 24/30 | 155 / 11, accepted 30/30 |

Cloud copy totals exclude rejected outputs. They are therefore not directly comparable to local totals over all 30 reviews. Cloud ID acceptance is complete in the one/four-shot conditions; zero-shot has one timeout. BERT EDU produced 1,024 units and BART EDU 2,808 on this panel. Those models target smaller discourse units, and the earlier report documents BART's substantial fragmentation. More or fewer sections alone does not establish better segmentation.

## What changed between the two revised runs

Revision 2 changes copy partitions on **15/30 reviews**: ten have more sections, four fewer, and one has the same count with a different boundary. It changes ID partitions on **9/30 reviews**: seven have more sections, one fewer, and one has the same count with a different boundary.

Copy and IDs give the same partition on 15/30 reviews in revision 1 and **18/30** in revision 2, ignoring which section owns whitespace at a boundary. Exact offset agreement is 13/30 and 14/30 respectively. The viewer retains exact slices; whitespace adjustment is used only for agreement diagnostics.

Revision 2 IDs match **23/30 DeepSeek one-shot ID partitions**, compared with 19/30 matches to the earlier local 27B one-shot IDs. Revision 2 copy matches both of those references on 18/30. These figures describe convergence, not correctness: identical whole reviews also count, and both systems can share the same poor decision. Every cross-condition comparison retains its common accepted-review denominator.

## Representative cases to discuss

**[Stardew Valley art](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/comparison/index.html#case-413150-151079559): the immediate failure is resolved.** Both revised conditions keep the emoji drawing whole. Revision 1 takes 116 copy / 140 ID reasoning tokens; revision 2 takes 145 / 81. The original thinking ID arm was stopped with 15,617 saved reasoning tokens and no answer. This supports the usefulness of the explicit permission to leave incomprehensible/off-topic reviews whole. It does not show that every decorative review will now behave correctly.

**[Dyson Sphere Program](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/comparison/index.html#case-1366540-172016042): revision 2 copying follows aspects rather than broad sentiment headings.** Revision 1 copy makes four sections: introduction, all pros, all cons, overall. Revision 2 makes nine, separating polish, scale, logistics, factory variety, tech-tree size, learning curve and flight controls. The learning-curve criticism keeps its explanation and qualification. Both revised ID outputs, the earlier local one-shot IDs, and DeepSeek one-shot IDs give the same nine sections. This is a clear copy improvement, while the ID result was already available without local thinking.

**[Long Loddlenaut](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/comparison/index.html#case-1644940-150560089): revision 2 IDs make a useful distinction that copying misses.** Revision 1 gives eight sections in both arms. Revision 2 copy still gives eight and bundles the design-complaint introduction with a 3,400-character list. Revision 2 IDs give 14, separating inventory, travel speed, fast travel/storage, raising loddles, and the empty ocean, then splitting playtime from the verdict. DeepSeek four-shot IDs also give 14 here; DeepSeek one-shot IDs bundle the list and give nine. One remaining weakness is the standalone transition before the list, which carries little meaning without the following complaints. Several list items also refer back to the preceding item. More aspect separation does not automatically make each part fully self-contained.

**[GlitchSPANKR](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/comparison/index.html#case-2727660-209178336): the opposite disagreement remains.** Revision 2 copy separates the individual pros and cons into nine sections, matching DeepSeek IDs. Revision 2 IDs still bundle all pros and all cons, yielding five sections, as revision 1 does. The earlier local one-shot IDs made 13 sections, including isolated headings. Revision 2 avoids those heading fragments, but its ID arm remains too coarse for individual-aspect embeddings in this case. There is no consistent rule yet for handling lists.

**[No Place Like Home](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/comparison/index.html#case-1472660-92821404): finer sections have mixed value.** Revision 2 copy moves from 11 to 16 sections, separating NPCs, trash collection and the forced bedtime from broader passages. IDs move from 16 to 17. Some additional cuts split closely related performance complaints or repeated concluding recommendations. This is a granularity decision to discuss, not evidence that the larger section count is better. The main caveats and negations remain in the original text.

The GTA migration review also illustrates a sensible merge: the revised outputs attach the title to substantive text, where DeepSeek one-shot IDs and earlier local one-shot arms isolate the title. Revision 2 IDs additionally merge the opening complaint and personal experience. Whether that extra merge helps depends on the desired aspect granularity.

## Interpretation and next comparison

The new prompts make local thinking practical on this panel and yield several useful partitions. Revision 2 IDs are a reasonable local candidate for the next stage, with revision 2 copy retained as a useful alternative on cases such as GlitchSPANKR. Neither is an automatic winner across all reviews, and neither has yet demonstrated improved retrieval or clustering.

Thinking versus no-thinking is **not isolated** here: the revised runs change the system and copy request, including the copy request shown in the demonstration. The revised pair does hold checkpoint, implementation, generation settings, runtime, ID request, synthetic example source/expected sections and review membership constant. Both use the same greedy reasoning decoder; the earlier sampler concern remains untested. Prompts were revised after inspecting this panel, so this is not a held-out evaluation.

After discussing the long Loddlenaut and GlitchSPANKR list decisions, the most informative small control would be **revision 2 prompts with thinking disabled**. That would show how much of the improvement comes from clearer instructions versus reasoning, using the same final constraints. Once a working policy is selected, a fresh bounded review set would test generalization before a full dataset run. Neither inference experiment was started during this comparison.

## Audit and reproduction

The [audit manifest](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/comparison/manifest.json) pins input and implementation hashes. The reporter replays all 120 revised and nine completed original thinking results, all 360 historical local results, the original cloud audit over 180 attempts, and bounded source/coverage checks. It rebuilds prompts from each run's saved templates and demonstrations, checks natural `</think>` closure and the native bridge, verifies reasoning text/token agreement, matches per-arm and aggregate traces, and replays final source slices and token actions. It does not rerun the model or independently recalculate its logits. Existing published/local weight checks from the earlier model audits are not repeated here.

Run from `06_review-segmentation`, choosing a new output directory:

```sh
.venv-llm/bin/python report_thinking_comparison.py --output outputs/my-thinking-comparison
.venv-llm/bin/python verify_thinking_comparison.py --report outputs/my-thinking-comparison
.venv-bert-edu/bin/python -W error -m unittest discover -s tests
```

The verifier repeats the complete export and checks report/input identities. Optional `--node /path/to/node` exercises all 30 review selectors, fragment links and 26 condition displays with an offline mocked DOM, including failures, unavailable results and exact Unicode source reconstruction. The report embeds its data, so opening it does not require a server or `fetch` access. The suite has **61 passing tests**. Automated browser preview was blocked by the browser tool's local-file URL policy; no visual browser QA is claimed.
