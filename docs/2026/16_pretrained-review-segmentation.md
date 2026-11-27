
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Pretrained review segmentation: feasibility and next trial

Research date: October 26, 2026, America/New_York. Follows [the revised experiment direction](14_after-input-and-page-experiments.md) and [cached source-influence results](15_cached-source-influence.md). This is a feasibility review, not a claim that segmentation models have been run on the panel.

Follow-up: [separate uv environments and runtime samples are now available](17_segmentation-runtime-smoke.md), including inference ports and PyTorch 2.8 tests. The static findings below record the earlier inspection; they should not be read as the current runtime status.

**Recommendation:** try pretrained discourse boundaries before selecting a fixed 128-token passage rule. Begin with a small boundary-only comparison of BERT-cased EDU segmentation, BART EDU segmentation, and original SegBot, preserving exact original text. Treat Span-ASTE as a separate aspect/opinion extraction arm, because its output does not partition the whole review. Inspect representative successes and failures in chat before re-embedding or clustering.

## What the named models provide

| Candidate | Output and role | Verified public artifacts | Main integration question |
| --- | --- | --- | --- |
| SegBot | Contiguous segmentation; the published architecture supports topic and elementary discourse unit (EDU) segmentation. The identified packaged checkpoint is for the discourse path. | [Original project](https://ntunlpsg.github.io/project/segbot/), [paper](https://www.ijcai.org/proceedings/2018/579), original checkpoint listed in the EDU package's [model release](https://github.com/patrialyx/edu-segmentation-models/releases/tag/v1.0.0), approximately 87 MB. | Older pointer-network code and vocabulary/tokenization mapping; public packaged entry point needs repair. |
| BERT EDU | Learned sub-sentence discourse boundaries; a practical first adapter candidate. | [EDU package](https://pypi.org/project/edu-segmentation/0.0.115/) documents cased/uncased models. Release metadata lists both checkpoint files, approximately 431/436 MB. | Preserve tokenizer-to-source alignment; repair oversized-input handling; load once rather than per review. |
| BART EDU | Learned discourse boundaries using a BART encoder and pointer decoder; useful alternate boundary predictions. | Same package and model release; approximately 676 MB checkpoint. | Custom serialized architecture and fixed 128-subword inference windows, independent of the Qwen embedding token budget. |
| Span-ASTE | Aspect target span, opinion span, and sentiment polarity; potentially useful for selecting or linking evidence about an aspect. | [Author implementation](https://github.com/chiayewken/Span-ASTE), [paper](https://aclanthology.org/2021.acl-long.367/), pretrained laptop/restaurant assets in [release v1.0.0](https://github.com/chiayewken/Span-ASTE/releases/tag/v1.0.0), approximately 409 MB each. | Outputs can overlap and leave text uncovered. Existing checkpoints are not game-review models; absence of a triplet cannot be treated as absence of meaningful content. |

Public release metadata confirms asset names and sizes; weights were not downloaded and checkpoint compatibility/quality was not runtime-tested. Generic BERT/BART backbone weights alone are not EDU segmenters: the trained boundary heads/decoder and their preprocessing matter. EDU boundaries are clause/discourse boundaries, not a guarantee of one self-contained topic or aspect per segment. Those distinctions follow the documented tasks; usefulness for Steam reviews remains an experiment.

## Static source inspection: adapt the models rather than call the wrapper blindly

The `edu-segmentation` 0.0.115 wheel was read in memory and its SHA-256 verified against PyPI metadata: `4d36694d8f38b62cbd80ae97067d281bfe7d1897fb702cf1dbd639e9dc2fd3a7`. It was not installed, imported, or executed. The [inspection record](../../experiments/2026/embedding-controls/outputs/segmentation-research/inspection.json) saves source-file hashes, declared dependencies, and both model releases' metadata.

Specific integration findings from the published source:

- The package pins Torch 2.0.0, Transformers 4.28.1 and many unrelated packaging dependencies. The current embedding environment has Torch 2.8.0 / Transformers 4.57.6. Installing the package's full dependency set into that environment would be an inappropriate shortcut; port a narrow adapter or isolate the legacy runtime if necessary.
- `main.py` eagerly imports both model families. BART's configuration creates a backbone on import. Models are loaded again inside per-input inference functions. A persistent, explicitly selected model avoids unnecessary loading and permits bounded memory reporting.
- The BART/BERT runners insert punctuation spaces, split on the literal delimiter `" . "`, and return decoded strings/local token indices. These are not exact original character offsets. BERT-cased also changes a tokenizer global; default configuration starts uncased. The adapter must explicitly select model and tokenizer together.
- Their packing loops use 128 BART or 256 BERT subword windows. Static control-flow inspection shows that a single sentence exceeding its window can repeatedly flush without advancing the sentence index. Long unpunctuated reviews and Unicode-heavy text make this especially relevant. This is a source-level finding, not a reproduced model failure. BART's model also contains hard-coded 128-position handling, so merely increasing the window is not a sufficient fix.
- The conjunction postprocessor lowercases and strips trailing periods and may isolate conjunctions. Begin with raw learned boundaries; retain contrast words such as “but” with the text they qualify. Reconstruct spans from untouched source text instead of storing transformed decoded output.
- The downloader fetches all four models at once into the installed package and does not verify HTTP success before writing a file. A trial should fetch only explicit checkpoint assets, verify downloads, and record their hashes.
- Original SegBot has a listed checkpoint, but its packaged script is interactive, uses working-directory file paths, and prints segments while returning an empty list. Reuse its model with a proper adapter rather than treating that script as a batch API.

Span-ASTE's [requirements](https://github.com/chiayewken/Span-ASTE/blob/main/requirements.txt) pin AllenNLP 1.2.2, Torch 1.7.0 and Transformers 3.4.0; its README reports Python 3.7. Its span indices refer to tokenized sentence words. A separate compatibility path and exact word-to-source mapping are required. It is a plausible extraction experiment, not a drop-in replacement for a complete-text splitter.

## Bounded next trial

1. Freeze approximately 30 actual reviews from the existing panel, including short opinions, multi-aspect praise/criticism, negation/contrast, lists/BBCode, long unpunctuated text, repeated text and unusual Unicode. Include seeded random sources rather than only known failures. Preserve IDs, text hashes, selection reasons and original text. These are inspection cases, not automatic semantic gold labels.
2. Build a boundary-only adapter, starting with BERT-cased for the simpler token-classification path, then compare BART and original SegBot where compatibility permits. Record exact checkpoint/tokenizer revisions, software, windowing, synthetic window-edge boundaries, learned boundaries and offsets. No 128-Qwen-token passage ceiling is assumed. Technical input windows remain necessary and must be distinguished from semantic boundaries.
3. Inspect side-by-side source spans in chat: whether each claim retains its target, negation, contrast, pronoun antecedents and needed context; whether subjects are separated usefully; and whether boilerplate produces misleading fragments. Discuss recurring patterns and direction changes, not a form or a vote on every boundary. Keep neighboring segments available when an EDU is not self-contained.
4. Trial Span-ASTE separately on overlapping inspection cases. Save exact aspect/opinion spans, polarity, and supporting context. Retain uncovered text explicitly. Do not convert missing predictions into deletion or manufacture a contiguous partition from disjoint aspect/opinion spans. Its laptop checkpoint is a reasonable domain-transfer starting hypothesis, not an established best choice for games; restaurant checkpoints remain separately labeled alternatives.
5. Re-embed only after the boundary evidence is promising. Keep original reviews as source identities; distribute one source's total fitting/pooling mass across its segments, report distinct supporting sources, and resample whole reviews. Keep the original whole-review equal mean as the control. Segmentation alone must not multiply one review's influence or silently impose a cleaned corpus.

The user will review representative cases and suggest changes through chat. This replaces the proposed annotation-heavy workflow; building a large labeled benchmark or requiring judgments on minor ranking changes is not a prerequisite for the first boundary inspection.

No segmentation model inference, weight downloads, environment changes, passage generation, database writes, or new embeddings were performed in this research step. Pretrained artifact availability and static implementation details are verified; effectiveness on the frozen game reviews is still unknown.
