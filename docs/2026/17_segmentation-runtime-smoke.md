
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Pretrained segmentation: environments, ports and sample outputs

Experiment date: October 26, 2026, America/New_York. Follows [the feasibility review](16_pretrained-review-segmentation.md).

**Result:** all four model families now produce sample outputs on this Apple Silicon host using **Python 3.10.22 and PyTorch 2.8.0**. Separate venvs were prepared with `uv` under [06_review-segmentation](../../experiments/2026/segmentation-models/README.md). SegBot and BART use small inference-only ports loaded from the old checkpoints; BERT loads its original classifier tensors directly. Span-ASTE runs the author model with a small AllenNLP source compatibility patch and explicit dependency overrides.

Open [the side-by-side HTML samples](../../experiments/2026/segmentation-models/outputs/smoke-report/index.html), [full results](../../experiments/2026/segmentation-models/outputs/smoke-report/metrics.json), or [environment status](../../experiments/2026/segmentation-models/environments.json).

## Environment findings

Exact historical reproduction was not practical through native uv environments. The host is arm64, Intel binary execution failed and no Rosetta receipt was found; uv did not find Python 3.6. No system interpreter or Rosetta installation was changed. Instead, uv downloaded local Python 3.10.22 and created independent model environments. This is a compatibility experiment, not an original Python 3.6/Torch 0.4 reproduction.

SegBot, BERT EDU and BART EDU first worked with Torch 2.0.0 and were then upgraded to 2.8.0. Their current environments pass `uv pip check`. Span-ASTE was first tested with native Torch 1.12.1 / AllenNLP 2.10.1, then in a separate modern environment with Torch 2.8.0. Both produce output. Its modern environment deliberately violates AllenNLP's declared Torch, torchvision and Transformers bounds; these three exceptions remain visible in `environments.json`. The older environment also reports a Transformers bound exception and an old Torch platform metadata warning. These are limited working inference paths, not a claim of a fully supported AllenNLP stack or working training environment.

The original Span-ASTE dependencies require Torch 1.7, AllenNLP 1.2 and Transformers 3.4. A native AllenNLP 2.10 attempt hit tokenizers 0.12.1's missing Rust compiler/wheel path. The compatibility environment uses tokenizers 0.13.3 / Transformers 4.23.1 / Hugging Face Hub 0.10.1 instead. SciPy 1.15.3 installed but its PROPACK binary failed to load on this host; 1.13.1 works. Resolution attempts and failures are saved in `setup-logs/`. No Rust toolchain or system package changes were needed.

## Port and checkpoint accounting

- **SegBot:** restores obsolete THNN/GRU serialization fields during one-time conversion. The inference port preserves the trained embedding, batch normalization behavior, bidirectional encoder, recurrent pointer decoder and pointer scores. Unused serialized normalization buffers are retained so state loading remains strict.
- **BERT EDU:** constructs the matching cased classifier and loads all original tensors after removing the DataParallel `module.` prefix. Published no-special-token, fixed-window preparation is retained, while offsets map to untouched source text.
- **BART EDU:** converts the original object to a state dictionary and preserves its encoder/pointer computation, including the published recurrent update order and 128-position assumption. An unused legacy embedding table is retained rather than silently dropping checkpoint entries. The port does not reinterpret the architecture as a standard BART generator.
- **Span-ASTE:** keeps the author model and reader/predictor. The compatibility patch removes override annotations on two reader cache hooks absent in AllenNLP 2. The runner verifies the exact expected inactive NER options before removing them from archive construction parameters. The full checkpoint then loads strictly and every saved tensor is checked for exact equality. No trained layer is randomly substituted; backbone weights are restored from the archive without downloading another pretrained backbone.

Original asset SHA-256 identities, source wheel hash, immutable repository commit, tokenizer/config revisions, environment snapshots and the source patch are saved beside the runners. Small tokenizer files, the NLTK resource and pretrained checkpoints were downloaded for this experiment. The old checkpoints were not retrained.

## Sample evidence

Seven inputs are frozen: four synthetic controls and three actual full reviews with original IDs. Synthetic examples make known contrast structure easy to inspect; they are not independent semantic gold data for selecting a model.

For “The combat is excellent, but the camera is frustrating,” all three segmenters produce:

1. “The combat is excellent,”
2. “but the camera is frustrating.”

Span-ASTE produces `(combat, excellent, POS)` and `(camera, frustrating, NEG)`, with exact source offsets.

The factories/crashes example exposes a useful difference. SegBot yields “although the game crashes whenever” followed by “I load my save.” BERT/BART yield “although the game crashes” followed by “whenever I load my save.” Both illustrate that an EDU can depend on neighboring context; learned boundaries alone do not guarantee independently meaningful embedding inputs. Span-ASTE extracts the crash complaint but misses the positive factory-building opinion.

For the real GTA review `189476036`, BART separates the account-merge complaint from the refusal to restart a ten-year grind. SegBot/BERT keep the short review together. Span-ASTE identifies “online account” with the negative expression “Cant even merge.” This is a plausible example, not a judgment that one segmentation is universally preferable.

For Factorio review `186258911`, BERT/BART separate the short praise, price-increase complaint and DLC-price statement. SegBot is coarser. Span-ASTE recovers positive “Fun” about “game” and negative “Thumbs down” about “price,” but not every price/DLC claim. The latter prediction has a relatively weak raw relation score. Its output is an incomplete set of claims, not a complete partition.

An earlier Span-ASTE smoke treated the entire multi-sentence review as one input sentence and extracted nothing for this case. Correcting preparation to its sentence-level task recovers those two triplets. Both runs are retained; the final report uses sentence-level preparation for both older and modern runtimes. This is evidence that input preparation needs attention, not a model improvement or independently evaluated semantic gain.

Stardew's humorous “Can't marry adventurer's guild seller...” receives a negative extraction about the seller. The model expresses polarity of a text span; it does not establish the author's overall recommendation or whether the complaint is serious. Original text stays visible.

## Verification and limits

The three segmenters retain identical predicted token ends on **21 paired cases** between Torch 2.0 and 2.8. Span-ASTE retains identical extracted aspect/opinion spans and polarity labels on **seven paired cases** between Torch 1.12 and 2.8. The largest difference in its author-rounded relation score is **0.0001**.

SegBot and BART ports additionally match the published Python classes' boundaries on all seven inputs each under Torch 2.8. Their maximum absolute pointer-score differences are below **1.2×10⁻⁵**. This compares the published classes running under the compatibility environment; no original 2018 executable/runtime parity is claimed. State dictionaries load strictly. The final report validates frozen source membership, segmentation coverage and extraction offsets.

All **seven source-mapping/report tests pass** with warnings treated as errors. The [offline audit](../../experiments/2026/segmentation-models/outputs/verification.json) verifies original/converted assets, tokenizer files, unchanged upstream source files, the declared compatibility patch, output and implementation identities, frozen actual-review texts, parity records, and local report/document links. The report is static HTML; browser visual QA is not claimed.

These are short CPU smoke tests. Technical input limits are explicit and overlong inputs are rejected, not truncated. The published wrapper's long-sentence loop is bypassed, but a full long-review/window/context adapter has not been implemented. No larger panel has been processed, no new review embeddings have been generated, and the database and existing embedding/analysis environments were untouched.

The next useful inspection is a bounded set of actual longer and mixed-aspect reviews, keeping both learned boundaries and neighboring context visible. There is now working runtime evidence to support that trial; neither fixed-size passages nor the segmentation models have been selected as a production representation. Review those patterns through chat, without requiring per-example forms or judgments on minor ranking changes.
