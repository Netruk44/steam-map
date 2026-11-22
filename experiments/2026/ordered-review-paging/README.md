
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Embedding-ordered snippet paging

For production-sized processing, the [review pipeline](../../../docs/2026/cleanup/legacy-catalogue-commands.md) provides separate snapshot, segmentation, deterministic shuffled-snippet packing, embedding, pooling and map-export commands. It defaults to the tested 512-token shuffled packing and token-weighted page pooling, without the extra snippet-embedding/PCA ordering pass.

The follow-up [length-suppressed ordering and map comparison](../../../docs/2026/35_length-suppressed-paging-and-maps.md) is complete and verified: [open the new maps](../bounded-map-comparison/outputs/suppressed-pages-v1/report/index.html) or [inspect the new pages](../bounded-map-comparison/outputs/suppressed-pages-v1/report/pages.html). It uses the same pilot sources and 512-token target, reusing frozen full-projection, regression and LEACE fits to order snippets before encoding the original page text. Top-five map retention rises slightly, from 66.4% to 67.6–68.0%, while semantic changes remain mixed.

This experiment orders existing non-thinking review snippets **within each game**, then packs nearby snippets into approximately 512-token pages. It uses the matched bounded pilot: **63 games, 3,137 reviews, 8,880 snippets**. It changes neither the source database nor the earlier map experiments. Existing environments and cached model weights are reused; no new venv or downloads are needed.

The first experiment is complete and verified under `outputs/ordered-pages-v1`: [open the packing comparison](outputs/ordered-pages-v1/report/packing-comparison.html), [inspect pages and all rankings](outputs/ordered-pages-v1/report/index.html), or [read the findings](../../../docs/2026/33_ordered-paging-findings.md). Paging gives several promising neighborhood changes under both orders; PCA adds a measurable effect but has no established semantic advantage over shuffling. [Pipeline status](outputs/ordered-pages-v1/pipeline.json) and [the frozen plan](outputs/ordered-pages-v1/plan.json) remain available.

## Matched arms

- **PCA1:** normalize each existing snippet vector; fit centered one-component PCA separately per game, using exact full SVD; sort by that coordinate. Fix the sign using the largest absolute loading and break score ties by source snippet ID. Repeated text/source occurrences retain their frequency, and long reviews can supply multiple PCA observations.
- **Shuffles 0, 1, 2:** permute the same snippet occurrences with stable per-game seeds, then use exactly the same packer, template, model and context limit.

[PCA's first component captures the largest variance direction](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html); it does not guarantee semantic ordering or preserve all local neighbors. The installed numerical stack is pinned by `12_plotly-map/requirements-bounded-map.lock`. A nonlinear ordering can be a subsequent arm if this baseline exposes useful behavior.

All original source characters occur once per arm. Snippets are never edited, dropped or split again. A snippet larger than the target becomes a flagged standalone page, rather than losing the previously selected boundary. The 512 budget sums the original snippet content-token counts, excluding separators and the common review heading. Actual rendered inputs are retokenized and must fit the common 8,192-token context, with no truncation. IDs and offsets remain in provenance and never enter the model text. Thus this is a semantic-snippet page experiment with a soft target, distinct from the earlier sentence-splitting page policy.

The prepared first run has 686 PCA pages and 686/684/687 shuffled pages, **2,713 distinct rendered inputs**, and 48 exact input-vector cache hits. Nine oversized snippets are standalone pages in every arm. The longest rendered input is 1,840 tokens. All pages are frozen before generation; all new inputs use the same cached Qwen3-Embedding-4B recipe as the unsplit/section controls.

## What the comparison measures

Original-space game neighbors precede any maps. No new UMAP fits are needed for this first test.

1. **Page coherence in the old snippet vectors:** cross-review pairs only, excluding pairs of sibling snippets from the same source review. Report the mean within each game, then across games. This is an in-sample ordering diagnostic, not semantic ground truth. PCA explained variance and score/token-length Spearman association remain visible per game.
2. **Fresh jointly embedded page vectors:** primary game pooling weights pages by their original snippet-token mass. Compare PCA pages with each shuffled packing and with an unpaged snippet-token control. This keeps source text/token mass fixed rather than mistaking a switch to token weighting for an ordering improvement.
3. **Source-mass sensitivity:** distribute each review's unit mass over its snippets by token fraction and sum those fractions into a page scalar. This is explicitly approximate after joint encoding. A mixed page cannot recover independent source-review vectors. Compare with the corresponding unpaged snippet-review-mass mean; retain whole-review equal pooling and normalized-within-review section equal pooling as separate references.
4. **Inspect pages:** the report shows the first/middle/last pages and the highest/lowest cross-review-coherence pages for each game/order. Every page and source span is also available in the plan. These are descriptive examples; they do not ask for annotations.

Source-token mass is constant across orders, including the long/Unicode sources that affected earlier paging experiments. No length cap, deduplication, boilerplate removal or review deletion is introduced. The PCA fitting observations themselves are unweighted snippets, a deliberate first baseline rather than a source-balanced clustering result. Page count/fill differences are reported. The three shuffles vary packing, not source selection; this experiment does not estimate new review-sampling uncertainty. Source-review bootstrapping would require rebuilding and re-embedding mixed pages.

Preparation found mean cross-review page cosine **0.572** for PCA versus **0.528–0.530** for shuffles, with median absolute PCA-score/token-length correlation **0.555**. Those findings show that ordering changes the grouping, not that the pages are better representations. Fresh-vector rankings and representative page texts are the subsequent evaluation.

With completed page vectors, primary token-weighted PCA/shuffle top-five overlap averages **81.6%**, versus **90.2%** between shuffled packings. The source-mass sensitivity gives **71.4%** versus **86.7%**. The companion report computes these packing controls, matched unpaged comparisons, absolute cosine background and selected game-pair ranks from the verified cache:

```sh
12_plotly-map/.venv-map/bin/python 07_review-paging/compare_packings.py
```

## Run, inspect, resume

Commands are from the repository root. Preparation is CPU/tokenizer-only:

```sh
12_plotly-map/.venv-map/bin/python 07_review-paging/run.py prepare \
  --base 12_plotly-map/outputs/bounded-map-v1 \
  --output 07_review-paging/outputs/ordered-pages-v1 --target 512

# Full execution or resume after the previous controller/embedding process has stopped:
12_plotly-map/.venv-map/bin/python -u 07_review-paging/execute.py \
  --output 07_review-paging/outputs/ordered-pages-v1
```

Generation requires Metal access. The workflow runs embedding, original-space analysis, report rendering, and verification in sequence. It checkpoints each vector and resumes compatible completed work; it does not rewrite a growing source aggregate after every document. `--existing-embedding` adopts the already-started initial embedding stage and schedules analysis afterward. Do not run two embedding workers for the same output.

```sh
tail -f 07_review-paging/outputs/ordered-pages-v1/embedding.log
cat 07_review-paging/outputs/ordered-pages-v1/pipeline.json
```

Individual stages:

```sh
02_embeddingdataset/.venv/bin/python -u 07_review-paging/run.py embed
12_plotly-map/.venv-map/bin/python 07_review-paging/run.py analyze
12_plotly-map/.venv-map/bin/python 07_review-paging/verify.py
```

The model stays on MPS. The existing 72 GiB driver cap applies within this machine's **96 GB shared unified-memory pool**; CPU placement of numerical work is its native implementation, not memory offload. The frozen wrapper releases temporary forward/cache allocations between inputs as in the previous successful runs.

## Length-suppressed ordering → pages → maps

This branch uses correction fits from `08_length-correction/outputs/length-v1` only when fitting the per-game one-dimensional snippet order. The page bodies, template and page encoder are the same as before; the fresh page vectors are **not** corrected afterward. This isolates the grouping intervention. Source text/membership and both pooling policies are matched to `ordered-pages-v1`; old vectors/profiles are reused exactly.

```sh
# From the repository root; preparation requires a new output directory:
12_plotly-map/.venv-map/bin/python 07_review-paging/suppressed_pages.py
12_plotly-map/.venv-map/bin/python -u 07_review-paging/execute_suppressed_pages.py
```

The workflow generates/resumes page vectors on MPS, pools profiles, fits all 18 profile constructions at seeds 0–4 (90 UMAP maps), renders an offline side-by-side selector, and verifies source/ordering/pooling/token/map/viewer behavior. `--output` selects another experiment directory on each command. It uses existing environments only. The old original-space profiles remain bitwise unchanged within the comparison, and the previous reports are preserved.

```sh
tail -f 12_plotly-map/outputs/suppressed-pages-v1/embedding.log
cat 12_plotly-map/outputs/suppressed-pages-v1/pipeline.json
```

The generated report is `12_plotly-map/outputs/suppressed-pages-v1/report/index.html`; source-page examples are in `pages.html`. Each map is compared with its own original-space rankings, with preservation and seed stability. The selector shares game identity and seed number, not coordinate axes. No mixed-page review bootstraps are simulated. All-game maps include correction-fitting games, with a separate original-space table restricted to the correction experiment's 21 evaluation games.

The controls include whole-review/section equal-review profiles, original PCA pages and three shuffled packings, plus token/review-mass unpaged controls. Token weighting is the primary page comparison. Approximate review-mass pooling still cannot recover independent review vectors after joint encoding. Coherence is recorded in original snippet space for fair cross-order comparison and, separately, in each suppressed geometry for both old and new orders. Those are in-sample grouping diagnostics, not semantic ground truth.

The added tests exercise fitted-operator reconstruction and an isolated end-to-end synthetic profile/map/viewer fixture. They never inject synthetic vectors into the real experiment. The real-data verifier replays all 189 new game/order combinations, checks exact original-profile reuse, reconstructs weighted pooling, refits all 90 UMAP maps, verifies map exports/metrics, retokenizes all new inputs, and exercises profile choices and game/seed/neighborhood controls with mocked DOM/Plotly calls. This is not browser visual QA.

Verification checks pinned source texts and model implementations, each page/vector identity, all 252 per-game order/coverage replays, original-space rankings, matched pooling, actual input token counts and the report manifest. Six tests cover reordered lossless coverage, intact oversized snippets, missing/duplicate/changed sources, deterministic PCA/shuffle ordering, cross-review coherence, degenerate PCA ties, and an isolated synthetic preparation-to-report fixture. Synthetic data never enters the actual experiment:

```sh
cd 07_review-paging
../12_plotly-map/.venv-map/bin/python -m unittest discover -s tests -v
```
