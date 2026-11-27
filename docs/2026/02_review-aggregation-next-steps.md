
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Review aggregation: investigation and next steps

Investigation date: October 23, 2026. Companion to [01_hierarchical-embedding-aggregation.md](01_hierarchical-embedding-aggregation.md).

Start with a controlled experiment using the existing Qwen3-4B embeddings. Compare ordinary averaging, frequency-tempered local clusters, and a shared global topic profile. Keep the underlying review mixtures and evidence even when rendering one point per game. Defer model upgrades, learned aggregators, and recursive summarization until this comparison identifies a concrete limitation.

**1. What is available now**

Read-only SQLite inspection produced these counts:

| Measure | Source database | Qwen3-4B database |
| --- | ---: | ---: |
| Database size, GiB | 13.6 | 132.9 |
| App detail rows | 231,946 | 231,378 |
| Stored review rows | 5,737,812 | 5,737,812 |
| Description embeddings | 0 | 141,385 |
| Individual review embeddings | 0 | 4,865,017 |
| Games with individual review embeddings | 0 | 94,725 |
| Combined-review document embeddings | Table absent | 94,723 |

The source database has empty embedding tables left in its schema; it contains no description or review embeddings. Its descriptions and tags are being refreshed, while the embedded database's update tables end in December 2025. Equal review row counts do not establish identical contents. Freeze a cohort against the embedded database's own text and metadata before comparing aggregators; do not silently substitute refreshed source descriptions or tags.

All 94,725 games with individual review embeddings also have description embeddings. For each of those games, the number of embedded reviews equals the number of stored reviews in that database. This establishes coverage of the stored sample, not coverage of all Steam reviews or freshness of the text used at embedding time.

Review availability is highly uneven:

| Embedded reviews per game | Value |
| --- | ---: |
| Minimum / median / maximum | 1 / 14 / 917 |
| 25th / 75th / 90th percentile | 4 / 60 / 118 |
| Games with fewer than 5 reviews | 25,137 |
| Games with fewer than 20 reviews | 54,221 |
| Games with at least 50 reviews | 26,099 |

Local topic discovery will therefore be meaningful for only part of the catalog. Sparse games need an explicit fallback and should remain a separate evaluation group.

The combined-review table records 4,860,199 included reviews. Its `review_count` differs from the individual-review count for 3,714 games; two games have only individual-review embeddings. The generator skips empty review text when constructing combined documents, which is one possible explanation, but the cause was not established. Treat existing combined documents as a separate historical baseline until input membership is reconciled.

`04_querydataset/.venv/bin/python` successfully loaded sample embeddings. NumPy 2.0.2, Torch 2.8.0, scikit-learn 1.6.1, and SciPy 1.13.1 imported; `umap` is absent. The existing query CLI still uses Instructor, so a working environment does not establish that its query path is compatible with Qwen embeddings.

Opening the copied embedded database with ordinary SQLite `mode=ro` failed both inside and outside the sandbox. Reading it with `mode=ro&immutable=1` worked. Its header indicates WAL mode, but no WAL/SHM sidecars were present. The exact ordinary-open failure remains undiagnosed. Immutable mode was used only for this idle historical copy; it is not suitable for the actively changing source database.

**2. What the current implementation actually represents**

In [make_data_json.py](../../experiments/2026/bounded-map-comparison/make_data_json.py), review pooling flattens all chunks from all reviews, averages them, then normalizes. Description chunks are likewise averaged and normalized. Default `exclusive-mixed` uses the intersection of games with both inputs and normalizes `0.7 × review + 0.3 × description`. The nonexclusive `mixed` branch omits that final normalization; keep this distinction out of an aggregation comparison.

Projection uses PCA to 50 dimensions followed by cosine UMAP with 10 neighbors and `min_dist=0.01`. PCA has a fixed seed; UMAP does not. App IDs derived from sets are not explicitly sorted. Fix ordering, cohort, projection settings, and seeds before interpreting differences. Also compare high-dimensional neighborhoods: PCA and UMAP can introduce their own changes.

In [run.py](../../experiments/2026/embedding-controls/run.py), each review is prefixed with title, platforms, genres, categories, publisher, developer, tags, and short store description. Thus the existing review vectors already contain game metadata; a 70% review weight does not mean 70% pure player opinion. Whether that helps contextualize short reviews or overwhelms them requires an ablation.

At investigation time, the default document path in [qwen3_model.py](../../experiments/2026/embedding-controls/qwen3_model.py) did not use `embedding_instruction`, despite the description/review instruction CLI options. The runner defaulted to Qwen3-0.6B unless explicitly overridden. `run.py` used a 4,096-token context; the historical `run_threaded.py` used 8,192 and omitted community tags. These were different input recipes, and historical embeddings contain no verified model/prompt provenance. Follow-up: the outdated threaded runner has now been removed. [The sequential runner records new templates/inputs and supports separate review-page experiments](../../experiments/2026/embedding-controls/README.md), without assigning provenance to old rows.

The combined-review path concatenates reviews in recommendation-ID order and then chunks the resulting document. The model does not necessarily see all reviews simultaneously. Its representation can depend on chunk boundaries, ordering, and the ratio of metadata to review text.

A deterministic stratified sample of 125 games—25 from each review-count band `[1,5)`, `[5,20)`, `[20,50)`, `[50,200)`, and `[200,10000)`, seed 42—contained 13,769 individual review embeddings. All sampled arrays were finite, nonempty, and 2,560-dimensional, with chunk norms approximately 1. They deserialize as nested Python lists, becoming float64 under the map's default `np.asarray` conversion. Only one sampled review had two chunks; the rest had one. Equal-review pooling was essentially identical except for that game (cosine similarity about 0.99865). This sample does not establish the global multi-chunk rate.

All sampled reviews were labeled English. Collection code prioritizes Steam's selected helpful reviews, with a recent-review fallback. Cluster counts describe the collected review sample; they are not unbiased estimates of all players' opinions.

**3. First milestone: a reproducible comparison harness**

Add an experiment directory, for example `13_review-aggregation/`, with a small dependency set and a read-only loader independent of the embedding model. The first deliverable should be cached game vectors, ranked neighbors, cluster examples, and a run manifest. No embedding-model download is needed.

Use approximately 1,000 games with at least 50 reviews for the main pilot, sampled across review score, review count, and broad game categories. Include 100–200 sparse games as a separate stress test and 30–50 familiar anchor games for manual inspection. Freeze app IDs and review IDs, and use identical candidate games across methods. Tags can help stratify the sample, but tag agreement is not independent validation because tags are already embedded.

Stream one game's reviews at a time and convert immediately to float32. One float32 vector per stored review would require about **49.8 GB**, before extra chunks and working memory. One vector per review-covered game is only about **0.97 GB**. The proposal's 1.5-million-document estimate understates the actual stored review workload. Avoid materializing millions of Python lists or converting the whole database in the first milestone. Hardware throughput remains unbenchmarked; the hardware description in the original proposal was not used as evidence.

Cache review vectors, raw cluster means, counts, memberships, dispersion, and representative review IDs. Record database identity, cohort, embedding provenance where known, normalization choices, algorithm parameters, seeds, and software versions. Keep outputs separate from the source embedding tables.

**4. Compare these representations in order**

| Variant | Purpose |
| --- | --- |
| Existing chunk mean | Reproduce current behavior as the control |
| Equal-review mean | Average chunks within each review, normalize that review vector, then average reviews and normalize |
| Local cluster mixture, alpha = 1 | Verify that arithmetic centroids reconstruct the equal-review mean |
| Local cluster mixture, alpha = 0.75 and 0.5 | Test whether moderately amplifying smaller clusters improves neighborhoods |
| Local cluster mixture, alpha = 0 | Diagnostic extreme: reveal noise and fragmentation sensitivity |
| Shared global topic profile | Compare games through common discussion dimensions |

For local clustering, begin with cosine agglomerative clustering on the pilot. Try small cluster counts such as 2, 4, and 8, subject to sample size, and inspect cluster stability and examples. Retain a one-cluster fallback when evidence for subdivision is weak. These are starting experiments, not recommended production defaults. Avoid selecting clusters from the final 2D map.

For normalized per-review vectors `x_i`, use raw arithmetic cluster means `mu_k` and review counts `n_k`:

`r_alpha = normalize(sum_k n_k^alpha * mu_k)`

At alpha = 1 this must match `normalize(sum_i x_i)` within numerical tolerance. It matches the equal-review baseline, not necessarily the legacy chunk baseline. Individually normalizing centroids changes the method and removes the equivalence; test that separately if desired. For soft assignments, each review's membership mass must sum to one to preserve the analogous identity.

Alpha below 1 rewards splitting a theme into several clusters, so cluster count and fragmentation matter. Small singleton clusters may be jokes or off-topic comments. Inspect minimum cluster sizes, representative texts, and bootstrap stability before treating them as minority opinions. Preserve repeated opinions in the baseline; any duplicate handling should be a separately labeled ablation.

Evaluate review-only representations first, then apply the existing 30/70 description/review blend to the strongest candidates. This makes the source of any improvement easier to identify. For sparse games, start with an ordinary review mean and expose the count; confidence-dependent blending toward the description can be a later experiment.

Local frequency tempering does **not** directly identify generic opinions across games. If that is the main failure mode, prioritize the global-topic branch. Fit a shared vocabulary on a sample capped per game so heavily reviewed games do not determine every topic. Start around 64–256 clusters, inspect labels and representative reviews, then assign reviews in batches and compute per-game topic proportions. Compare raw proportions with a capped inverse-game-frequency weighting. Keep counts and uncertainty for sparse games.

A topic histogram is a different vector space. Compare it with a suitable distribution distance, such as Hellinger distance, and do not directly add it to a 2,560-dimensional description embedding. If combining them later, use an explicitly scaled concatenation or separate distance blend. Check praise versus criticism within each topic; `voted_up` can provide a coarse diagnostic split, but it is a whole-review recommendation, not aspect-level sentiment.

**5. Evaluation and visualization**

Use a small set of manually judged anchor neighborhoods. Distinguish whether neighbors share game mechanics, discussion subjects, or opinions about those subjects. Include contrasting examples: similar games discussed differently, different genres with similar complaints, and games mixing strong praise with technical criticism.

Measure top-10/top-20 neighbor overlap across methods, bootstrap review resamples, and clustering seeds. Overlap with the baseline measures change, not quality; manual review determines whether changes help. Check whether neighbors are driven by review count, review length, sentiment, generic praise, or repeated metadata. Downsample well-reviewed games to 5/10/20/50 reviews to estimate reliability. Use internal clustering scores as diagnostics, not proof of semantic quality.

Separate three evaluation questions: whether the aggregation produces useful semantic neighbors, whether the projection preserves those neighbors, and whether the final map is useful to explore. The first comparison artifact should be a per-game table showing each method’s nearest neighbors before PCA/UMAP, added and removed neighbors, rank changes, and representative review evidence. Use the same candidate cohort. Compare ranks and judged relationships rather than assuming similarity scores from different representations are calibrated alike.

For stability tests, hold the aggregation method fixed and vary the sampled reviews or clustering seed. A change in neighbors when deliberately changing the aggregation is an intended experimental outcome, not automatically instability. Judge whether that change improves the relationships of interest. Baseline agreement alone cannot establish quality.

Fixed UMAP seeds make repeat runs on unchanged inputs more reproducible; they do not establish comparable coordinates across different aggregations. Changing the inputs changes the neighborhood graph and layout problem, and refitting PCA adds another source of change. The [UMAP reproducibility documentation](https://umap-learn.readthedocs.io/en/latest/reproducibility.html) addresses repeatability, not invariance to altered inputs. Alignment can remove rotation/reflection/translation (and optionally uniform scale), but cannot undo nonlinear rearrangements; it should not be used as evidence that two maps are directly comparable.

Only then generate maps with matching cohorts and recorded seeds. Measure neighborhood retention separately from full-dimensional vectors to PCA and from PCA to 2D, at several neighborhood sizes. Repeat a few projection seeds for shortlisted methods to see whether conclusions depend on a particular layout. A map can look very different while preserving many of the same local relationships, or look convincing while introducing misleading neighbors. Historical maps remain useful as product references and for investigating particular surprising adjacencies; they are not a controlled aggregation benchmark.

The existing [dataset manifest](../../12_plotly-map/modules/config.js) and `{xs, ys, appids}` payload already support precomputed variants. Initially add only a few named variants. Later add a per-game panel with embedded review count, cluster shares, representative excerpts, and high-dimensional neighbors. Existing marker size uses Steam's total review count, which must remain distinguishable from the number actually embedded. A live alpha slider would require more than interpolating two UMAP coordinate sets; precompute named runs first.

Follow-up inspection after both downloads: all five coordinate files referenced by the active manifest and `shared.json` are now present, alongside 231,378 sharded app-detail JSON files. Each coordinate file has matching array lengths, unique app IDs, and finite numeric coordinates. The separate-review and description-plus-separate-review maps each have 94,725 points; the combined-review and description-plus-combined-review maps each have 94,723; the description-only map has 141,385. All five share 94,723 app IDs. These counts match the corresponding embedding-table counts, but the files do not establish the exact generation recipe or high-dimensional vectors used.

`shared.json` has 231,339 entries. Every point in the review-based maps has shared metadata; 39 description-only points lack it, for which the current frontend supplies app-ID labels and unknown review statistics. Sample sharded files contain price, platforms, screenshots, categories, release date, review description, and tags. The [archive script](../../08_map-export/lib/compress_data_dir.sh) packages only `data/{1..9}`, so top-level coordinate files and shared metadata need separate packaging. The downloads make historical layouts available without rerunning UMAP and reduce setup work; they do not change the aggregation experiment priorities. File structure was checked, but browser rendering remains unverified.

**6. How the linked research changes the priorities**

- [RAPTOR](https://arxiv.org/html/2401.18059v1) supports clustering, summarizing, and retaining multiple abstraction levels for retrieval. Its soft memberships are useful when reviews discuss several subjects. Its QA results do not establish a better single-vector game map. Borrow evidence retention first; defer recursive summaries.
- [BERTopic](https://arxiv.org/html/2203.05794v1) is the closest practical reference for discovering global topics and labeling them with c-TF-IDF. The lexical labels explain clusters; they do not automatically remove generic content from existing dense embeddings. Its [hierarchical topic support](https://maartengr.github.io/BERTopic/getting_started/hierarchicaltopics/hierarchicaltopics.html) can organize discovered themes later.
- [Summaries as Centroids](https://arxiv.org/html/2502.09667v5) now describes both k-NLPmeans and k-LLMmeans, including deterministic extractive summaries and representative-sample summaries. Start with representative reviews or extractive labels. If numeric clusters are semantically unhelpful, compare re-embedded summaries on a small fixed cohort, keeping exact cluster counts outside the prose. Simply labeling fixed clusters is not the paper's iterative summary-as-centroid algorithm.
- [Deep Sets](https://arxiv.org/abs/1703.06114) and [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) provide trainable permutation-invariant architectures. They need a useful training objective. Same-game subset consistency could be explored later, but may reward repeated title/metadata rather than the intended opinion structure. Hand-judged pairs would be more directly tied to the goal.
- The [graph/cluster/review recommendation study's author repository](https://github.com/peterdolog/RecommendationsWithClusteringAndReviews) confirms a recommendation pipeline combining collaborative embeddings, clusters, and reviews. It is useful precedent for complementary signals, but does not directly validate within-game hierarchical review pooling. The DOI landing page was inaccessible; the full article was not reviewed.

If a single vector still hides meaningful differences, compare retained mixtures using optimal transport on a small cohort or rerank candidates found by ordinary vectors. Avoid all-pairs transport across approximately 95,000 games. If prefixes dominate review themes, run a small same-model comparison of full-prefix, minimal-context, and review-text-only embeddings before deciding whether a full re-embedding run is justified.

The first decision should be whether a simple local mixture produces more useful, stable neighborhoods than the current mean. If it does not, the next branch should target the observed failure—global topic specificity, metadata dominance, or distribution loss—rather than increasing hierarchy depth by default.

Inspection was read-only apart from this note. No database modifications, model downloads, dependency installations, full map generation, or aggregation benchmark were performed. Counts are exhaustive SQL counts at inspection time; vector properties are sample findings. The original proposal is unchanged.

**7. Summary: recommended implementation sequence**

The first milestone is a repeatable comparison of game neighborhoods and supporting reviews using the existing embeddings. The implementation sequence below separates representation quality, reliability under resampling, and projection quality.

1. **Create the experiment workspace and loader.** Add `13_review-aggregation/` with a minimal analysis environment, a read-only SQLite loader, and separate output directories. Load one game's embeddings at a time, validate shapes and finite values, and convert to float32. Record the input snapshot and configuration in each run manifest. Deliverable: a small extraction command that works without loading an embedding model.

2. **Freeze a pilot cohort and evaluation examples.** Select approximately 1,000 games with at least 50 reviews, 100–200 sparse games for separate evaluation, and 30–50 familiar anchors. Save app IDs and review IDs. Define examples of the relationships we want to preserve—shared mechanics, discussion subjects, and opinions about those subjects—and keep the candidate games identical across methods. Deliverable: a reusable cohort manifest and a short manual evaluation checklist.

3. **Implement and cache the pooling baselines.** Reproduce the current chunk mean, then implement normalized equal-review pooling. Save game vectors, review counts, and source review references. Check a few results against the existing map generator's pooling functions, without running PCA or UMAP. Deliverable: baseline vector files that every later experiment can reuse.

4. **Build the neighbor-and-evidence comparison report.** Compute exact cosine neighbors on the pilot vectors. For each anchor, show top-10/top-20 neighbors, rank changes, added and removed games, and representative review text. Keep method names hidden during manual judgments where practical. Deliverable: a browsable report or table that can compare any subsequent aggregator without requiring a map.

5. **Add local cluster mixtures.** Cluster per-game review vectors using a small grid of cluster counts, retaining a one-cluster fallback for sparse or weakly structured inputs. Cache raw centroids, counts, memberships, dispersion, and representative review IDs. Verify that alpha = 1 reconstructs the equal-review baseline, then compare alpha = 0.75 and 0.5; use alpha = 0 as a diagnostic extreme. Deliverable: cluster evidence plus neighborhood comparisons that reveal whether minority themes become more useful or merely noisier.

6. **Evaluate reliability and shortlist methods.** Resample reviews and vary clustering seeds while holding each method fixed. Downsample well-reviewed games to estimate behavior with 5/10/20/50 reviews. Inspect sensitivity to cluster count, generic praise, sentiment, and review length. Select candidates using manual usefulness judgments and stability together; agreement with the original mean is not itself a success criterion. Then repeat the comparison with the existing 30/70 description/review blend. Deliverable: a concise decision record identifying improvements, regressions, and sparse-game behavior.

7. **Choose the next experiment from the remaining problem.** If generic discussion dominates, try shared global topics and per-game topic distributions. If repeated metadata dominates, compare full-prefix, minimal-context, and review-only embeddings on a small same-model sample. If a single average conceals meaningful disagreement, compare retained mixtures through candidate reranking or small-scale optimal transport. If cluster prototypes are hard to interpret, try representative excerpts before re-embedded summaries. These are conditional branches, not prerequisites for shipping a useful local-mixture result; learned aggregators and model upgrades remain later options.

8. **Evaluate projection and integrate selected variants.** For shortlisted representations, measure neighborhood preservation through PCA and UMAP separately, using matching cohorts and several recorded projection seeds. Export the existing `{xs, ys, appids}` format and add a few named variants to the Plotly selector. Include embedded-review counts and review evidence where useful. Treat historical maps as exploration references; coordinate movement or visual similarity between layouts is not the aggregation score. Deliverable: maps whose strengths and projection limitations are understood.

9. **Scale the selected approach to the catalog.** Benchmark processing time and memory on the pilot, then run resumable per-game batches with cached outputs and explicit sparse-game fallbacks. Keep the original embeddings and historical maps available. Deliverable: a versioned full-catalog representation, evidence artifacts, and a reproducible map-generation recipe.

Implement steps 1–4 as the first work package, steps 5–6 as the first aggregation experiment, and use its findings to decide which later work is justified.
