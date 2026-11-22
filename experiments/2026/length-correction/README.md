
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Cached length-correction experiment

[Open the report](outputs/length-v1/report/index.html) · [Results JSON](outputs/length-v1/analysis/results.json) · [Findings](../../../docs/2026/34_length-correction-findings.md).

The experiment uses the completed **full stored bank: 20,500 reviews and 54,661 non-thinking snippets across 63 games**. It applies mathematical corrections to cached vectors without new embeddings, source filtering, database writes, venvs or package installation. Existing map/paging artifacts remain unchanged. The full bank supplies calibration diversity; this is a different source bank from the preceding 50-review paging experiment, so only within-experiment comparisons are controlled.

## Methods

Whole-review and snippet vectors receive separately fitted corrections. Within each representation, every game uses the **same** correction. No per-game coordinate systems are mixed.

- `raw`: the original unit vectors.
- `random_rank1` / `random_rank3`: seeded orthogonal removals, preserving the calibration mean before normalization. These match the dimensionality of the targeted controls.
- `length_half` / `length_full`: remove half/all of the component along the shared within-game covariance direction between embedding and `log(1 + content tokens)`. These retain the calibration mean. Half suppression is a geometric reweighting, not complete information erasure.
- `length_regression`: subtract the within-game embedding slope times the input's log-length deviation from the calibration reference. This arm uses the actual text token count when transforming vectors.
- `leace_log` / `leace_bins`: weighted, mean-preserving LEACE with scalar log length or four bins (≤8, 9–32, 33–128, >128 tokens). Rank-one/rank-three updates use the pooled calibration covariance. The numerical implementation uses the paper's whitening/projection/unwhitening construction, a recorded eigenvalue cutoff and relative singular tolerance `1e-10`, without covariance shrinkage or trace-constraining mixtures. [Paper](https://arxiv.org/abs/2306.03819), [authors' implementation](https://github.com/EleutherAI/concept-erasure).

All final comparison vectors are normalized. The report explicitly probes both pre-normalization and final vectors. Training-distribution linear erasure, generalization to new games, nonlinear recoverability and semantic usefulness are separate questions.

## Three disjoint game groups

The split is frozen before fitting:

1. **21 calibration games:** fit the correction.
2. **21 probe games:** refit predictors of log token count, after the correction is fixed.
3. **21 evaluation games:** score those predictors, including all twelve anchors and selected related-game controls.

No source review or sibling snippet crosses these groups. Exact text can recur in independently stored reviews; scores are reported both for all evaluation occurrences and the **novel-text subset** whose rendered input occurs in neither fitting group. Counts and exact game membership are saved in the plan.

Each game receives equal fitting/evaluation mass, each review receives equal mass within its game, and snippet mass is divided by token fraction within its source review. This prevents a long review's many snippets from becoming many equally weighted observations.

Projection/regression fit within-game associations to reduce game-identity confounding. LEACE instead fits the pooled weighted distribution for its training covariance identity; it is not claimed to have a conditional or post-normalization guarantee. The difference is explicit in the plan.

The primary full-dimensional ridge probe uses a fixed covariance penalty `0.001`, with predeclared sensitivity values `0.00001` and `0.01`. These are reported without selecting the best correction or tuning on evaluation games. A finite nonlinear check uses 256 RBF random features, a bandwidth estimated only on probe-training inputs, and ridge fitting. Neither detector proves that every possible predictor has lost the information.

R² measures how much **variation in log text length** the probe predicts. It is not the fraction of embedding variance caused by length, nor a semantic relevance score.

## Semantic/game checks

All 63 game profiles retain exactly the same source review IDs and the earlier equal-review pooling. Snippets are token-weighted within their review, then that review vector is normalized and reviews pooled equally. Twelve matched review-bootstrap draws retain entire section bundles and hold the correction fixed. The raw arm is checked against all thirteen original full-bank profile panels.

The report shows both all-63 rankings (including fitting-game candidates) and evaluation-only rankings on the 21 held-out games. The seven previously inspected odd/control pairs have both source games in the evaluation group. Passage checks use fixed source IDs and phrases from the earlier investigation, excluding all siblings of a query review and returning distinct source reviews from evaluation games only. These few examples are exploratory, not an independently labeled benchmark.

The Factorio addiction / NPLH motion-sickness selector uses the actual saved phrases “factory building crack” and “gave me motion sickness”. An initial selector mistakenly treated the earlier discussion's topic names as literal text; that completed preliminary output is retained separately. Source IDs were fixed throughout, and the correction fits were unchanged by this repair.

## Reproduce

From the repository root, using the existing numerical environment:

```sh
12_plotly-map/.venv-map/bin/python -u 08_length-correction/run.py \
  --base 12_plotly-map/outputs/bounded-map-all \
  --output 08_length-correction/outputs/my-new-length-test

12_plotly-map/.venv-map/bin/python -u 08_length-correction/verify.py \
  --output 08_length-correction/outputs/my-new-length-test
```

Use a new output directory; the script protects completed experiments. Fits, source hashes, methods, splits and implementation snapshots are saved. `analysis/profiles.npz` has axes representation × method × source draw × game × vector dimension. Fit files contain compact correction factors; original embeddings are not rewritten.

All work is native CPU numerical analysis in the existing environment. This is not GPU memory offload; the machine's 96 GB is unified memory. No model weights are loaded.

The installed SciPy Cholesky path rejected a verified positive-definite 2,560-dimensional regularized covariance, even with a 0.01 diagonal increment. The final implementation solves ridge in the symmetric eigenbasis and independently checks its normal-equation residual to relative tolerance `1e-7`. The initial failed run/log is retained under `length-v1-initial-solver-diagnostic`; no dependency versions were changed.

Six tests cover source/game mass, LEACE mean preservation/covariance closure/idempotence, normalization leakage on unit inputs, partial/full projection, probe generalization and malformed vectors:

```sh
cd 08_length-correction
../12_plotly-map/.venv-map/bin/python -m unittest discover -s tests -v
```

The real-data audit independently replays corrected source pooling and all 208 profile panels/rankings, training erasure identities, passage ownership/ranks, and all three linear-probe penalties for raw/full-projection/scalar-LEACE before and after normalization. The finite nonlinear probes are not independently retrained by this audit; their ridge equation residuals are checked during the experiment. No browser visual QA is claimed.
