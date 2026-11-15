# Experiment archive

Production commands and environments live in the numbered stages below 10.
These studies retain their code, frozen configurations, outputs, failed approaches
and original model/schema assumptions. Their old environments were preserved as
historical caches; they were not relocated for supported production execution.
Recreate an environment from the recorded study requirements before replaying it.
Use new output directories when rerunning an experiment.

- `2025/notebooks/`: original index/query notebooks. The fetching notebook remains
  in `01_gamedataset` while the live refresh depends on that stage.
- `2026/segmentation-models/`: prompt/model comparisons; production MLX checkpoint
  caches moved to `04_review-segmentation/.model-cache/llm` without changing bytes.
- `2026/embedding-controls/`, `review-clustering/`, `ordered-review-paging/`,
  `length-correction/`: representation, pooling and paging investigations.
- `2026/throughput-benchmark/`, `pipeline-performance/`, `map-performance/`:
  performance measurements, frozen packages and numerical checks.
- `2026/bounded-map-comparison/`, `map-diagnostics/`, `input-quality/`,
  `pipeline-incremental/`: bounded comparisons, diagnoses and policy evidence.

The [relocation index](../docs/2026/cleanup/relocation.md) maps original paths.
`tools/experiment_workspace.py --output DIRECTORY` can reconstruct the tracked
historical layout in an explicit separate workspace. It does not link datasets,
credentials or old virtual environments. Prepare explicit data copies and a
compatible environment there. Production imports never depend on this archive.
