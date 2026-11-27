
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# MPS embedding memory growth

Investigation date: October 24, 2026. Triggered by the user's 2,048-review-text-token run with packing seeds 0/1/2, Qwen3-Embedding-4B and a 4,096-token context.

**Result:** reproduced persistent attention-shape-dependent MPS driver-memory growth, and implemented a mitigation using bounded tensor lengths, masked right padding, disabled embedding KV caching and cleanup after every forward. A read-only smoke test with the actual cached 4B weights matched the prior saved vectors closely and plateaued around 20 GiB of driver memory. This is a scoped mitigation and validation, not proof that every backend allocation issue is fixed or that an entire catalog run has completed.

## Evidence and diagnosis

The supplied failure reports:

```text
MPS allocated: 16.25 GiB
other allocations: 116.32 GiB
max allowed: 132.19 GiB
failed allocation: 31.03 MiB
```

The stack ends inside Qwen3's SDPA attention path. Restarting the process reuses completed game/seed batches, then grows memory again during later inference. The embedding result list contains CPU Python numbers, not retained GPU embeddings, and inference already runs without autograd. The old model wrapper nevertheless allowed the model's default generation KV cache, and allocator cleanup occurred only after an entire game/seed's documents.

The cached model configuration has `use_cache=True`; embedding inference does not need autoregressive past keys/values. More decisively, the isolated SDPA reproduction below grows driver memory even with no remaining live tensors and explicit cleanup. This identifies backend/framework retention beyond a Python result-list leak.

PyTorch distinguishes [live tensor memory](https://docs.pytorch.org/docs/2.8/generated/torch.mps.current_allocated_memory.html) from [total driver allocations, including allocator pools and MPS/MPSGraph memory](https://docs.pytorch.org/docs/2.8/generated/torch.mps.driver_allocated_memory.html). [Emptying the allocator](https://docs.pytorch.org/docs/2.8/generated/torch.mps.empty_cache.html) releases unoccupied allocator caches; it is not a guarantee that all framework graph state is evicted. The upstream [varying-length MPS SDPA memory issue](https://github.com/pytorch/pytorch/issues/152550) describes a similar pattern. The local measurements, rather than that report alone, support this diagnosis.

MPS initially appeared unavailable inside the restricted execution environment. With elevation it was available, using the installed PyTorch 2.8.0. No dependencies, model assets or software updates were installed.

## Bounded reproduction

`02_embeddingdataset/diagnose_mps_memory.py` runs SDPA directly, without model weights or dataset access. Each controlled call uses batch size one, four attention heads, head dimension 128 and float32. The same seeded lengths vary from 1,950 to 2,099 tokens. A 4 GiB process allocator cap and driver/peak-RSS stop conditions prevent an uncontrolled growth test. Live tensor references are deleted, kernels synchronized and the allocator emptied after every call.

| Case | Observed result |
| --- | --- |
| Varying exact lengths, cleanup after every call | Driver allocations reach 4,274,651,136 bytes (about 3.98 GiB) after 35 calls; the diagnostic stops at its bound. Live tensor memory is zero. |
| Same lengths rounded to 128-token buckets | 60 calls complete; driver memory plateaus at 431,194,112 bytes (about 411 MiB). Live tensor memory is zero. |

The bounded case has only two sequence-length shapes, 2,048 and 2,176. The contrast supports limiting compiled tensor shapes rather than relying on garbage collection or allocator emptying alone. This does not imply zero retained framework memory: a bounded set of shapes still has a compilation/workspace footprint.

Initial 32-head reproductions hit the diagnostic's 4 GiB cap too early to measure a sustained trace. The table deliberately compares the same smaller four-head workload in both cases. Authoritative traces are `02_embeddingdataset/outputs/mps-memory/cleanup-small.jsonl` and `bucketed-small.jsonl`; the earlier cap failures remain separate exploratory traces.

## Changes

`Qwen3Model._embed_texts` now selects a masked padding length on MPS:

```text
min(configured context, ceil(actual full-input tokens / 128) × 128)
```

Actual full-input tokens include the heading and special tokens. Strict document mode still rejects oversized actual inputs before a forward; it never truncates them to make padding fit. Unusual context limits not divisible by 128 are capped correctly. CPU/CUDA retain their existing tokenizer padding behavior. The default MPS multiple is configurable with `--mps-pad-multiple`; zero disables it for diagnosis.

The first MPS integration test using left padding produced NaNs. Right padding avoids fully masked leading attention rows in this installed backend and preserves real-token positions. Pooling explicitly selects the last real token from the attention mask; it never selects the padded final position. The tokenizer's padding side is temporarily changed under its existing lock and restored, including on tokenizer failure. The base tokenizer identity remains recorded separately from the explicit MPS execution policy.

The forward explicitly passes `use_cache=False` and `return_dict=True`. Pooling and normalization remain in inference mode. A helper scope releases the full hidden states/cache outputs before the caller drops device inputs and runs synchronized allocator cleanup. Only the compact CPU embedding leaves the forward path. The runner's batch-level cleanup remains as an additional boundary.

The changes do not downcast weights or embeddings, change the attention implementation, edit the source template, alter page membership, trim input text or change source-token weights. Physical masked padding is execution state, not generated page text, and is recorded in the model's `inference_policy`.

`--memory-log-every 10` logs completed input count, actual input length, padded tensor length, device, live MPS tensor bytes and total driver bytes after cleanup. The first input is logged as well. This interval is diagnostic and does not change recipe identity. The padding setting and implementation source fingerprints do change identity.

## Output parity and memory validation

An offline randomly initialized two-layer Qwen model checks the real wrapper, tokenizer masks, last-token pooling and SDPA on MPS without downloading any assets. It warms both padded buckets and the exact-boundary unpadded path, then performs 60 varied-length forwards. The padded and original unpadded/KV-cache-enabled outputs differ by at most 1.49×10⁻⁸, with cosine 1. All outputs are finite. Driver memory remains at 713,080,832 bytes after warm-up, with **zero measured range** during the 60-call steady-state run. The initial late graph-compilation step was distinguished from sustained growth by explicitly warming all applicable paths, rather than relaxing the final plateau check.

The stronger smoke test loads the actual cached `Qwen/Qwen3-Embedding-4B` weights, keeping their existing float32 runtime precision. It selects eight saved Counter-Strike: Source pages from completed 2,048-token seed-0 recipe `9a2ea2286eba254145a650bfff978b97e071b3cef59fe95b7269722d09b2f7c1`, spanning **183–2,103 full-input tokens**. It verifies the reference checksums and recorded model/revision/tokenizer/context/library settings, and repeats the selected pages three times under a 32 GiB GPU allocator cap.

- **24 forwards complete**, with finite normalized CPU outputs.
- Largest component difference against any original saved vector: **3.6973506212234497×10⁻⁷**.
- Cosines are effectively 1; floating-point cosine reductions can round slightly above 1.
- Driver allocations settle near **21,440,036,864 bytes (19.97 GiB)**.
- Driver range after the first full pass: **8,388,608 bytes (8 MiB)**.
- Live tensor memory after each call is stable at **16,087,102,464 bytes**, primarily model weights.
- Database access is read-only; no vectors or provenance rows are written by the diagnostic.

The raw traces are `tiny-qwen-verified.jsonl` and `cached-qwen-4b.jsonl` under `02_embeddingdataset/outputs/mps-memory/`. Reproduction helpers are `tests/check_qwen_mps_memory.py` and `tests/check_qwen_cached_mps.py`. These are focused smoke checks, not an end-to-end completion of all 12 games or a claim of globally bitwise-identical vectors.

## Resume behavior and comparison provenance

The model wrapper and runner source hashes are already part of recipe identity. The explicit inference policy now records disabled KV caching, the MPS padding multiple/right-padding/pooling rule and per-forward cleanup. **Rerunning after this update creates new recipe IDs.** Old complete/prepared batches remain in the database and are neither overwritten nor relabeled. The first updated run regenerates the selected inputs; later restarts resume completed batches from the new recipe normally.

At inspection, the previous 2,048-token recipes had 22 complete game/seed batches and one prepared batch. These results were preserved. The implementation change does not silently adopt those vectors as if they had been generated by the updated wrapper. Future comparisons must acknowledge the execution-policy difference; strict matching checks should not be weakened merely because a small parity sample was close.

The original user command can be rerun with `--memory-log-every 10` added. The 2,048-token target and 4,096-token context can remain unchanged. No memory watermarks are disabled or raised as a workaround, and the full embedding experiment was not launched automatically during diagnosis.

## Regression checks

All 24 embedding tests pass with warnings treated as errors. Coverage includes masked/capped MPS padding, no truncation, right-padding-side restoration, cleanup on a failed forward, synchronization order, live/driver memory logging, disabled KV caching, preparation/inference provenance parity, diagnostic interval independence and padding-policy identity changes. Tests for the original full-context template use an explicit fixture so the user's review-only template remains untouched.

The 104 analysis tests also pass. This confirms the new generation options do not break frozen-cache, page, provenance or report workflows; it does not mean that strict cross-generation comparison should ignore the new execution policy.
