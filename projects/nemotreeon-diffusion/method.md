# Fixed NemoTreeon Diffusion recipe

The backbone is `nvidia/Nemotron-Labs-Diffusion-8B`, revision `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc`. The supplied LoRA is enabled only for diffusion drafting, disabled for target AR verification. No new neural parameters are trained; PCA fitting and previous development selection were performed.

1. Draft once with valid-prefix KV and `[seed, MASK × 63]` (H64). Extract existing top8 tokens at each of63 future positions. Reuse those candidates across branches.
2. Reference parent `a` is the previous position's q top1 proxy. For an actual parent `b` and candidate `c`, compute:

```text
delta(b,a,c) = (L[b] - L[a]) dot R[c] - z[b] + z[a]
w(c|b) = q(c) * exp(clip(delta, -4, 4))  if c is in the existing top8
w(c|b) = q(c)                           otherwise
qhat(c|b) = w(c|b) / sum_over_the_entire_vocabulary(w)
```

The unchanged-parent and root cases receive zero correction. `z` is the original full-vocabulary source log normalizer. Outside candidates keep their unnormalized q weight, not a fixed final mass. The reference parent is a proxy; q is not asserted to have been exactly conditioned on it.

3. Score paths by the sum of log corrected edge probabilities. Use lazy best-first construction, stopping at128 nodes including the root. Do not enumerate8^63 combinations.
4. Pack all selected nodes, using depth-based positions and an attention mask exposing only valid prefix + each node's ancestors + itself. Target AR verifies them in one forward. Follow matching children; emit a target bonus at the final visited node. Keep KV for encoded verified ancestors; the unencoded bonus becomes the next seed.

L/R are rank128 FP16 tables; original z is FP32. Payload is64.5MiB. The frozen bank comes from BF16 AR singleton probes for every vocabulary token at position0, with draft LoRA disabled and no response corpus. New online model forwards are not added by the lookup, though lookup/search/normalization and a larger verification batch cost time.

The singleton contrast is a heuristic, not exact full-prefix conditional recovery. Tree attention, top-k proposals, low-rank transition modeling and PCA are existing ideas. Novelty is not established by naming the configuration NemoTreeon Diffusion. The observed gain against a linear baseline includes the known tree mechanism as well as this score correction; the FP32 q-tree comparison isolates the smaller incremental effect more directly.

## Code map

| File | Role |
|---|---|
| `runtime/baseline.py` | Tree-free B32/B64 greedy linear self-speculation reproduction |
| `runtime/tree_v2.py` | Prefix tree packing, ancestor masks, target verification, KV compaction |
| `runtime/tree_reference_v1.py` | q-only lazy best-first tree comparator |
| `runtime/singleton_compressed_v1.py` | Config, full-mass correction normalizer, conditional tree builder |
| `runtime/singleton_compressed_fast_v1.py` | Rank128 local batched contrast lookup |
| `runtime/corpusfree_only_registry_v1.py` | Standalone fixed q/NemoTreeon Diffusion recipes |
| `runtime/fp32_head.py` | Original CUDA11 cuBLAS FP32-output-head wrapper for low-precision operands |
| `runtime/common.py` | New portable paths and model/prompt loading wrapper |

`provenance/FROZEN_RUNTIME.json` verifies the eight unchanged decoder modules. The public runner uses a project-relative I/O wrapper. Methods/precision/cohorts are fixed in `configs/profiles.json`.
