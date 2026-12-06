<div align="center">

# NemoTreeon Diffusion

**Tree speculative decoding for a diffusion LLM — one diffusion draft forward, a frozen autoregressive transition bank, and one verification forward.**

[Project docs](projects/nemotreeon-diffusion/README.md) ·
[Method](projects/nemotreeon-diffusion/method.md) ·
[Validation](projects/nemotreeon-diffusion/validation.md) ·
[한국어 퀵스타트](projects/nemotreeon-diffusion/quickstart-ko.md) ·
[Evidence](projects/nemotreeon-diffusion/evidence)

</div>

![NemoTreeon Diffusion method overview](projects/nemotreeon-diffusion/figures/NemoTreeon_Diffusion.png)

## What this repository is

This is the YAICON dLLM team project **NemoTreeon Diffusion**: a decoding-time method that speeds up
greedy generation with [`nvidia/Nemotron-Labs-Diffusion-8B`](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B)
without training any new neural parameters.

The whole project lives in **[`projects/nemotreeon-diffusion/`](projects/nemotreeon-diffusion)** — runtime
kernels, frozen banks, cohorts, raw traces, evidence, and figures. Everything else in this tree is an
unmodified fork of [NVIDIA-NeMo/Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)
(upstream `main` at `79762c988`), so the project sits in the upstream `projects/` layout and can be
replayed against the same code base it was developed on.

## The problem

A diffusion LLM can propose many tokens in a single forward pass, but greedy self-speculation accepts
them as one **linear block**: the first mismatched token truncates the block and the rest of the
proposal is discarded. Widening the block (B32 → B64) barely helps, because the accepted prefix length
is the bottleneck, not the number of proposals.

NemoTreeon Diffusion spends the same single diffusion forward, but arranges its proposals as a **tree**
whose edges are re-scored by a frozen autoregressive (AR) signal, so one verification forward can accept
a deeper path.

[Problem figure (KO)](projects/nemotreeon-diffusion/figures/NemoTreeon_Problem_KO.pdf) ·
[128-node tree example](projects/nemotreeon-diffusion/figures/NemoTreeon_Full_Tree_128.pdf)

## Method in four steps

1. **Draft once.** One diffusion forward over `[seed, MASK × 63]` (H64) with the supplied LoRA enabled.
   Take the top-8 tokens at each of the 63 future positions and reuse those candidates across all branches.
2. **Re-score each edge with a frozen AR transition bank.** For an actual parent `b`, a reference parent
   `a` (the previous position's top-1 proxy) and a candidate `c`:

   ```text
   delta(b,a,c) = (L[b] - L[a]) · R[c] - z[b] + z[a]
   w(c|b)       = q(c) · exp(clip(delta, -4, 4))   if c is in the drafted top-8
                = q(c)                             otherwise
   ```

   `L`/`R` are rank-128 FP16 tables and `z` is the FP32 full-vocabulary log normalizer; the weights are
   renormalized over the whole vocabulary, and the root / unchanged-parent cases get zero correction.
   The bank is 64.5 MiB, built offline from BF16 AR singleton probes of every vocabulary token at
   position 0 with the draft LoRA disabled — no response corpus, and no extra model forward at decode time.
3. **Grow a 128-node tree.** Score paths by the sum of log corrected edge probabilities and build them
   with lazy best-first search, stopping at 128 nodes including the root, instead of enumerating 8^63 paths.
4. **Verify once.** Pack every selected node into one AR forward with depth-based position IDs and an
   attention mask exposing only the valid prefix, each node's ancestors, and itself. Follow matching
   children, emit a target bonus at the last visited node, keep the KV of verified ancestors, and carry
   the bonus token as the next seed.

No parameters are trained. The AR verifier runs with the draft LoRA disabled, so the accepted path is
exactly what greedy AR decoding would have produced.

## Results

**C2 cohort** — baseline is the original tree-free Nemotron `linear_spec` algorithm at block length 64
(B32 is kept as a default-width control). TPF = generated tokens per encoder call, counting prefill,
draft, and verification.

| C2 profile | Task | TPF, B64 → NemoTreeon | Accuracy, B64 → NemoTreeon | Tokens/s ratio |
|---|---|---:|---:|---:|
| FP16 | GSM8K | 5.333 → 7.168 | 94.53% → 94.53% | 1.292× |
| FP16 | MATH-500 | 6.810 → 8.826 | 60.94% → 60.94% | 1.218× |
| BF16 | GSM8K | 5.910 → 7.566 | 92.97% → 92.19% | 1.223× |
| BF16 | MATH-500 | 6.510 → 8.506 | 62.50% → 64.06% | 1.238× |

**R1 cohort** — against the draft-score-only tree at the same 128-node budget, all 512 FP32 outputs matched
sequential greedy AR; throughput rose 2.93% on GSM8K and 3.11% on MATH, and the request-level matrix FLOP
estimate fell 3.02% and 3.20%. On the C2 identical-output subsets, estimated request-level matrix FLOPs were
14.4–18.6% **higher** than linear B64: the method buys wall-clock latency with extra matrix work in the
verification batch.

[TPF and accuracy](projects/nemotreeon-diffusion/figures/NemoTreeon_Results.pdf) ·
[Round latency](projects/nemotreeon-diffusion/figures/NemoTreeon_Latency.pdf) ·
[FLOPs](projects/nemotreeon-diffusion/figures/NemoTreeon_FLOPs.pdf) ·
[FLOPs counting method (KO)](projects/nemotreeon-diffusion/analysis/flops-method-ko.md) ·
[Interpretation (KO)](projects/nemotreeon-diffusion/evidence/interpretation-ko.md)

## Reproduce

Run everything from `projects/nemotreeon-diffusion/`. The offline replay needs only Python 3 — it
reconstructs 20 method/task cells from the frozen generation records, no GPU and no model download:

```bash
cd projects/nemotreeon-diffusion
source env.sh
env -u HOME python3 scripts/verify_package.py
env -u HOME python3 scripts/reproduce_metrics.py --output results/offline-replay
```

GPU generation needs Linux, Python 3.11, and an NVIDIA CUDA GPU; the shipped profiles were exercised on
A100 80 GB with Torch 2.7.1+cu118. The downloader verifies the pinned ~17 GB checkpoint and adapter files:

```bash
bash scripts/bootstrap.sh
source env.sh
env -u HOME python scripts/download_model.py
env -u HOME python scripts/selfcheck.py
CUDA_VISIBLE_DEVICES=0 env -u HOME python scripts/run_benchmark.py \
  --profile smoke-fp32 --require-ar-match --output results/smoke-fp32
```

Full cohort commands, bank regeneration, and the shard launcher are in the
[project README](projects/nemotreeon-diffusion/README.md) and the [Korean quickstart](projects/nemotreeon-diffusion/quickstart-ko.md).

## Team

| Role | Member |
|---|---|
| Team leader | 정재원 |
| Code | 심재윤, 정재원 |
| PPT | 임예찬, 강태인 |
| Presentation | 이우현 |

## Scope and caveats

- The parent-conditioned correction is a **heuristic** built from singleton probes, not an exact recovery
  of the full-prefix conditional distribution. The reference parent is a proxy.
- Tree attention, top-k proposals, low-rank transition modeling, and PCA are all pre-existing ideas; the
  contribution here is the frozen corpus-free bank and the fixed configuration, not the name.
- The C2 gain over the linear baseline includes the well-known tree mechanism as well as the score
  correction. The FP32 q-tree comparison (R1) isolates the smaller incremental effect of the correction itself.
- Equal aggregate accuracy does not by itself establish quality preservation: low-precision runs sometimes
  produce different outputs, and those disagreements are kept in `evidence/`.
- Measured latency and estimated operation counts are reported separately and should not be conflated.
- What was and was not re-run for this package is listed in [validation.md](projects/nemotreeon-diffusion/validation.md).

## Repository layout

```
YAICON_dLLM/
├── projects/nemotreeon-diffusion/   # ← this project
│   ├── runtime/                     # frozen inference kernels (tree, bank, baseline, FP32 head)
│   ├── scripts/                     # setup, integrity checks, cohort runs, metric replay
│   ├── analysis/                    # latency and FLOPs measurement
│   ├── banks/                       # frozen rank-128 transition bank + normalizers (64.5 MiB)
│   ├── configs/ datasets/ raw/      # fixed profiles, cohorts, selected traces
│   ├── evidence/ provenance/        # original results, hashes, model and dataset revisions
│   └── figures/                     # submission figures
└── src/ examples/ tests/ docs/ ...  # unmodified NVIDIA Megatron-Bridge fork
```

In evidence and profile files the historical runtime IDs are preserved for exact replay:
`corpusfree_ratio128` is NemoTreeon Diffusion, `lazy128_h64_k8` the draft-score tree, and `base_b64`
the linear baseline.

## License and attribution

The forked Megatron-Bridge code remains under its [Apache 2.0 license](LICENSE); see the upstream
[README](https://github.com/NVIDIA-NeMo/Megatron-Bridge#readme) for that project. Upstream attribution,
model terms, and dataset licenses for this project are preserved in
[`NOTICE.txt`](projects/nemotreeon-diffusion/NOTICE.txt) and
[`licenses/`](projects/nemotreeon-diffusion/licenses).
