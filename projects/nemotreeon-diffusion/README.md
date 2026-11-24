# NemoTreeon Diffusion

NemoTreeon Diffusion accelerates greedy decoding with NVIDIA Nemotron-Labs-Diffusion-8B. One diffusion forward proposes the top eight tokens at each masked position. A frozen AR transition bank adjusts scores using the parent token, and a best-first search shares a 128-node budget across branches. One autoregressive forward verifies the resulting tree using depth-based position IDs and ancestor attention.

![NemoTreeon Diffusion method overview](figures/NemoTreeon_Diffusion.png)

[Korean quickstart](quickstart-ko.md) · [Method](method.md) · [Validation](validation.md) · [Problem figure](figures/NemoTreeon_Problem_KO.pdf) · [Full tree example](figures/NemoTreeon_Full_Tree_128.pdf)

## Reproduce the results

Run these commands from `projects/nemotreeon-diffusion/`. The evidence replay needs only Python 3 and reads the supplied generation records.

```bash
source env.sh
env -u HOME python3 scripts/verify_package.py
env -u HOME python3 scripts/reproduce_metrics.py --output results/offline-replay
```

The replay reconstructs 20 method/task cells. It also checks the separate R1 MATH MathVerify + EOS result. For GPU generation use Linux, Python 3.11, and an NVIDIA CUDA GPU. The included profiles were exercised on A100 80 GB. The model downloader verifies the pinned checkpoint and adapter files. The checkpoint is approximately 17 GB.

```bash
bash scripts/bootstrap.sh
source env.sh
env -u HOME python scripts/download_model.py
env -u HOME python scripts/selfcheck.py
nvidia-smi
CUDA_VISIBLE_DEVICES=0 env -u HOME python scripts/run_benchmark.py \
  --profile smoke-fp32 --require-ar-match --output results/smoke-fp32
```

Use `PYTHON_BIN=/absolute/path/to/python3.11` if needed for bootstrap. To reuse existing weights, run `scripts/download_model.py --verify-existing` with the model directory and export `NEMOTREEON_MODEL_DIR` to that directory. The identical 64.5 MiB transition bank ships in `banks/`. Optional offline bank regeneration is described in the Korean quickstart.

```bash
env -u HOME python scripts/launch_shards.py --profile c2-fp16 --gpus auto --output results/c2-fp16
env -u HOME python scripts/launch_shards.py --profile c2-bf16 --gpus auto --output results/c2-bf16
env -u HOME python scripts/launch_shards.py --profile r1-fp32 --gpus auto --ar-audit --output results/r1-fp32
```

The launcher assigns currently idle devices. Run each profile separately or on disjoint GPUs. The historical timing controller had additional controls in memory. The portable runner reproduces the method and cohorts, and the archived traces reproduce the original point estimates.

## Results

The C2 speed baseline is the original tree-free Nemotron `linear_spec` algorithm at block length 64. A block of 32 is provided as the default-width control. The FP16 profile uses a FP32 output head. The BF16 profile uses the native BF16 head.

| C2 profile | Task | TPF, B64 → NemoTreeon | Accuracy, B64 → NemoTreeon | Tokens/s ratio |
|---|---|---:|---:|---:|
| FP16 | GSM8K | 5.333 → 7.168 | 94.53% → 94.53% | 1.292× |
| FP16 | MATH-500 | 6.810 → 8.826 | 60.94% → 60.94% | 1.218× |
| BF16 | GSM8K | 5.910 → 7.566 | 92.97% → 92.19% | 1.223× |
| BF16 | MATH-500 | 6.510 → 8.506 | 62.50% → 64.06% | 1.238× |

TPF counts generated tokens divided by all encoder calls, including prefill, draft, and verification. C2 accuracy uses the original scorer. Low-precision outputs sometimes differ, and equal aggregate accuracy alone does not establish quality preservation.

R1 compares against the draft-score tree at the same 128-node budget. All 512 FP32 outputs matched sequential greedy AR. Throughput increased by 2.93% on GSM8K and 3.11% on MATH. The request-level matrix FLOP estimate decreased by 3.02% and 3.20%, respectively. On the C2 identical-output subsets, estimated request-level matrix FLOPs were 14.4–18.6% higher than linear B64. The measured latency and estimated operation count are reported separately.

[TPF and accuracy](figures/NemoTreeon_Results.pdf) · [Round latency](figures/NemoTreeon_Latency.pdf) · [FLOPs](figures/NemoTreeon_FLOPs.pdf) · [FLOPs counting method](analysis/flops-method-ko.md)

## Project layout

- `runtime/` contains the frozen inference kernels and the portable I/O wrapper. Historical machine-facing IDs in evidence and profile files are preserved for exact replay. `corpusfree_ratio128` denotes NemoTreeon Diffusion, `lazy128_h64_k8` the draft-score tree, and `base_b64` the linear baseline.
- `scripts/` contains model setup, integrity checks, cohort execution, and metric replay. `analysis/` contains latency and FLOPs measurement tools.
- `configs/`, `datasets/`, `raw/`, and `evidence/` contain the frozen profiles, cohorts, selected traces, and original results. `provenance/` records model, source, and dataset revisions and file hashes.
- `figures/` contains the submission figures. `NOTICE.txt` and `licenses/` preserve upstream attribution and terms.
