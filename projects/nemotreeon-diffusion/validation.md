# Package validation (2026-11-24 KST)

- CPU replay independently reconstructed20 method/task cells from5,120 selected raw observations. TPF/TPS/official accuracy/EOS counts matched the original reference point metrics. R1 primary MATH MathVerify+EOS was separately checked as346/384 for each of q-tree/NemoTreeon Diffusion.
- Eight decoder modules retain their frozen SHA256 values. The portable common I/O wrapper and runner are separate files, not new decoder mathematics.
- The existing pinned model, tokenizer, custom-code files and supplied LoRA were SHA256-verified, including the approximately17GB base weight file. Network re-download of the same17GB checkpoint was not repeated.
- Dependencies were resolved under the original environment's transitive-version constraints. The GPU checks used the existing matching Python3.11/Torch2.7.1+cu118/Transformers5.0.0/PEFT0.18.1 environment and fresh package-local HF module caches; a clean full pip installation into a brand-new environment was not performed.
- FP32 smoke:2 questions ×3 methods =6 generations at cap128; all6 matched separately executed sequential AR. FP16/FP32-head smoke:6/6 matched. These tiny capped cases are functional checks, not accuracy/TPS evidence.
- BF16/native smoke:all three methods ran;4/6 matched AR and2 divergences were retained. A pre-existing VLLM process was observed on the same device during this optional run, so no timing conclusion is taken from it. All smoke timings are excluded from research performance claims in any case.
- Device conditions changed after the first two smokes. Additional full benchmarking was not started. The delivered direct runner and shard launcher check current occupancy before allocation, and the direct runner refuses busy GPUs unless explicitly allowed for non-timing functional use.
- CPU selfcheck covered fixed-tree insertion, ancestor isolation, outside-vocabulary-mass normalization, zero-correction gate and bank shape/dtype. Original low-precision output disagreements and completed-correct losses remain in evidence.
- Full C2/R1 inference, the optional bank rebuild and the optional fresh MathVerify scoring pipeline were not rerun as new confirmatory experiments for this packaging task. Frozen evidence and source recipes are supplied.

The earlier share archive passed a relocation check. The GitHub tree preserves the same frozen algorithms, cohorts, and evidence with a project-relative runner.

The submission tree was checked separately with the repository-wide pre-commit hooks, CPU evidence replay, CPU tree/bank selfcheck, and the three fixed-cohort dry runs. Its FP32 and FP16 GPU smoke tests each matched sequential AR on all six short generations. Re-running the portable FLOPs analysis reproduced the saved summary. The submission smoke tests reused the pinned local model and the matching Python environment.
