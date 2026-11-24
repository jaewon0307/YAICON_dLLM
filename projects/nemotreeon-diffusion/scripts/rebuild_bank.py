"""Optional corpus-free bank regeneration; bundled frozen bank is the default.

Uses the original BF16 singleton source, q=1056/niter=2 PCA recipe and original
BF16-operands/FP32-output full-vocabulary log normalizers. No neural training.
Regeneration on other hardware is not promised to be byte-identical.
"""

import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()
    assert "HOME" not in os.environ
    import torch
    from common import load_model
    from fp32_head import FP32OutputHead

    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = load_model("bf16", "bundled", "native")
    for layer in model.encoder.layers:
        layer.self_attn.diffusion_lm = False
    for module in model.modules():
        if hasattr(module, "_disable_adapters"):
            module._disable_adapters = True
    v, h = model.encoder.embed_tokens.weight.shape
    with torch.no_grad():
        states = torch.empty((v, h), device="cuda", dtype=torch.bfloat16)
        for i in range(0, v, args.batch_size):
            end = min(i + args.batch_size, v)
            ids = torch.arange(i, end, device="cuda")[:, None]
            states[i:end] = model.encoder(input_ids=ids, use_cache=False, use_causal_mask=True).last_hidden_state[:, 0]
        torch.manual_seed(20261122)
        centered = states.float()
        centered -= centered.mean(0)
        u, s, basis = torch.pca_lowrank(centered, q=1056, center=False, niter=2)
        del u
        left = (centered @ basis)[:, :128].half().cpu()
        right = (model.diffusion_head.weight.float() @ basis)[:, :128].half().cpu()
        del centered, basis, s
        head = FP32OutputHead(model.diffusion_head)
        z = []
        for i in range(0, v, 512):
            z.append(head(states[i : i + 512]).logsumexp(-1).cpu())
    folders = [args.output / "banks/ar_singletons_compressed_v1", args.output / "banks/ar_normalizers_v1"]
    for f in folders:
        f.mkdir(parents=True)
    torch.save(
        dict(
            left=left,
            right=right,
            rank=128,
            seed=20261122,
            method="PCA of centered frozen singleton AR features; q1056 niter2",
        ),
        folders[0] / "rank128.pt",
    )
    torch.save(
        dict(log_normalizers=torch.cat(z), operand_dtype="bf16", accumulation_and_output="fp32"),
        folders[1] / "normalizers.pt",
    )
    for folder, name in zip(folders, ["rank128.pt", "normalizers.pt"]):
        meta = dict(
            sha256=hashlib.sha256((folder / name).read_bytes()).hexdigest(),
            regenerated=True,
            elapsed_seconds=time.monotonic() - start,
        )
        (folder / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        (folder / "COMPLETED").write_text("success\n")
    (args.output / "REBUILD.json").write_text(
        json.dumps(
            dict(
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                source_model_revision="16c67f0560b912e93e0cabb6e0c4f5c3086d95fc",
                rank=128,
                pca_q=1056,
                pca_niter=2,
                seed=20261122,
                source_dtype="bf16",
                factor_dtype="fp16",
                logz_dtype="fp32",
                scope="Optional regeneration, not the bundled byte-identical frozen bank; original builders retained under provenance/.",
            ),
            indent=2,
        )
        + "\n"
    )
    print("Bank regenerated. To use it: set NEMOTREEON_BANK_ROOT to", args.output)


if __name__ == "__main__":
    main()
