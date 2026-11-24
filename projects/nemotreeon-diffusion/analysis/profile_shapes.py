"""Observe actual GEMM shapes and SDPA dispatch on one generation round."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dtype", choices=["fp16", "bf16"], required=True)
    p.add_argument("--prefix", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    assert "HOME" not in os.environ
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    device = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gpu,
                "--query-gpu=name,memory.used,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(", ")
    )
    assert int(device[1]) < 256 and int(device[2]) < 5, device
    sys.path.insert(0, str(PACKAGE / "runtime"))

    import torch
    import torch.nn.functional as F
    from baseline import CONFIGS as LINEAR_CONFIGS
    from baseline import Decoder as Linear
    from common import load_model
    from corpusfree_only_registry_v1 import CONFIGS as TREE_CONFIGS
    from corpusfree_only_registry_v1 import Decoder as Tree
    from fp32_head import FP32OutputHead

    head = "fp32" if args.dtype == "fp16" else "native"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = load_model(args.dtype, "bundled", head)
    linear, tree = Linear(model, True), Tree(model, True)
    samples = [json.loads(line)["question"] for line in (PACKAGE / "datasets/c2.jsonl").read_text().splitlines()[:64]]
    tokens = tokenizer("\n".join(samples), return_tensors="pt").input_ids[:, : args.prefix].cuda()
    assert tokens.shape == (1, args.prefix)
    cases = [
        ("base_b64", linear, LINEAR_CONFIGS["base_b64"]),
        ("lazy128_h64_k8", tree, TREE_CONFIGS["lazy128_h64_k8"]),
        ("corpusfree_ratio128", tree, TREE_CONFIGS["corpusfree_ratio128"]),
    ]
    gemms = Counter()
    attention = Counter()
    original = F.scaled_dot_product_attention

    def track_attention(q, k, v, *pos, **kw):
        mask = kw.get("attn_mask", pos[0] if pos else None)
        attention[
            (
                q.shape[-3],
                q.shape[-2],
                k.shape[-2],
                q.shape[-1],
                tuple(mask.shape) if mask is not None else None,
                bool(kw.get("is_causal", False)),
            )
        ] += 1
        return original(q, k, v, *pos, **kw)

    def track(module, inputs):
        x = inputs[0]
        gemms[
            (
                "head" if module is model.diffusion_head else "encoder",
                x.numel() // x.shape[-1],
                module.in_features,
                module.out_features,
            )
        ] += 1

    for _, decoder, config in cases:
        linear.mode = tree.mode = None
        decoder.generate(tokens, config, 2, eos_token_id=-1)
    hooks = [
        m.register_forward_pre_hook(track) for m in model.modules() if isinstance(m, (torch.nn.Linear, FP32OutputHead))
    ]
    F.scaled_dot_product_attention = track_attention
    result = {}
    try:
        for name, decoder, config in cases:
            linear.mode = tree.mode = None
            gemms.clear()
            attention.clear()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
            ) as events:
                _, stats = decoder.generate(tokens, config, 2, eos_token_id=-1)
                torch.cuda.synchronize()
            assert stats["nfe"] == 3 and len(stats["cycles"]) == 1
            result[name] = dict(
                gemms=[list(k) + [n] for k, n in gemms.items()],
                attention=[list(k) + [n] for k, n in attention.items()],
                sdpa_backend_counts={
                    e.key: e.count for e in events.key_averages() if e.key.startswith("aten::_scaled_dot_product")
                },
            )
            print(args.dtype, args.prefix, name, result[name]["sdpa_backend_counts"], flush=True)
    finally:
        F.scaled_dot_product_attention = original
        for hook in hooks:
            hook.remove()
    with args.output.open("x") as stream:
        json.dump(
            dict(dtype=args.dtype, prefix=args.prefix, head=head, gpu=gpu, device=device, cases=result),
            stream,
            indent=2,
        )


if __name__ == "__main__":
    main()
