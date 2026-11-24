"""Report exact dependency/hardware conditions without allocating GPU memory."""

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    assert "HOME" not in os.environ
    expected = {
        "torch": "2.7.1+cu118",
        "transformers": "5.0.0",
        "peft": "0.18.1",
        "datasets": "4.5.0",
        "numpy": "2.4.6",
    }
    actual = {}
    for n in expected:
        try:
            actual[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            actual[n] = None
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.used", "--format=csv,noheader"],
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        gpu = "nvidia-smi unavailable"
    model = Path(os.environ.get("NEMOTREEON_MODEL_DIR", ROOT / "models/Nemotron-Labs-Diffusion-8B"))
    report = dict(
        python=sys.version,
        root=str(ROOT),
        model_dir=str(model),
        model_exists=(model / "model.safetensors").is_file(),
        packages=actual,
        version_mismatches={k: dict(expected=v, actual=actual[k]) for k, v in expected.items() if actual[k] != v},
        gpus=gpu,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        head_policy="C2 FP16: fp32; C2 BF16: native; R1 FP32: native",
        memory_scope="Tested on A10080GB. Convenience launcher requires >=60GB free for FP32 and >=40GB for low precision.",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
