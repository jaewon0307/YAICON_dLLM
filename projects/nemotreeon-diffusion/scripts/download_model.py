"""Download exactly the recorded checkpoint, or verify an existing local copy."""

import argparse
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify-existing", type=Path)
    args = p.parse_args()
    assert "HOME" not in os.environ, "Run with env -u HOME"
    manifest = json.loads((ROOT / "provenance/MODEL_FILES.json").read_text())
    target = args.verify_existing or ROOT / "models/Nemotron-Labs-Diffusion-8B"
    if args.verify_existing is None:
        from huggingface_hub import snapshot_download

        snapshot_download(
            manifest["model_id"],
            revision=manifest["revision"],
            allow_patterns=list(manifest["files"]),
            local_dir=target,
        )
    for name, record in manifest["files"].items():
        f = target / name
        assert f.is_file() and f.stat().st_size == record["bytes"], name
        h = hashlib.sha256()
        with f.open("rb") as stream:
            for block in iter(lambda: stream.read(16 * 1024**2), b""):
                h.update(block)
        assert h.hexdigest() == record["sha256"], ("SHA256 mismatch", name)
        print("verified", name, flush=True)
    print("Model revision and all files verified:", target)


if __name__ == "__main__":
    main()
