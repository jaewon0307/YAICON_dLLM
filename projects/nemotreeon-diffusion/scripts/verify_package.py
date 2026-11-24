"""CPU-only archive integrity and frozen-source audit (stdlib only)."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-manifest", action="store_true", help="Build-time only")
    args = p.parse_args()
    source = json.loads((ROOT / "provenance/FROZEN_RUNTIME.json").read_text())
    for name, record in source.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == record["sha256"], name
    for f in list((ROOT / "runtime").glob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        ast.parse(f.read_text(), filename=str(f))
    if not args.skip_manifest:
        expected = json.loads((ROOT / "PACKAGE_MANIFEST.json").read_text())
        for name, h in expected["files"].items():
            path = ROOT / name
            assert path.is_file(), ("missing", name)
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            assert actual == h, ("changed", name)
        print("Verified package payloads:", len(expected["files"]))
    print("Verified unchanged frozen decoder modules:", len(source))


if __name__ == "__main__":
    main()
