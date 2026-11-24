#!/usr/bin/env bash
set -euo pipefail
pkg_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Set PYTHON_BIN to an absolute Python 3.11 executable if it is not on system PATH.
python_bin="${PYTHON_BIN:-python3.11}"
source "$pkg_dir/env.sh"
env -u HOME "$python_bin" -c 'import sys; assert sys.version_info[:2]==(3,11), sys.version'
if [[ ! -x "$pkg_dir/.venv/bin/python" ]]; then
  env -u HOME "$python_bin" -m venv "$pkg_dir/.venv"
fi
env -u HOME "$pkg_dir/.venv/bin/python" -m pip install --disable-pip-version-check 'pip>=24'
env -u HOME "$pkg_dir/.venv/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.7.1+cu118'
env -u HOME "$pkg_dir/.venv/bin/python" -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r "$pkg_dir/requirements-resolved.txt"
env -u HOME "$pkg_dir/.venv/bin/python" "$pkg_dir/scripts/verify_package.py"
echo 'Environment ready. Source env.sh, then run scripts/download_model.py.'
