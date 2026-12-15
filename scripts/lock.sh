#!/usr/bin/env bash
# Regenerate requirements.lock (CUDA 13.0 wheels) and requirements-cu129.lock from the .in files.
# Needs uv. The locks target Linux x86_64 (glibc >= 2.28) and Python 3.11.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for variant in "" "-cu129"; do
  uv pip compile "requirements${variant}.in" -o "requirements${variant}.lock" \
    --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
    --custom-compile-command "bash scripts/lock.sh" --quiet
done
echo "wrote requirements.lock and requirements-cu129.lock"
