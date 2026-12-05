#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/run_common.sh"
prepare_run exp2 "${1:-}"
for quality in {10..100..10}; do
    benchmark_image real2048 "$quality" ours gpujpeg
done
printf 'Run saved to %s\n' "$PWD"
