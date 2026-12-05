#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/run_common.sh"
prepare_run exp1 "${1:-}"
for dataset in synthetic2048 real2048 synthetic8192; do
    benchmark_image "$dataset" 75 cpu ours gpujpeg
done
printf 'Run saved to %s\n' "$PWD"
