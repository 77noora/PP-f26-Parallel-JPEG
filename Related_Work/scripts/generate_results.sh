#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
log_dir=${1:-"$script_dir/../logs"}
out_dir=${2:-"$script_dir/../runs/historical-results"}
mode=${3:-all}
case "$mode" in
    all|exp1|exp2) ;;
    *) printf 'Usage: bash scripts/generate_results.sh [LOG_DIR [OUT_DIR [all|exp1|exp2]]]\n' >&2; exit 2 ;;
esac

python3 "$script_dir/summarize_results.py" --logs "$log_dir" --output "$out_dir"
if [[ "$mode" != exp2 ]]; then
    python3 "$script_dir/make_exp1_table.py" --input "$out_dir/experiment1_q75.csv" --out-dir "$out_dir/tables"
fi
if [[ "$mode" != exp1 ]]; then
    python3 "$script_dir/analyze_stages.py" --logs "$log_dir" --output "$out_dir"
    python3 "$script_dir/plot_exp2_quality.py" --input "$out_dir/experiment2_quality_sweep.csv" \
        --pcie-input "$out_dir/experiment2_pcie.csv" --out-dir "$out_dir/figures"
fi
